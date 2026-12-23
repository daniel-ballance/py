"""Connection and prompt lifecycle for a queue-suspended Claude Agent SDK session.

Claude Code keeps its own transcript and prompt cache, so Py keeps one live session for as long as
it can. An interrupted turn (the user steering or cancelling) is interrupted in place and the next
prompt continues the same session. A new process resumes the saved session behind Py's newest
verified Claude response. Only when neither is possible is Py's history replayed as bounded text.
"""

import asyncio
import contextlib
import tempfile
from collections.abc import Mapping, Sequence

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.settings import ModelSettings
lazy from claude_agent_sdk import ClaudeSDKClient, ClaudeSDKError

from py_agent._shims.claude_agent_sdk.cli import ClaudeOptionsSpec, build_claude_agent_options
from py_agent._shims.pydantic_ai_slim.private import Hasher, digest_history
from py_agent.providers._bridge_interrupt import InterruptibleTurnMixin
from py_agent.providers._common import (
    bridge_tool_definitions,
    drain_queue,
    extract_instructions,
    extract_latest_tool_returns,
    extract_latest_user_attachments,
    latest_conversation_id,
    shielded_reset,
)
from py_agent.providers._history_seed import compose_prompt
from py_agent.providers.claude.continuity import ResumePlan, plan_resume
from py_agent.providers.claude.provider import ClaudeProvider
from py_agent.providers.claude.pump import ClaudePumpMixin, ClaudeQueueItem
from py_agent.providers.claude.settings import (
    StreamCancelled,
    build_multimodal_query_stream,
    prepare_system_prompt_option,
    requested_claude_native_tools,
    resolve_claude_settings,
)
lazy from py_agent.providers._mcp_bridge import FastMCPToolBridge


class ClaudeSession(ClaudePumpMixin, InterruptibleTurnMixin):
    """Manages one live FastMCPToolBridge + stripped-down ClaudeSDKClient session."""

    def __init__(
        self,
        *,
        model_name: str,
        provider: ClaudeProvider,
        profile: Mapping[str, object] | None = None,
    ) -> None:
        self._model_name, self._provider, self._profile = model_name, provider, profile
        self._bridge: FastMCPToolBridge | None = None
        self._client: ClaudeSDKClient | None = None
        self._prompt_dir: tempfile.TemporaryDirectory[str] | None = None
        self._instructions: str | None = None
        self._conversation_id: str | None = None
        self._seen_message_count = 0
        self._active_effort: str | None = None
        self._active_thinking: dict[str, object] | None = None
        self._active_native_tools: tuple[str, ...] = ()
        self._resume: ResumePlan | None = None
        self.native_call_ids: dict[str, str] = {}
        self.step_history: Hasher | None = None
        self._queue: asyncio.Queue[ClaudeQueueItem] = asyncio.Queue()
        self._pump_task: asyncio.Task[None] | None = None
        self._turn_in_progress = self._needs_reconnect = self._interrupting = False

    @property
    def bridge(self) -> FastMCPToolBridge:
        """Lazily construct the FastMCP bridge on first use."""
        if self._bridge is None:
            self._bridge = FastMCPToolBridge(server_name="py")
        return self._bridge

    @property
    def prompt_pending(self) -> bool:
        """Return True while a Claude SDK prompt turn is actively suspended or streaming."""
        return self._turn_in_progress

    @property
    def resumed_from(self) -> str | None:
        """Return the saved session this connection resumed, if it resumed one."""
        return None if self._resume is None else self._resume.session_id

    def _needs_reset(
        self,
        messages: Sequence[ModelMessage],
        instructions: str,
        *,
        effort: str | None,
        thinking: dict[str, object] | None,
        native_tools: tuple[str, ...],
    ) -> bool:
        return (
            self._client is None
            or self._needs_reconnect
            or latest_conversation_id(messages) != self._conversation_id
            or len(messages) < self._seen_message_count
            or instructions != self._instructions
            or native_tools != self._active_native_tools
            or (
                not self._turn_in_progress
                and (effort != self._active_effort or thinking != self._active_thinking)
            )
        )

    async def reset(self) -> None:
        """Finish session teardown before propagating caller cancellation."""
        await shielded_reset(self._reset)

    async def _reset(self) -> None:
        if self._bridge is not None:
            self._bridge.turns.cancel_pending("Session reset.")
        if self._pump_task is not None and not self._pump_task.done():
            self._pump_task.cancel()
            await asyncio.gather(self._pump_task, return_exceptions=True)
        self._pump_task = None
        self._turn_in_progress = self._interrupting = False
        drain_queue(self._queue)
        if self._client is not None:
            with contextlib.suppress(OSError, RuntimeError, ClaudeSDKError):
                await self._client.disconnect()
            self._client = None
        if self._prompt_dir is not None:
            self._prompt_dir.cleanup()
            self._prompt_dir = None
        if self._bridge is not None:
            await self._bridge.stop()
        self._instructions = self._conversation_id = self._resume = None
        self._seen_message_count = 0
        self._needs_reconnect = False

    async def _interrupt_backend(self) -> None:
        if self._client is None:
            return
        try:
            await self._client.interrupt()
        except ClaudeSDKError as exc:
            raise RuntimeError(str(exc)) from exc

    def _release_pending_calls(self, reason: str) -> None:
        if self._bridge is not None:
            self._bridge.turns.cancel_pending(reason)

    def _turn_task(self) -> asyncio.Task[None] | None:
        return self._pump_task

    def _is_connected(self) -> bool:
        return self._client is not None

    def _wake_consumers(self) -> None:
        self._queue.put_nowait(StreamCancelled())

    def _discard_queued(self) -> None:
        drain_queue(self._queue)

    def _options_spec(
        self,
        prompt_option: str | dict[str, str],
        *,
        effort: str | None,
        thinking: dict[str, object] | None,
        native_tools: tuple[str, ...],
    ) -> ClaudeOptionsSpec:
        plan = self._resume
        return ClaudeOptionsSpec(
            model=self._model_name,
            cli_path=self._provider.binary.path,
            fast_mode=self._provider.fast_mode(self._model_name),
            native_tools=native_tools,
            system_prompt=prompt_option,
            mcp_prefix=self.bridge.mcp_tool_prefix(),
            server_name=self.bridge.server_name,
            mcp_http_config=self.bridge.mcp_http_config,
            effort=effort,
            thinking=thinking,
            resume=None if plan is None else plan.session_id,
            resume_at=None if plan is None or not plan.fork else plan.message_uuid,
            fork=plan is not None and plan.fork,
            cwd=None if plan is None else plan.cwd,
        )

    async def _start_client(
        self,
        instructions: str,
        *,
        effort: str | None,
        thinking: dict[str, object] | None,
        native_tools: tuple[str, ...],
    ) -> None:
        await self.bridge.start()
        prompt_option, self._prompt_dir = prepare_system_prompt_option(instructions)
        spec = self._options_spec(
            prompt_option, effort=effort, thinking=thinking, native_tools=native_tools
        )
        self._client = ClaudeSDKClient(options=build_claude_agent_options(spec))
        await self._client.connect()

    async def _ensure_connected(
        self,
        *,
        messages: Sequence[ModelMessage],
        instructions: str,
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> bool:
        effort, thinking = resolve_claude_settings(model_settings, profile=self._profile)
        native_tools = requested_claude_native_tools(model_request_parameters)
        active_tools = bridge_tool_definitions(model_request_parameters)
        if not self.bridge.adds_tools(active_tools) and not self._needs_reset(
            messages, instructions, effort=effort, thinking=thinking, native_tools=native_tools
        ):
            self.bridge.sync_tools(active_tools)
            return False
        await self.reset()
        plans = [await plan_resume(messages)]
        if plans[0] is not None:
            plans.append(None)
        for attempt, plan in enumerate(plans, start=1):
            self._resume = plan
            try:
                self.bridge.sync_tools(active_tools)
                await self._start_client(
                    instructions, effort=effort, thinking=thinking, native_tools=native_tools
                )
                break
            except (OSError, RuntimeError, ValueError, TimeoutError, ClaudeSDKError) as exc:
                await self.reset()
                if attempt < len(plans):
                    continue
                path = self._provider.binary.path
                msg = f"Failed to start Claude Code ({path}): {exc}\nRun `py login claude`."
                raise UserError(msg) from exc
        self._instructions = instructions
        self._active_effort, self._active_thinking = effort, thinking
        self._active_native_tools = native_tools
        self._conversation_id = latest_conversation_id(messages)
        return True

    def _compose_prompt(self, messages: Sequence[ModelMessage], *, newly_started: bool) -> str:
        return compose_prompt(
            messages,
            provider_name=self._provider.name,
            live=not newly_started,
            resumed_after=None if self._resume is None else self._resume.anchor_index,
        )

    async def start_or_resume_step(
        self,
        *,
        messages: Sequence[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        instructions: str | None = None,
    ) -> None:
        """Deliver tool results to a suspended turn, or send the next prompt to the session."""
        resolved = extract_instructions(messages) if instructions is None else instructions
        newly_started = await self._ensure_connected(
            messages=messages,
            instructions=resolved,
            model_settings=model_settings,
            model_request_parameters=model_request_parameters,
        )
        self._seen_message_count = len(messages)
        self.step_history = digest_history(messages)
        tool_returns = extract_latest_tool_returns(messages)
        if (
            self._turn_in_progress
            and not self._interrupting
            and len(tool_returns) > 0
            and not newly_started
            and self.bridge.turns.deliver_tool_results(tool_returns)
        ):
            return
        if (self._turn_in_progress or self._interrupting) and not await self._settle_turn():
            await self.reset()
            newly_started = await self._ensure_connected(
                messages=messages,
                instructions=resolved,
                model_settings=model_settings,
                model_request_parameters=model_request_parameters,
            )
            self._seen_message_count = len(messages)
        await self._send_prompt(messages, newly_started=newly_started)

    async def _send_prompt(self, messages: Sequence[ModelMessage], *, newly_started: bool) -> None:
        prompt = self._compose_prompt(messages, newly_started=newly_started)
        stream_payload = build_multimodal_query_stream(
            prompt, extract_latest_user_attachments(messages)
        )
        client = self._client
        if client is None:
            msg = "ClaudeSDKClient is not connected."
            raise RuntimeError(msg)
        drain_queue(self._queue)
        self.native_call_ids.clear()
        self.bridge.turns.begin_turn()
        self._turn_in_progress = True
        try:
            await client.query(stream_payload if stream_payload is not None else prompt)
        except BaseException:
            await self.reset()
            raise
        self._pump_task = asyncio.create_task(self._pump_response())

    async def next_event(self) -> ClaudeQueueItem:
        """Await the next Claude SDK stream item from the background pump."""
        return await self._queue.get()
