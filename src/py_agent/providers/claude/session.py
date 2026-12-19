"""Connection and prompt lifecycle for a queue-suspended Claude Agent SDK session."""

import asyncio
import contextlib
import tempfile
from collections.abc import Mapping, Sequence

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import FinishReason, ModelMessage
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.settings import ModelSettings
lazy from claude_agent_sdk import (
    AssistantMessage,
    ClaudeSDKClient,
    ResultMessage,
    StreamEvent,
    UserMessage,
)

from py_agent._shims.claude_sdk import ClaudeOptionsSpec, build_claude_agent_options
from py_agent.providers._common import (
    bridge_tool_definitions,
    drain_queue,
    extract_instructions,
    extract_latest_tool_returns,
    extract_latest_user_attachments,
    extract_latest_user_prompt,
    latest_conversation_id,
    serialize_history_seed,
    shielded_reset,
)
from py_agent.providers.claude.events import extract_bridged_tool_calls, has_tool_result_blocks
from py_agent.providers.claude.provider import ClaudeProvider
from py_agent.providers.claude.settings import (
    StepBoundary,
    StreamCancelled,
    build_multimodal_query_stream,
    extract_stream_stop_reason,
    format_result_error,
    map_stop_reason,
    prepare_system_prompt_option,
    requested_claude_native_tools,
    resolve_claude_settings,
)
lazy from py_agent.providers._mcp_bridge import FastMCPToolBridge

_INTERRUPT_TIMEOUT_SECONDS = 1.0

type ClaudeQueueItem = (
    StreamEvent
    | AssistantMessage
    | UserMessage
    | ResultMessage
    | StepBoundary
    | StreamCancelled
    | Exception
)


class ClaudeSession:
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
        self.native_call_ids: dict[str, str] = {}
        self._queue: asyncio.Queue[ClaudeQueueItem] = asyncio.Queue()
        self._pump_task: asyncio.Task[None] | None = None
        self._turn_in_progress = self._needs_reconnect = False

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
        self._turn_in_progress = False
        drain_queue(self._queue)
        if self._client is not None:
            with contextlib.suppress(OSError, RuntimeError):
                await self._client.disconnect()
            self._client = None
        if self._prompt_dir is not None:
            self._prompt_dir.cleanup()
            self._prompt_dir = None
        if self._bridge is not None:
            await self._bridge.stop()
        self._instructions = self._conversation_id = None
        self._seen_message_count = 0
        self._needs_reconnect = False

    async def cancel_stream(self) -> None:
        """Cooperatively interrupt the active turn and wake waiting stream consumers."""
        self._needs_reconnect = True
        if self._bridge is not None:
            self._bridge.turns.cancel_pending("Claude stream cancelled.")
        try:
            if self._client is not None:
                with contextlib.suppress(OSError, RuntimeError, TimeoutError):
                    async with asyncio.timeout(_INTERRUPT_TIMEOUT_SECONDS):
                        await self._client.interrupt()
        finally:
            self._queue.put_nowait(StreamCancelled())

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
        if not self._needs_reset(
            messages, instructions, effort=effort, thinking=thinking, native_tools=native_tools
        ):
            self.bridge.sync_tools(active_tools)
            return False
        await self.reset()
        binary = self._provider.binary
        try:
            self.bridge.sync_tools(active_tools)
            await self.bridge.start()
            prompt_option, self._prompt_dir = prepare_system_prompt_option(instructions)
            options = build_claude_agent_options(
                ClaudeOptionsSpec(
                    model=self._model_name,
                    cli_path=binary.path,
                    fast_mode=self._provider.fast_mode(self._model_name),
                    native_tools=native_tools,
                    system_prompt=prompt_option,
                    mcp_prefix=self.bridge.mcp_tool_prefix(),
                    server_name=self.bridge.server_name,
                    mcp_http_config=self.bridge.mcp_http_config,
                    effort=effort,
                    thinking=thinking,
                )
            )
            self._client = ClaudeSDKClient(options=options)
            await self._client.connect()
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            await self.reset()
            msg = f"Failed to start Claude Code ({binary.path}): {exc}\nRun `py login claude`."
            raise UserError(msg) from exc
        self._instructions = instructions
        self._active_effort, self._active_thinking = effort, thinking
        self._active_native_tools = native_tools
        self._conversation_id = latest_conversation_id(messages)
        return True

    async def start_or_resume_step(
        self,
        *,
        messages: Sequence[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        instructions: str | None = None,
    ) -> None:
        """Start a new prompt or resume a suspended FastMCP tool call step."""
        resolved = extract_instructions(messages) if instructions is None else instructions
        newly_started = await self._ensure_connected(
            messages=messages,
            instructions=resolved,
            model_settings=model_settings,
            model_request_parameters=model_request_parameters,
        )
        self._seen_message_count = len(messages)
        tool_returns = extract_latest_tool_returns(messages)
        if (
            self._turn_in_progress
            and len(tool_returns) > 0
            and not newly_started
            and self.bridge.turns.deliver_tool_results(tool_returns)
        ):
            return
        if self._turn_in_progress:
            await self.reset()
            await self._ensure_connected(
                messages=messages,
                instructions=resolved,
                model_settings=model_settings,
                model_request_parameters=model_request_parameters,
            )
            newly_started = True
            self._seen_message_count = len(messages)
        prompt = (
            serialize_history_seed(messages)
            if newly_started
            else extract_latest_user_prompt(messages)
        )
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

    async def _handle_result_message(
        self,
        message: ResultMessage,
        last_stop_reason: str | None,
    ) -> None:
        await self._queue.put(message)
        self._turn_in_progress = False
        error = format_result_error(
            is_error=message.is_error, errors=message.errors, result=message.result
        )
        if message.is_error:
            self.bridge.turns.cancel_pending("Claude prompt failed.")
            self._needs_reconnect = True
            finish_reason: FinishReason = "error"
        else:
            self._needs_reconnect = not self.bridge.turns.finish_turn()
            finish_reason = map_stop_reason(message.stop_reason or last_stop_reason, default="stop")
        await self._queue.put(
            StepBoundary(
                turn_complete=True,
                finish_reason=finish_reason,
                error=error,
                api_error_status=message.api_error_status if message.is_error else None,
            )
        )

    async def _dispatch_message(
        self,
        message: object,
        mcp_prefix: str,
        last_stop_reason: str | None,
    ) -> tuple[bool, str | None]:
        if isinstance(message, StreamEvent):
            stop_reason = extract_stream_stop_reason(message.event)
            await self._queue.put(message)
            return False, stop_reason or last_stop_reason
        if isinstance(message, AssistantMessage):
            if message.stop_reason is not None and len(message.stop_reason) > 0:
                last_stop_reason = message.stop_reason
            tool_calls = extract_bridged_tool_calls(message.content, mcp_prefix)
            for call_id, raw_name, args in tool_calls:
                self.bridge.turns.expect_call(call_id, self.bridge.strip_prefix(raw_name), args)
            await self._queue.put(message)
            if len(tool_calls) > 0:
                await self._queue.put(StepBoundary(turn_complete=False, finish_reason="tool_call"))
            return False, last_stop_reason
        if isinstance(message, UserMessage) and has_tool_result_blocks(message.content):
            await self._queue.put(message)
            return False, last_stop_reason
        if isinstance(message, ResultMessage):
            await self._handle_result_message(message, last_stop_reason)
            return True, last_stop_reason
        return False, last_stop_reason

    def _abort_pump(self, reason: str) -> None:
        self._turn_in_progress, self._needs_reconnect = False, True
        self.bridge.turns.cancel_pending(reason)

    async def _pump_response(self) -> None:
        client = self._client
        if client is None:
            return
        mcp_prefix = self.bridge.mcp_tool_prefix()
        last_stop_reason: str | None = None
        completed = False
        try:
            async for message in client.receive_response():
                done, last_stop_reason = await self._dispatch_message(
                    message, mcp_prefix, last_stop_reason
                )
                if done:
                    completed = True
                    return
        except asyncio.CancelledError:
            self._abort_pump("Claude prompt cancelled.")
            raise
        except (OSError, RuntimeError, ValueError, LookupError) as exc:
            self._abort_pump("Claude prompt failed.")
            await self._queue.put(exc)
            return
        if not completed:
            self._abort_pump("Claude response ended early.")
            await self._queue.put(RuntimeError("Claude response ended before a result message."))

    async def next_event(self) -> ClaudeQueueItem:
        """Await the next Claude SDK stream item from the background pump."""
        return await self._queue.get()
