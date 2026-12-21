"""Antigravity ACP session lifecycle; a cancelled prompt keeps the session and its cache."""

import asyncio
import contextlib
import tempfile
from collections.abc import Sequence
from contextlib import AsyncExitStack
from pathlib import Path

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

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
from py_agent.providers._history_seed import compose_prompt, serialize_history_seed
from py_agent.providers.google_ai.acp_config import (
    ACPConnection,
    ACPThinkingOption,
    apply_acp_thinking,
    build_acp_prompt_blocks,
    format_acp_instructions,
    wrap_turn_instructions,
)
from py_agent.providers.google_ai.auth import subprocess_env
from py_agent.providers.google_ai.events import (
    AntigravityACPClient,
    QueueItem,
    StepBoundary,
    StreamCancelled,
    UsageEvent,
    map_stop_reason,
    usage_from_acp,
)
from py_agent.providers.google_ai.launch import (
    BRIDGE_SERVER,
    SANDBOX_PREFIX,
    ACPSessionLaunch,
    claim_warm,
    open_acp_session,
)
from py_agent.providers.google_ai.provider import GoogleAIProvider
lazy from py_agent.providers._mcp_bridge import FastMCPToolBridge

ACP_SESSION_ID_KEY = "acp_session_id"


class AntigravityACPSession(InterruptibleTurnMixin):
    """Manages one live FastMCPToolBridge + `agy acp` subprocess connection."""

    def __init__(self, *, model_name: str, provider: GoogleAIProvider) -> None:
        self._model_name, self._provider = model_name, provider
        self._bridge: FastMCPToolBridge | None = None
        self.registered_tool_names: set[str] = set()
        self.registered_tool_properties: dict[str, set[str]] = {}
        self.allow_native_web_search = False
        self._stack: AsyncExitStack | None = None
        self._sandbox_dir: tempfile.TemporaryDirectory[str] | None = None
        self._conn: ACPConnection | None = None
        self._acp_session_id: str | None = None
        self._thinking_option: ACPThinkingOption | None = None
        self._client: AntigravityACPClient | None = None
        self._instructions: str | None = None
        self._effective_instructions = ""
        self._conversation_id: str | None = None
        self._seen_message_count = 0
        self._queue: asyncio.Queue[QueueItem] = asyncio.Queue()
        self._prompt_task: asyncio.Task[None] | None = None
        self._turn_in_progress = self._needs_reconnect = self._interrupting = False

    def _get_bridge(self) -> FastMCPToolBridge:
        if self._bridge is None:
            self._bridge = FastMCPToolBridge(server_name=BRIDGE_SERVER, ignore_tool_summary=True)
        return self._bridge

    @property
    def server_name(self) -> str:
        """Return the MCP server name registered with Antigravity."""
        return self._get_bridge().server_name

    @property
    def prompt_pending(self) -> bool:
        """Return True while an ACP prompt turn is actively suspended or streaming."""
        return self._turn_in_progress

    @property
    def acp_session_id(self) -> str | None:
        """Return the live Antigravity session id, recorded on each response."""
        return self._acp_session_id

    def accepts_updates(self, client: AntigravityACPClient, session_id: str) -> bool:
        """Return True if client notifications belong to the active ACP turn."""
        return (
            self._client is client and self._acp_session_id == session_id and self._turn_in_progress
        )

    def expect_bridged_call(
        self,
        call_id: str,
        tool_name: str,
        args: dict[str, object],
    ) -> None:
        """Register an incoming bridged MCP tool call with the turn coordinator."""
        self._get_bridge().turns.expect_call(call_id, tool_name, args)

    async def enqueue(self, item: QueueItem) -> None:
        """Push one translated ACP event onto the stream consumer queue."""
        await self._queue.put(item)

    def _needs_reset(self, messages: Sequence[ModelMessage], instructions: str) -> bool:
        if self._conn is None or self._acp_session_id is None or self._needs_reconnect:
            return True
        return (
            latest_conversation_id(messages) != self._conversation_id
            or len(messages) < self._seen_message_count
            or instructions != self._instructions
        )

    async def reset(self) -> None:
        """Finish session teardown before propagating caller cancellation."""
        await shielded_reset(self._reset)

    async def _reset(self) -> None:
        if self._bridge is not None:
            self._bridge.turns.cancel_pending("Session reset.")
        self._client = None
        if self._prompt_task is not None:
            self._prompt_task.cancel()
            await asyncio.gather(self._prompt_task, return_exceptions=True)
        self._prompt_task = None
        self._turn_in_progress = self._interrupting = False
        drain_queue(self._queue)
        if self._stack is not None:
            with contextlib.suppress(OSError, RuntimeError):
                await self._stack.aclose()
            self._stack = None
        if self._sandbox_dir is not None:
            self._sandbox_dir.cleanup()
            self._sandbox_dir = None
        self._conn = self._acp_session_id = self._thinking_option = None
        if self._bridge is not None:
            await self._bridge.stop()
        self._instructions = self._conversation_id = None
        self._effective_instructions = ""
        self._seen_message_count = 0
        self._needs_reconnect = False

    async def _interrupt_backend(self) -> None:
        if self._conn is not None and self._acp_session_id is not None:
            await self._conn.cancel(session_id=self._acp_session_id)

    def _release_pending_calls(self, reason: str) -> None:
        if self._bridge is not None:
            self._bridge.turns.cancel_pending(reason)

    def _turn_task(self) -> asyncio.Task[None] | None:
        return self._prompt_task

    def _is_connected(self) -> bool:
        return self._conn is not None and self._acp_session_id is not None

    def _wake_consumers(self) -> None:
        self._queue.put_nowait(StreamCancelled())

    def _discard_queued(self) -> None:
        drain_queue(self._queue)

    async def _apply_model_settings(self, model_settings: ModelSettings | None) -> None:
        if self._conn is not None and self._acp_session_id is not None:
            await apply_acp_thinking(
                self._conn, self._acp_session_id, self._thinking_option, model_settings
            )

    def _set_request_tools(self, params: ModelRequestParameters) -> list[ToolDefinition]:
        active_tools = bridge_tool_definitions(params)
        self.registered_tool_names = {td.name for td in active_tools}
        self.registered_tool_properties = {
            td.name: set((td.parameters_json_schema or {}).get("properties", {}).keys())
            for td in active_tools
        }
        self.allow_native_web_search = any(
            isinstance(t, WebSearchTool) for t in params.native_tools
        )
        return active_tools

    async def _ensure_connected(
        self,
        *,
        messages: Sequence[ModelMessage],
        instructions: str,
        model_request_parameters: ModelRequestParameters,
    ) -> bool:
        bridge = self._get_bridge()
        active_tools = self._set_request_tools(model_request_parameters)
        if not self._needs_reset(messages, instructions):
            bridge.sync_tools(active_tools)
            return False
        await self.reset()
        active_tools = self._set_request_tools(model_request_parameters)
        binary = self._provider.binary.path
        try:
            await self._connect(binary, active_tools, instructions)
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            await self.reset()
            msg = f"Failed to start Antigravity ACP ({binary}): {exc}\nRun `py login google-ai`."
            raise UserError(msg) from exc
        self._instructions = instructions
        self._conversation_id = latest_conversation_id(messages)
        return True

    async def _connect(self, binary: Path, tools: list[ToolDefinition], instructions: str) -> None:
        """Adopt the warm process, bridge and sandbox when they are ready, else start them."""
        warm = await claim_warm(self._provider) if tools else None
        if warm is not None and warm.bridge is not None:
            self._bridge = warm.bridge
        bridge = self._get_bridge()
        stack = self._stack = warm.stack if warm is not None else AsyncExitStack()
        client = warm.client.bind(self) if warm else AntigravityACPClient(session=self)
        bridge.sync_tools(tools)
        await bridge.start()
        if warm is not None:
            self._sandbox_dir = warm.sandbox
        elif tools:
            self._sandbox_dir = tempfile.TemporaryDirectory(prefix=SANDBOX_PREFIX)
        effective = format_acp_instructions(
            instructions,
            server_name=bridge.server_name,
            registered_tools=self.registered_tool_names,
        )
        launch = ACPSessionLaunch(
            client=client,
            binary_path=binary,
            disable_telemetry=self._provider.disable_telemetry,
            env=subprocess_env(),
            acp_cwd=self._sandbox_dir.name if self._sandbox_dir else str(Path.cwd()),
            server_name=bridge.server_name,
            bridge_url=bridge.url,
            bridge_headers=bridge.headers,
            effective_instructions=effective,
            model_name=self._model_name,
            process=warm.conn if warm is not None else None,
        )
        opened = await open_acp_session(stack, launch)
        self._conn, self._acp_session_id, self._thinking_option = opened
        self._client, self._effective_instructions = client, effective

    def _compose_prompt_text(self, messages: Sequence[ModelMessage], *, newly_started: bool) -> str:
        name = self._provider.name
        prompt_text = compose_prompt(messages, provider_name=name, live=not newly_started)
        attachments = extract_latest_user_attachments(messages)
        if len(prompt_text.strip()) == 0 and len(attachments) == 0:
            prompt_text = serialize_history_seed(messages) or "Continue."
        if newly_started:
            return wrap_turn_instructions(self._effective_instructions, prompt_text)
        return prompt_text

    async def start_or_resume_step(
        self,
        *,
        messages: Sequence[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        instructions: str | None = None,
    ) -> None:
        """Start a new ACP prompt or resume a suspended FastMCP tool call step."""
        resolved = extract_instructions(messages) if instructions is None else instructions
        newly_started = await self._ensure_connected(
            messages=messages,
            instructions=resolved,
            model_request_parameters=model_request_parameters,
        )
        self._seen_message_count = len(messages)
        bridge = self._get_bridge()
        tool_returns = extract_latest_tool_returns(messages)
        if (
            self._turn_in_progress
            and not self._interrupting
            and len(tool_returns) > 0
            and not newly_started
            and bridge.turns.deliver_tool_results(tool_returns)
        ):
            return
        if (self._turn_in_progress or self._interrupting) and not await self._settle_turn():
            await self.reset()
            await self._ensure_connected(
                messages=messages,
                instructions=resolved,
                model_request_parameters=model_request_parameters,
            )
            newly_started = True
            self._seen_message_count = len(messages)
        await self._apply_model_settings(model_settings)
        prompt_text = self._compose_prompt_text(messages, newly_started=newly_started)
        attachments = extract_latest_user_attachments(messages)
        prompt_blocks = build_acp_prompt_blocks(prompt_text, attachments)
        drain_queue(self._queue)
        if self._client is not None:
            self._client.reset_turn()
        bridge.turns.begin_turn()
        self._turn_in_progress = True
        self._prompt_task = asyncio.create_task(self._run_prompt(prompt_blocks))

    async def _run_prompt(self, prompt_blocks: list[object]) -> None:
        conn = self._conn
        session_id = self._acp_session_id
        if conn is None or session_id is None:
            return
        bridge = self._get_bridge()
        try:
            resp = await conn.prompt(session_id=session_id, prompt=prompt_blocks)
            raw_usage = getattr(resp, "usage", None)
            if raw_usage is not None:
                await self._queue.put(UsageEvent(usage=usage_from_acp(raw_usage)))
            stop_reason = getattr(resp, "stop_reason", None)
            self._turn_in_progress = False
            clean = bridge.turns.finish_turn() or self._interrupting or stop_reason == "cancelled"
            self._needs_reconnect = self._needs_reconnect or not clean
            self._interrupting = False
            finish_reason = map_stop_reason(stop_reason)
            await self._queue.put(StepBoundary(turn_complete=True, finish_reason=finish_reason))
        except asyncio.CancelledError:
            self._turn_in_progress = self._interrupting = False
            self._needs_reconnect = True
            bridge.turns.cancel_pending("Antigravity prompt cancelled.")
            raise
        except (OSError, RuntimeError, ValueError, LookupError) as exc:
            self._turn_in_progress = self._interrupting = False
            self._needs_reconnect = True
            bridge.turns.cancel_pending("Antigravity prompt failed.")
            await self._queue.put(exc)

    async def next_event(self) -> QueueItem:
        """Await the next translated ACP event from the active prompt."""
        return await self._queue.get()
