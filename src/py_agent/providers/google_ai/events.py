"""ACP event translation and tool permission handling for Google Antigravity."""

from dataclasses import dataclass
from typing import Protocol, Self

from acp import schema
from pydantic_ai.messages import FinishReason
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.usage import RequestUsage

from py_agent._shims.antigravity_cli.bridge import (
    match_bridged_tool_name,
    strip_synthetic_tool_summary,
)

_AGY_WEB_SEARCH_TOOL_NAMES: frozenset[str] = frozenset({"search_web", "web_search"})
_ACP_STOP_REASON_MAP: dict[str, FinishReason] = {
    "end_turn": "stop",
    "max_tokens": "length",
    "max_turn_requests": "length",
    "refusal": "content_filter",
    "cancelled": "stop",
}


@dataclass(frozen=True, slots=True)
class TextChunkEvent:
    """Streamed text chunk emitted by ACP."""

    text: str


@dataclass(frozen=True, slots=True)
class ThoughtChunkEvent:
    """Streamed thought/reasoning chunk emitted by ACP."""

    text: str


@dataclass(frozen=True, slots=True)
class ToolCallEvent:
    """Bridged MCP tool invocation requested by Antigravity."""

    tool_call_id: str
    tool_name: str
    args: dict[str, object]


@dataclass(frozen=True, slots=True)
class NativeToolCallEvent:
    """Native web search invocation executed inside Antigravity."""

    tool_call_id: str
    tool_name: str
    args: dict[str, object]


@dataclass(frozen=True, slots=True)
class NativeToolReturnEvent:
    """Native web search completion reported by Antigravity."""

    tool_call_id: str
    tool_name: str
    content: object
    failed: bool = False


@dataclass(frozen=True, slots=True)
class UsageEvent:
    """Token usage summary returned on prompt completion."""

    usage: RequestUsage


@dataclass(frozen=True, slots=True)
class StepBoundary:
    """Sentinel closing one Pydantic AI streaming step."""

    turn_complete: bool
    finish_reason: FinishReason = "stop"
    error: str | None = None


@dataclass(frozen=True, slots=True)
class StreamCancelled:
    """Sentinel waking a cancelled ACP stream iterator."""


type QueueItem = (
    TextChunkEvent
    | ThoughtChunkEvent
    | ToolCallEvent
    | NativeToolCallEvent
    | NativeToolReturnEvent
    | UsageEvent
    | StepBoundary
    | StreamCancelled
    | Exception
)


class ACPSessionHost(Protocol):
    """Minimal session interface consumed by AntigravityACPClient."""

    @property
    def server_name(self) -> str: ...
    @property
    def registered_tool_names(self) -> set[str]: ...
    @property
    def registered_tool_properties(self) -> dict[str, set[str]]: ...
    @property
    def allow_native_web_search(self) -> bool: ...
    def accepts_updates(self, client: AntigravityACPClient, session_id: str) -> bool: ...
    def expect_bridged_call(
        self, call_id: str, tool_name: str, args: dict[str, object]
    ) -> None: ...
    async def enqueue(self, item: QueueItem) -> None: ...


def map_stop_reason(stop_reason: object) -> FinishReason:
    """Map an ACP stop_reason string to Pydantic AI FinishReason."""
    if stop_reason is None:
        return "stop"
    return _ACP_STOP_REASON_MAP.get(str(stop_reason), "stop")


def usage_from_acp(usage: object) -> RequestUsage:
    """Convert an ACP usage object into RequestUsage."""
    if usage is None:
        return RequestUsage()
    thought_tokens = int(getattr(usage, "thought_tokens", 0) or 0)
    details = {"thoughts_tokens": thought_tokens} if thought_tokens > 0 else {}
    return RequestUsage(
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        cache_read_tokens=int(getattr(usage, "cached_read_tokens", 0) or 0),
        cache_write_tokens=int(getattr(usage, "cached_write_tokens", 0) or 0),
        output_reasoning_tokens=thought_tokens,
        details=details,
    )


class _IdleHost:
    """Stand in for a session while a warm process has none: accept nothing, allow nothing."""

    server_name = ""
    allow_native_web_search = False

    @property
    def registered_tool_names(self) -> set[str]:
        return set()

    @property
    def registered_tool_properties(self) -> dict[str, set[str]]:
        return {}

    def accepts_updates(self, client: AntigravityACPClient, session_id: str) -> bool:
        _ = (client, session_id)
        return False

    def expect_bridged_call(self, call_id: str, tool_name: str, args: dict[str, object]) -> None:
        _ = (call_id, tool_name, args)

    async def enqueue(self, item: QueueItem) -> None:
        _ = item


IDLE_HOST: ACPSessionHost = _IdleHost()


class AntigravityACPClient:
    """ACP Client translating Antigravity notifications and permissions to Py."""

    def __init__(self, *, session: ACPSessionHost) -> None:
        self._session = session
        self._emitted_tool_calls: set[str] = set()
        self._emitted_native_calls: set[str] = set()
        self._emitted_native_returns: set[str] = set()

    def bind(self, session: ACPSessionHost) -> Self:
        """Hand a warm process's client to the session that claimed it."""
        self._session = session
        return self

    def reset_turn(self) -> None:
        """Clear per-turn emitted tool call tracking sets."""
        self._emitted_tool_calls.clear()
        self._emitted_native_calls.clear()
        self._emitted_native_returns.clear()

    def _is_allowed_native_web_search(self, name: str | None) -> bool:
        return (
            self._session.allow_native_web_search
            and name is not None
            and name.lower() in _AGY_WEB_SEARCH_TOOL_NAMES
        )

    def _bridged_call(self, name: str | None, payload: object) -> tuple[str | None, object]:
        """Match both direct ACP names and Antigravity's explicit MCP envelope."""
        registered = self._session.registered_tool_names
        server = self._session.server_name
        if name == "call_mcp_tool":
            if isinstance(payload, dict) and payload.get("ServerName") == server:
                tool, args = payload.get("ToolName"), payload.get("Arguments")
                if isinstance(tool, str) and tool in registered and isinstance(args, dict):
                    return tool, args
            return None, None
        return match_bridged_tool_name(name, server_name=server, registered=registered), payload

    async def _handle_native_web_search(
        self,
        update: schema.ToolCallStart | schema.ToolCallProgress,
    ) -> None:
        call_id = update.tool_call_id
        raw_input = update.raw_input
        args: dict[str, object] = (
            dict(raw_input)
            if isinstance(raw_input, dict)
            else ({"query": raw_input} if raw_input is not None else {})
        )
        if call_id not in self._emitted_native_calls:
            self._emitted_native_calls.add(call_id)
            await self._session.enqueue(
                NativeToolCallEvent(tool_call_id=call_id, tool_name=WebSearchTool.kind, args=args)
            )
        status = str(getattr(update, "status", "") or "").lower()
        if status in ("completed", "failed") and call_id not in self._emitted_native_returns:
            self._emitted_native_returns.add(call_id)
            raw_output = getattr(update, "raw_output", None)
            content = raw_output if raw_output is not None else (update.title or "")
            await self._session.enqueue(
                NativeToolReturnEvent(
                    tool_call_id=call_id,
                    tool_name=WebSearchTool.kind,
                    content=content,
                    failed=(status == "failed"),
                )
            )

    async def _handle_tool_update(
        self,
        update: schema.ToolCallStart | schema.ToolCallProgress,
    ) -> None:
        call_id = update.tool_call_id
        candidate = getattr(update, "name", None) or update.title
        py_tool, payload = self._bridged_call(candidate, update.raw_input)
        if py_tool is None:
            if call_id in self._emitted_native_calls or self._is_allowed_native_web_search(
                candidate
            ):
                await self._handle_native_web_search(update)
            return
        if call_id in self._emitted_tool_calls or payload is None:
            return
        raw_args: dict[str, object] = (
            dict(payload) if isinstance(payload, dict) else {"input": payload}
        )
        args = strip_synthetic_tool_summary(
            raw_args, self._session.registered_tool_properties.get(py_tool)
        )
        try:
            self._session.expect_bridged_call(call_id, py_tool, args)
        except RuntimeError as exc:
            await self._session.enqueue(exc)
            return
        self._emitted_tool_calls.add(call_id)
        await self._session.enqueue(
            ToolCallEvent(tool_call_id=call_id, tool_name=py_tool, args=args)
        )
        await self._session.enqueue(StepBoundary(turn_complete=False, finish_reason="tool_call"))

    async def session_update(self, session_id: str, update: object, **kwargs: object) -> None:
        """Handle streamed ACP session_update notifications."""
        _ = kwargs
        if not self._session.accepts_updates(self, session_id):
            return
        if isinstance(update, schema.AgentThoughtChunk):
            text = getattr(update.content, "text", None)
            if isinstance(text, str) and len(text) > 0:
                await self._session.enqueue(ThoughtChunkEvent(text=text))
            return
        if isinstance(update, schema.AgentMessageChunk):
            text = getattr(update.content, "text", None)
            if isinstance(text, str) and len(text) > 0:
                await self._session.enqueue(TextChunkEvent(text=text))
            return
        if isinstance(update, (schema.ToolCallStart, schema.ToolCallProgress)):
            await self._handle_tool_update(update)

    async def request_permission(
        self,
        session_id: str,
        tool_call: schema.ToolCallUpdate,
        options: list[schema.PermissionOption],
        **kwargs: object,
    ) -> schema.RequestPermissionResponse:
        """Allow ONLY Py's bridged MCP tools and explicitly requested native web search."""
        _ = kwargs
        candidate = getattr(tool_call, "name", None) or getattr(tool_call, "title", None)
        py_tool, _payload = self._bridged_call(candidate, tool_call.raw_input)
        if self._session.accepts_updates(self, session_id) and (
            py_tool is not None or self._is_allowed_native_web_search(candidate)
        ):
            allow_opt = next(
                (o for o in options if getattr(o, "kind", "") in ("allow_once", "allow_always")),
                None,
            )
            if allow_opt is not None:
                return schema.RequestPermissionResponse(
                    outcome=schema.AllowedOutcome(outcome="selected", option_id=allow_opt.option_id)
                )
        return schema.RequestPermissionResponse(outcome=schema.DeniedOutcome(outcome="cancelled"))
