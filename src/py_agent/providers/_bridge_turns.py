"""Per-turn coordinator for suspended FastMCP bridged tool calls."""

import asyncio
import json
from collections.abc import Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass, field

from py_agent._shims.antigravity_cli.bridge import strip_synthetic_tool_summary
from py_agent.providers._common import ToolResultPayload

type _CallKey = tuple[str, str]


@dataclass(slots=True)
class _PendingCall:
    call_id: str | None = None
    waiter: asyncio.Future[ToolResultPayload] | None = None
    result: ToolResultPayload | None = None


@dataclass(eq=False, slots=True)
class _BridgeTurn:
    calls: dict[_CallKey, _PendingCall] = field(default_factory=dict)
    keys_by_id: dict[str, _CallKey] = field(default_factory=dict)
    error: str | None = None


class BridgeTurnCoordinator:
    """Tracks pending bridged tool calls and resolves suspended MCP HTTP handlers."""

    def __init__(self, *, ignore_tool_summary: bool = False) -> None:
        self._ignore_tool_summary = ignore_tool_summary
        self._tool_properties: dict[str, set[str]] = {}
        self._turn: _BridgeTurn | None = None
        self._http_turn: ContextVar[_BridgeTurn | None] = ContextVar("py_mcp_turn", default=None)

    def set_tool_properties(self, properties: dict[str, set[str]]) -> None:
        """Record declared parameter names for each registered bridged tool."""
        self._tool_properties = properties

    def bind_http_turn(self) -> Token[_BridgeTurn | None]:
        """Capture the active turn into the current HTTP request context."""
        return self._http_turn.set(self._turn)

    def unbind_http_turn(self, token: Token[_BridgeTurn | None]) -> None:
        """Restore the previous HTTP turn ContextVar token."""
        self._http_turn.reset(token)

    def begin_turn(self) -> None:
        """Start tracking pending bridged tool calls for a new prompt turn."""
        self._turn = _BridgeTurn()

    def finish_turn(self) -> bool:
        """Close a completed prompt turn and return whether the backend can be reused."""
        turn = self._turn
        clean = turn is not None and turn.error is None and len(turn.calls) == 0
        self.cancel_pending("Py prompt ended.")
        return clean

    def _call_key(self, tool_name: str, arguments: dict[str, object]) -> _CallKey:
        cleaned = (
            strip_synthetic_tool_summary(arguments, self._tool_properties.get(tool_name))
            if self._ignore_tool_summary
            else arguments
        )
        return tool_name, json.dumps(cleaned, sort_keys=True, ensure_ascii=False, default=str)

    def expect_call(self, call_id: str, tool_name: str, arguments: dict[str, object]) -> None:
        """Register a provider-side tool call ID before returning it to Pydantic AI."""
        turn = self._turn
        if turn is None:
            msg = "No active Py prompt for this call."
            raise RuntimeError(msg)
        key = self._call_key(tool_name, arguments)
        call = turn.calls.setdefault(key, _PendingCall())
        if call.call_id is not None or call_id in turn.keys_by_id:
            reason = "Cannot correlate overlapping MCP calls with identical tools and arguments."
            self.cancel_pending(reason)
            raise RuntimeError(reason)
        call.call_id = call_id
        turn.keys_by_id[call_id] = key

    async def await_tool_result(
        self,
        tool_name: str,
        arguments: dict[str, object],
    ) -> ToolResultPayload:
        """Suspend an incoming FastMCP tool invocation until Pydantic AI delivers its return."""
        turn = self._http_turn.get()
        if turn is None or turn is not self._turn:
            reason = turn.error if turn is not None else None
            return ToolResultPayload(
                tool_name,
                reason or "No active Py prompt for this call.",
                is_error=True,
            )
        key = self._call_key(tool_name, arguments)
        call = turn.calls.setdefault(key, _PendingCall())
        if call.waiter is not None:
            reason = "Cannot correlate overlapping MCP calls with identical tools and arguments."
            self.cancel_pending(reason)
            return ToolResultPayload(tool_name, reason, is_error=True)
        try:
            if call.result is not None:
                result = call.result
            else:
                call.waiter = asyncio.get_running_loop().create_future()
                result = await call.waiter
        except asyncio.CancelledError:
            if turn is self._turn:
                self.cancel_pending("MCP tool request cancelled.")
            raise
        else:
            if turn.error is not None:
                return ToolResultPayload(tool_name, turn.error, is_error=True)
            return result
        finally:
            turn.calls.pop(key, None)
            if call.call_id is not None:
                turn.keys_by_id.pop(call.call_id, None)

    def deliver_tool_results(self, payloads: Sequence[ToolResultPayload]) -> bool:
        """Resolve suspended MCP handlers matching IDs announced in the active turn."""
        turn = self._turn
        if turn is None:
            return False
        matched = False
        for payload in payloads:
            if payload.tool_call_id is None:
                continue
            key = turn.keys_by_id.get(payload.tool_call_id)
            if key is None or key[0] != payload.tool_name:
                continue
            matched = True
            call = turn.calls[key]
            if call.result is not None:
                continue
            call.result = payload
            if call.waiter is not None and not call.waiter.done():
                call.waiter.set_result(payload)
        return matched

    def cancel_pending(self, reason: str = "Turn cancelled.") -> None:
        """Revoke turn admission and release every handler currently waiting."""
        turn, self._turn = self._turn, None
        if turn is None:
            return
        turn.error = reason
        for (tool_name, _), call in turn.calls.items():
            if call.waiter is not None and not call.waiter.done():
                call.waiter.set_result(ToolResultPayload(tool_name, reason, is_error=True))
        turn.calls.clear()
        turn.keys_by_id.clear()
