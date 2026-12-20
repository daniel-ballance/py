"""Background reader that turns Claude Agent SDK messages into queued stream items."""

import asyncio

from pydantic_ai.messages import FinishReason
lazy from claude_agent_sdk import (
    AssistantMessage,
    ClaudeSDKClient,
    ClaudeSDKError,
    ResultMessage,
    StreamEvent,
    UserMessage,
)

from py_agent.providers._bridge_interrupt import INTERRUPTED_REASON
from py_agent.providers.claude.events import extract_bridged_tool_calls, has_tool_result_blocks
from py_agent.providers.claude.settings import (
    StepBoundary,
    StreamCancelled,
    extract_stream_stop_reason,
    format_result_error,
    map_stop_reason,
)
lazy from py_agent.providers._mcp_bridge import FastMCPToolBridge

type ClaudeQueueItem = (
    StreamEvent
    | AssistantMessage
    | UserMessage
    | ResultMessage
    | StepBoundary
    | StreamCancelled
    | Exception
)


class ClaudePumpMixin:
    """Reads one Claude Code turn into the queue and records how it ended.

    A turn the user interrupted ends with an `error_during_execution` result. Claude Code's
    session is still healthy then, so it is closed cleanly and the next prompt reuses it.
    """

    _client: ClaudeSDKClient | None
    _queue: asyncio.Queue[ClaudeQueueItem]
    _turn_in_progress: bool
    _needs_reconnect: bool
    _interrupting: bool
    native_call_ids: dict[str, str]

    @property
    def bridge(self) -> FastMCPToolBridge:
        """Return the FastMCP bridge serving Py's tools to Claude Code."""
        raise NotImplementedError

    async def _handle_result_message(
        self,
        message: ResultMessage,
        last_stop_reason: str | None,
    ) -> None:
        await self._queue.put(message)
        self._turn_in_progress = False
        interrupted, self._interrupting = self._interrupting, False
        error = format_result_error(
            is_error=message.is_error, errors=message.errors, result=message.result
        )
        finish_reason: FinishReason
        if interrupted:
            self.bridge.turns.cancel_pending(INTERRUPTED_REASON)
            error, finish_reason = None, "stop"
        elif message.is_error:
            self.bridge.turns.cancel_pending("Claude prompt failed.")
            self._needs_reconnect = True
            finish_reason = "error"
        else:
            self._needs_reconnect = not self.bridge.turns.finish_turn()
            finish_reason = map_stop_reason(message.stop_reason or last_stop_reason, default="stop")
        await self._queue.put(
            StepBoundary(
                turn_complete=True,
                finish_reason=finish_reason,
                error=error,
                api_error_status=message.api_error_status if error is not None else None,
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
            if not self._interrupting:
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
        self._interrupting = False
        self.bridge.turns.cancel_pending(reason)

    async def _pump_response(self) -> None:
        client = self._client
        if client is None:
            return
        mcp_prefix = self.bridge.mcp_tool_prefix()
        last_stop_reason: str | None = None
        try:
            async for message in client.receive_response():
                done, last_stop_reason = await self._dispatch_message(
                    message, mcp_prefix, last_stop_reason
                )
                if done:
                    return
        except asyncio.CancelledError:
            self._abort_pump("Claude prompt cancelled.")
            raise
        except (OSError, RuntimeError, ValueError, LookupError, ClaudeSDKError) as exc:
            self._abort_pump("Claude prompt failed.")
            await self._queue.put(exc)
            return
        self._abort_pump("Claude response ended early.")
        await self._queue.put(RuntimeError("Claude response ended before a result message."))
