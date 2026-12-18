"""Capability emitting typed events for nested tool calls inside CodeMode."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import CapabilityEvent, ToolCallPart
from pydantic_ai.tools import ToolDefinition

TOP_LEVEL_TOOLS: frozenset[str] = frozenset(
    {"run_code", "shell", "load_capability", "delegate_task"}
)
MAX_SUMMARY_ARG_CHARS = 60


@dataclass(kw_only=True)
class CodeModeToolActivityEvent(CapabilityEvent, namespace="py_code_mode"):
    """Internal capability event announcing nested CodeMode tool lifecycle steps."""

    nested_tool_name: str
    nested_tool_call_id: str
    status: Literal["started", "finished"]
    summary: str


def summarize_tool_call(tool_name: str, args: Mapping[str, object]) -> str:
    """Build a compact single-line summary of a nested tool invocation."""
    for key in ("path", "pattern", "command", "query", "task_id", "content"):
        raw = args.get(key)
        if isinstance(raw, str) and len(raw) > 0:
            clipped = (
                raw if len(raw) <= MAX_SUMMARY_ARG_CHARS else f"{raw[:MAX_SUMMARY_ARG_CHARS]}…"
            )
            return f"{tool_name}({clipped})"
    items = args.get("items")
    if isinstance(items, list):
        noun = "item" if len(items) == 1 else "items"
        return f"{tool_name}({len(items)} {noun})"
    return f"{tool_name}()"


@dataclass
class CodeModeActivityCapability(AbstractCapability[None]):
    """Observes nested tool execution inside CodeMode and emits typed activity events."""

    id: str | None = "py_code_mode_activity"

    async def before_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, object],
    ) -> dict[str, object]:
        """Emit a started activity event for nested tools executed inside CodeMode."""
        _ = tool_def
        if call.tool_name not in TOP_LEVEL_TOOLS:
            await ctx.emit(
                CodeModeToolActivityEvent(
                    nested_tool_name=call.tool_name,
                    nested_tool_call_id=call.tool_call_id,
                    status="started",
                    summary=summarize_tool_call(call.tool_name, args),
                )
            )
        return args

    async def after_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, object],
        result: object,
    ) -> object:
        """Emit a finished activity event for nested tools executed inside CodeMode."""
        _ = tool_def
        if call.tool_name not in TOP_LEVEL_TOOLS:
            await ctx.emit(
                CodeModeToolActivityEvent(
                    nested_tool_name=call.tool_name,
                    nested_tool_call_id=call.tool_call_id,
                    status="finished",
                    summary=summarize_tool_call(call.tool_name, args),
                )
            )
        return result
