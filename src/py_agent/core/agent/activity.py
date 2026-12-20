"""Capability emitting typed events for nested tool calls inside CodeMode."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from pydantic_ai import CallToolsNode, ModelRequestNode, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult
from pydantic_ai.messages import CapabilityEvent, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.tools import ToolDefinition

from py_agent.plugins import ToolHeaderRenderer

MAX_SUMMARY_ARG_CHARS = 60
REPLAY_SUMMARIES = "py.tool_summaries"


def _is_nested_code_mode_tool(ctx: RunContext[None], call: ToolCallPart) -> bool:
    """Nested invocations have no corresponding model-generated call in this step."""
    response = next((m for m in reversed(ctx.messages) if isinstance(m, ModelResponse)), None)
    return response is None or all(
        item.tool_call_id != call.tool_call_id for item in response.tool_calls
    )


@dataclass(kw_only=True)
class CodeModeToolActivityEvent(CapabilityEvent, namespace="py_code_mode"):
    """Internal capability event announcing nested CodeMode tool lifecycle steps."""

    nested_tool_name: str
    nested_tool_call_id: str
    status: Literal["started", "finished"]
    summary: str
    path: str | None = None
    missing: bool = False
    edits: list[dict[str, str]] = field(default_factory=list)


def missing_path(kind: object, path: object, result: object) -> bool:
    """Distinguish a missing path even when the harness reports a successful lookup."""
    return (
        kind in ("file_system.read_file", "file_system.file_info")
        and result == f"Path not found: {path}"
    )


def edit_pairs(args: object) -> list[dict[str, str]]:
    """Expose only replacement text from public filesystem edits."""
    if not isinstance(args, dict):
        return []
    edits = args.get("replacements")
    return [
        {"old_text": part["old_text"], "new_text": part["new_text"]}
        for part in (edits if isinstance(edits, list) else [args])
        if isinstance(part, dict)
        and isinstance(part.get("old_text"), str)
        and isinstance(part.get("new_text"), str)
    ]


def summarize_tool_call(tool_name: str, args: Mapping[str, object]) -> str:
    """Build a compact single-line summary of a nested tool invocation."""
    for key in ("path", "pattern", "command", "query", "task_id", "content"):
        raw = args.get(key)
        if isinstance(raw, str) and len(raw.strip()) > 0:
            first_line = raw.strip().splitlines()[0]
            clipped = (
                first_line
                if len(first_line) <= MAX_SUMMARY_ARG_CHARS
                else f"{first_line[:MAX_SUMMARY_ARG_CHARS]}…"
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
    summaries: dict[str, ToolHeaderRenderer] = field(default_factory=dict)

    def _summary(self, name: str, args: Mapping[str, object]) -> str:
        if (render := self.summaries.get(name)) is not None:
            return render(name, args) or summarize_tool_call(name, args)
        return summarize_tool_call(name, args)

    def _record(self, part: ToolReturnPart) -> None:
        if part.tool_name != "run_code" or not isinstance(part.metadata, dict):
            return
        calls = part.metadata.get("tool_calls")
        if not isinstance(calls, dict):
            return
        labels = []
        for call in calls.values():
            if not isinstance(call, ToolCallPart) or call.ui_visibility not in (None, "public"):
                continue
            render = self.summaries.get(call.tool_name)
            if render is not None and isinstance(call.args, dict):
                label = render(call.tool_name, call.args)
                if label is not None and label:
                    labels.append(label)
        if labels:
            part.metadata = {**part.metadata, REPLAY_SUMMARIES: labels}

    async def after_node_run(
        self, ctx: RunContext[None], *, node: AgentNode[None], result: NodeResult[None]
    ) -> NodeResult[None]:
        """Save only plugin-approved labels before step persistence freezes the result."""
        _ = ctx
        if (
            self.summaries
            and isinstance(node, CallToolsNode)
            and isinstance(result, ModelRequestNode)
        ):
            for part in result.request.parts:
                if isinstance(part, ToolReturnPart):
                    self._record(part)
        return result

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
        if _is_nested_code_mode_tool(ctx, call):
            await ctx.emit(
                CodeModeToolActivityEvent(
                    nested_tool_name=call.tool_name,
                    nested_tool_call_id=call.tool_call_id,
                    status="started",
                    path=path if isinstance(path := args.get("path"), str) else None,
                    summary=self._summary(call.tool_name, args),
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
        if _is_nested_code_mode_tool(ctx, call):
            await ctx.emit(
                CodeModeToolActivityEvent(
                    nested_tool_name=call.tool_name,
                    nested_tool_call_id=call.tool_call_id,
                    status="finished",
                    missing=missing_path(call.tool_kind, args.get("path"), result),
                    edits=edit_pairs(call.args)
                    if call.tool_kind == "file_system.edit_file"
                    and call.ui_visibility in (None, "public")
                    else [],
                    summary=self._summary(call.tool_name, args),
                )
            )
        return result
