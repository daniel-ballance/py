"""Capability emitting typed events for nested tool calls inside CodeMode."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from time import monotonic

from pydantic_ai import CallToolsNode, ModelRequestNode, RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapToolExecuteHandler, on_event
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult
from pydantic_ai.exceptions import ModelRetry, ToolFailed, ToolFailedError, ToolRetryError
from pydantic_ai.messages import (
    CapabilityEvent,
    FunctionToolResultEvent,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_harness.code_mode import SpeculativeCallClaimedEvent
from pydantic_ai_harness.file_system import FileEditedEvent

from py_agent.core.agent.code_group import Script, public_args
from py_agent.plugins import ToolHeaderRenderer
from py_agent.plugins.recall_view import RECALL_TOOLS, recall_title
from py_agent.plugins.tool_activity import CodeCall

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

    row: CodeCall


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
        if name in RECALL_TOOLS:
            return recall_title(name, args)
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

    async def for_run(self, ctx: RunContext[None]) -> CodeModeActivityCapability:
        _ = ctx
        return CodeModeActivityCapability(summaries=self.summaries)

    _scripts: dict[str, Script] = field(default_factory=dict)
    _diffs: dict[str, str] = field(default_factory=dict)
    _speculative: dict[str, CodeCall] = field(default_factory=dict)

    @on_event(FileEditedEvent)
    async def edited(self, ctx: RunContext[None], event: FileEditedEvent) -> None:
        key = event.tool_call_id
        if key is None:
            return
        owner = next((s for s in self._scripts.values() if key in s.calls), None)
        if owner is None or owner.calls[key].status == "started":
            self._diffs[key] = event.diff
        elif (row := owner.attach_diff(key, event.diff)) is not None:
            await ctx.emit(CodeModeToolActivityEvent(row=row.model_copy(deep=True)))

    @on_event(SpeculativeCallClaimedEvent)
    async def claimed(self, ctx: RunContext[None], event: SpeculativeCallClaimedEvent) -> None:
        """Publish speculative reads only once the interpreter actually uses them."""
        row = self._speculative.pop(event.launch_id, None)
        if row is not None:
            row.tool_call_id = event.nested_tool_call_id
            self._scripts.setdefault(row.parent, Script()).calls[row.tool_call_id] = row
            started = CodeCall(
                tool_call_id=row.tool_call_id,
                tool_name=row.tool_name,
                card_args=row.card_args,
                summary=row.summary,
            )
            await ctx.emit(CodeModeToolActivityEvent(row=started))
            await ctx.emit(CodeModeToolActivityEvent(row=row))

    @on_event(FunctionToolResultEvent)
    async def settled(self, ctx: RunContext[None], event: FunctionToolResultEvent) -> None:
        _ = ctx
        part = event.part
        if part.tool_name == "run_code" and part.ui_visibility in (None, "public"):
            self._scripts.pop(part.tool_call_id, Script()).annotate(part)

    async def wrap_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, object],
        handler: WrapToolExecuteHandler,
    ) -> object:
        """Record only public dispatches, preserving the original result and error semantics."""
        _ = tool_def
        if call.tool_name == "run_code":
            self._scripts.setdefault(call.tool_call_id, Script())
        if call.ui_visibility not in (None, "public") or not _is_nested_code_mode_tool(ctx, call):
            return await handler(args)
        key = call.tool_call_id
        row = CodeCall(
            tool_call_id=key,
            tool_name=call.tool_name,
            card_args=public_args(call),
            summary=self._summary(call.tool_name, args),
        )
        script = self._scripts.setdefault(row.parent, Script())
        speculative = "__spec_" in key
        if speculative:
            self._speculative[key] = row
        else:
            script.calls[key] = row
            await ctx.emit(CodeModeToolActivityEvent(row=row.model_copy(deep=True)))
        started = monotonic()
        try:
            result = await handler(args)
        except (ModelRetry, ToolFailed, ToolRetryError, ToolFailedError) as exc:
            script.fail(row, exc)
            raise
        else:
            script.finish(row, call, result, self._diffs.pop(key, ""))
            return result
        finally:
            row.elapsed = round(monotonic() - started, 3)
            if not speculative and row.status != "started":
                await ctx.emit(CodeModeToolActivityEvent(row=row))
