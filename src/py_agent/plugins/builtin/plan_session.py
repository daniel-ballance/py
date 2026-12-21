"""Keep structured plan checkpoints and Harness reminders across history changes."""

from dataclasses import dataclass, replace
from pathlib import Path

from pydantic_ai import CallToolsNode, ModelRequestNode, RunContext
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelSource,
    ToolCallPart,
    ToolReturnPart,
    post_compaction_window,
)
from pydantic_ai_harness.planning import PlanItem, PlanReminderPart, render_plan

from py_agent.plugins.builtin.plan_store import open_plan_store, read_plan_items_if_exists
from py_agent.plugins.builtin.plan_view import describe_change
from py_agent.plugins.session import PanelChangeEvent, SessionExtension

_PLAN = "py.plan"
_WRITES = {"write_plan", "add_task", "update_task_status", "update_task_statuses", "remove_task"}


def _checkpoint(messages: list[ModelMessage]) -> list[PlanItem]:
    """Read the newest stored checklist, including an idle clear recorded by Harness."""
    for message in reversed(messages):
        saved = (message.metadata or {}).get(_PLAN)
        if saved is None and isinstance(message, ModelRequest):
            for part in reversed(message.parts):
                if not isinstance(part, PlanReminderPart):
                    continue
                if part.content == render_plan([]):
                    return []
                saved = (part.metadata or {}).get(_PLAN)
                break
        if isinstance(saved, list):
            return [PlanItem.model_validate(item) for item in saved]
    return []


def _stamp(message: ModelMessage | PlanReminderPart, items: list[PlanItem]) -> None:
    message.metadata = {
        **(message.metadata or {}),
        _PLAN: [item.model_dump(mode="json") for item in items],
    }


def _plan_return(request: ModelRequest) -> tuple[ToolReturnPart, bool] | None:
    """Collapse a Code Mode card only when all actions and output belong to the plan."""
    for part in reversed(request.parts):
        if not isinstance(part, ToolReturnPart):
            continue
        if part.tool_name in _WRITES:
            return part, part.outcome == "success"
        if part.tool_name != "run_code" or not isinstance(part.metadata, dict):
            continue
        calls = part.metadata.get("tool_calls", {})
        results = part.metadata.get("tool_returns", {})
        if not isinstance(calls, dict) or not isinstance(results, dict):
            continue
        names = {call.tool_name for call in calls.values() if isinstance(call, ToolCallPart)}
        if names & _WRITES:
            only_plan = (
                names <= _WRITES
                and part.outcome == "success"
                and any(
                    isinstance(result, ToolReturnPart) and part.content == result.content
                    for result in results.values()
                )
            )
            return part, only_plan
    return None


def _visible(messages: list[ModelMessage], items: list[PlanItem]) -> bool:
    for message in reversed(post_compaction_window(messages)):
        if not isinstance(message, ModelRequest):
            continue
        for part in reversed(message.parts):
            if isinstance(part, PlanReminderPart):
                return part.content == render_plan(items)
            if (
                isinstance(part, ToolReturnPart)
                and _PLAN in (message.metadata or {})
                and "</plan_reminder>" in str(part.content)
            ):
                return _checkpoint([message]) == items
    return False


@dataclass(kw_only=True)
class PlanSession(SessionExtension):
    database: Path

    async def after_node_run(
        self, ctx: RunContext[None], *, node: AgentNode[None], result: NodeResult[None]
    ) -> NodeResult[None]:
        """Take the same settled tool boundary as StepPersistence, before it freezes history."""
        if not isinstance(node, CallToolsNode):
            return result
        request = result.request if isinstance(result, ModelRequestNode) else None
        changed = _plan_return(request) if request is not None else None
        if changed is None and ctx.run_step > 1:
            return result
        before = _checkpoint(ctx.messages)
        current = await read_plan_items_if_exists(self.database, ctx.conversation_id or "default")
        if current != before:
            _stamp(request if request is not None else node.model_response, current)
            if changed is not None:
                part, compact = changed
                change = describe_change(before, current, compact=compact)
                await ctx.emit(PanelChangeEvent.record(part, change))
        return result

    async def delete_session(self, thread_id: str) -> None:
        """Clear persisted plan state for a deleted or aborted conversation."""
        if self.database.is_file():
            await open_plan_store(self.database, thread_id).set_items([])

    async def stamp_current_plan(self, thread_id: str, messages: list[ModelMessage]) -> None:
        """Stamp current plans.db state onto the final message during crash recovery."""
        if not messages:
            return
        items = await read_plan_items_if_exists(self.database, thread_id)
        if _checkpoint(messages) != items:
            messages[-1] = replace(messages[-1])
            _stamp(messages[-1], items)

    async def fork_session(
        self, source: str, target: str, messages: list[ModelMessage], *, current: bool
    ) -> None:
        items = (
            await read_plan_items_if_exists(self.database, source)
            if current
            else _checkpoint(messages)
        )
        if items:
            await open_plan_store(self.database, target).set_items(items)
        if messages and _checkpoint(messages) != items:
            messages[-1] = replace(messages[-1])
            _stamp(messages[-1], items)

    async def after_compaction(
        self, thread: str, messages: list[ModelMessage], kept_from: int
    ) -> int:
        """Reintroduce the plan as agent-authored data on the very first post-cutover request."""
        items = await read_plan_items_if_exists(self.database, thread)
        if not items or _visible(messages, items):
            return kept_from
        reminder = PlanReminderPart(
            content=render_plan(items), source=ModelSource("agent"), capability_id="planning"
        )
        _stamp(reminder, items)
        messages.insert(kept_from, ModelRequest(parts=[reminder]))
        return kept_from + 1
