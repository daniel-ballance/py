"""Display Harness Planning's authoritative conversation-scoped task list."""

from pathlib import Path
from typing import TYPE_CHECKING

lazy from pydantic_ai_harness import Planning
lazy from pydantic_ai_harness.planning import PlanItem, SqlitePlanStore, render_plan

from py_agent.config.paths import ensure_database_directory
from py_agent.plugins.contracts import CoreCapability, PluginContext, PyPlugin
from py_agent.protocol import PanelSpec, PanelView

if TYPE_CHECKING:
    from pydantic_ai import RunContext

MAX_VISIBLE_TASKS = 10
_MARKS = {"in_progress": "▶", "pending": "○", "blocked": "!", "completed": "✓", "cancelled": "-"}


def _open_plan_store(db_path: Path, session: str) -> SqlitePlanStore:
    ensure_database_directory(db_path)
    return SqlitePlanStore(str(db_path), session=session)


def _render_tasks(items: list[PlanItem]) -> PanelView:
    count = sum(item.status == "completed" for item in items)
    total = sum(item.status != "cancelled" for item in items)
    detail = render_plan(items) if items else "No active plan items."
    if count == total:
        return PanelView(notice=detail)
    active = [item for item in items if item.status not in {"completed", "cancelled"}]
    active.sort(key=lambda item: item.status != "in_progress")
    rows = [f"To do   {count}/{total}"]
    for item in active[:MAX_VISIBLE_TASKS]:
        label = item.active_form if item.status == "in_progress" else ""
        text = " ".join((label or item.content).split())
        rows.append(f"  {_MARKS[item.status]} {text}")
    if len(active) > MAX_VISIBLE_TASKS:
        rows.append(f"  … {len(active) - MAX_VISIBLE_TASKS} more · /plan")
    return PanelView(text="\n".join(rows), badge=f"plan:{count}/{total}", notice=detail)


class PlanPlugin(PyPlugin):
    name = "plan"
    description = "Conversation-scoped Harness Planning with a live to-do list."
    panel = PanelSpec(
        command="plan", description="Show the active plan or /plan clear.", events="planning."
    )

    def agent_capability(self, ctx: PluginContext) -> CoreCapability:
        db_path = ctx.settings.resolved_plan_db

        def _resolve_store(run_ctx: RunContext[None]) -> SqlitePlanStore:
            return _open_plan_store(db_path, run_ctx.conversation_id or "default")

        return Planning(store_resolver=_resolve_store)

    async def session_panel(self, ctx: PluginContext, thread_id: str, argument: str) -> PanelView:
        path = ctx.settings.resolved_plan_db
        if argument and argument.lower() != "clear":
            msg = "Usage: /plan [clear]"
            raise ValueError(msg)
        if not path.is_file():
            return _render_tasks([])
        store = _open_plan_store(path, thread_id)
        if argument:
            await store.set_items([])
            return PanelView(notice="Cleared current plan.")
        return _render_tasks(await store.get_items())
