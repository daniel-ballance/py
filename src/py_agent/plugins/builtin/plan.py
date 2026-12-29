"""Display Harness Planning's authoritative conversation-scoped task list."""

from typing import TYPE_CHECKING

lazy from pydantic_ai_harness import Planning
lazy from pydantic_ai_harness.planning import PlanStore

from py_agent.config.state import plan_database
from py_agent.plugins.builtin.plan_view import render_tasks
from py_agent.plugins.contracts import CoreCapability, PluginContext, PyPlugin
from py_agent.protocol import PanelSpec, PanelView
lazy from py_agent._shims.pydantic_ai_harness.code_mode_typed_dict_lists import (
    AcceptDictLists,
)
lazy from py_agent.plugins.builtin.plan_session import PlanSession, open_plan_store

if TYPE_CHECKING:
    from pydantic_ai import RunContext


class PlanPlugin(PyPlugin):
    name = "plan"
    turn_only_hooks = True
    description = "Conversation-scoped Harness Planning with a live to-do list."
    panel = PanelSpec(
        command="plan", description="Show the active plan or /plan clear.", events="planning."
    )

    def agent_capability(self, ctx: PluginContext) -> CoreCapability:
        db_path = plan_database(ctx.settings)

        def _resolve_store(run_ctx: RunContext[None]) -> PlanStore:
            return open_plan_store(db_path, run_ctx.conversation_id or "default")

        return AcceptDictLists(Planning(store_resolver=_resolve_store))

    def session_extension(self, ctx: PluginContext) -> PlanSession:
        return PlanSession(database=plan_database(ctx.settings))

    async def session_panel(self, ctx: PluginContext, thread_id: str, argument: str) -> PanelView:
        path = plan_database(ctx.settings)
        if argument and argument.lower() != "clear":
            msg = "Usage: /plan [clear]"
            raise ValueError(msg)
        if not path.is_file():
            return render_tasks([])
        store = open_plan_store(path, thread_id)
        if argument:
            await store.set_items([])
            return PanelView(notice="Cleared current plan.")
        return render_tasks(await store.get_items())
