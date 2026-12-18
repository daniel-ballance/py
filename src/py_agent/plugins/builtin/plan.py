"""Built-in Plan Mode PyPlugin pairing Harness Planning in core with /plan + status in TUI."""

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from pydantic_ai_harness import Planning
from pydantic_ai_harness.planning import SqlitePlanStore, render_plan

from py_agent.plugins.contracts import CoreCapability, PluginContext, SlashCommand, TuiContribution


def _plan_status_badge(db_path: Path) -> str:
    if not db_path.is_file():
        return ""
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) FROM plan_items WHERE session = 'default' GROUP BY status"
            ).fetchall()
    except sqlite3.Error:
        return ""
    total = sum(int(count) for _, count in rows)
    if total == 0:
        return ""
    done = sum(int(count) for status, count in rows if status == "completed")
    return f"plan:{done}/{total}"


def _open_plan_store(db_path: Path) -> SqlitePlanStore:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return SqlitePlanStore(str(db_path))


async def _handle_plan_command(db_path: Path, arg: str) -> str:
    store = _open_plan_store(db_path)
    if arg.strip().lower() == "clear":
        await store.set_items([])
        return "Cleared current plan."
    items = await store.get_items()
    if len(items) == 0:
        return "No active plan items."
    return render_plan(items)


class PlanPlugin:
    """Built-in plugin contributing Harness Planning to core and /plan + progress badge to TUI."""

    @property
    def name(self) -> str:
        """Return unique plugin identifier."""
        return "plan"

    def core_capabilities(self, ctx: PluginContext, /) -> Sequence[CoreCapability]:
        """Attach Harness Planning backed by the workspace SQLite plan store."""
        store = _open_plan_store(ctx.settings.resolved_plan_db)
        return (Planning(store=store),)

    def interface_contribution(self, interface: str, ctx: PluginContext, /) -> object | None:
        """Provide /plan slash command and plan:done/total status badge for the TUI."""
        if interface != "tui":
            return None
        db_path = ctx.settings.resolved_plan_db
        return TuiContribution(
            commands=(
                SlashCommand(
                    name="plan",
                    description="Show the active task plan (or `/plan clear`).",
                    handler=lambda arg: _handle_plan_command(db_path, arg),
                ),
            ),
            status_items=(lambda: _plan_status_badge(db_path),),
        )
