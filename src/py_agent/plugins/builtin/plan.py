"""Built-in Plan Mode PyPlugin pairing session-scoped Harness Planning with /plan + status."""

import asyncio
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

lazy from pydantic_ai_harness import Planning
lazy from pydantic_ai_harness.planning import SqlitePlanStore, render_plan

from py_agent.plugins.contracts import CoreCapability, PluginContext, SlashCommand, TuiContribution

if TYPE_CHECKING:
    from pydantic_ai import RunContext

PY_GITIGNORE_CONTENT = "sessions.db*\nplans.db*\n*.db-wal\n*.db-shm\n"


def _ensure_py_dir(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    gitignore = db_path.parent / ".gitignore"
    if db_path.parent.name == ".py" and not gitignore.exists():
        gitignore.write_text(PY_GITIGNORE_CONTENT, encoding="utf-8")


def _open_plan_store(db_path: Path, *, session: str = "default") -> SqlitePlanStore:
    _ensure_py_dir(db_path)
    return SqlitePlanStore(str(db_path), session=session)


def _latest_plan_session(db_path: Path) -> str | None:
    if not db_path.is_file():
        return None
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            row = conn.execute(
                "SELECT session FROM plan_items ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
    except sqlite3.Error:
        return "default"
    return str(row[0]) if row is not None else "default"


def _plan_status_badge(db_path: Path) -> str:
    session = _latest_plan_session(db_path)
    if session is None:
        return ""
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) FROM plan_items WHERE session = ? GROUP BY status",
                (session,),
            ).fetchall()
    except sqlite3.Error:
        return ""
    total = sum(int(count) for _, count in rows)
    if total == 0:
        return ""
    done = sum(int(count) for status, count in rows if status == "completed")
    return f"plan:{done}/{total}"


async def _handle_plan_command(db_path: Path, arg: str) -> str:
    session = await asyncio.to_thread(_latest_plan_session, db_path)
    if session is None:
        return "No active plan items."
    store = _open_plan_store(db_path, session=session)
    if arg.strip().lower() == "clear":
        await store.set_items([])
        return "Cleared current plan."
    items = await store.get_items()
    if len(items) == 0:
        return "No active plan items."
    return render_plan(items)


class PlanPlugin:
    """Built-in plugin contributing session-scoped Harness Planning and /plan + badge to TUI."""

    @property
    def name(self) -> str:
        """Return unique plugin identifier."""
        return "plan"

    def core_capabilities(self, ctx: PluginContext, /) -> Sequence[CoreCapability]:
        """Attach session-scoped Harness Planning without eagerly touching disk on startup."""
        db_path = ctx.settings.resolved_plan_db

        def _resolve_store(run_ctx: RunContext[None]) -> SqlitePlanStore:
            session = run_ctx.conversation_id if run_ctx.conversation_id is not None else "default"
            return _open_plan_store(db_path, session=session)

        return (Planning(store_resolver=_resolve_store),)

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
