"""Fenced PlanStore wrapper routing writes through the active session WritePermit."""

import asyncio
from pathlib import Path
from typing import TypedDict, Unpack

from pydantic_ai_harness.planning import PlanItem, PlanStore, SqlitePlanStore, TaskStatus

from py_agent.config.paths import ensure_database_directory
from py_agent.plugins.session_write import commit_if_permitted


class PlanUpdate(TypedDict, total=False):
    """Keyword arguments accepted by PlanStore.update_item."""

    content: str | None
    status: TaskStatus | None
    active_form: str | None
    parent_id: str | None
    depends_on: list[str] | None


class FencedPlanStore:
    """Delegate PlanStore reads directly and fence mutations when a WritePermit is bound."""

    def __init__(self, inner: PlanStore, thread_id: str) -> None:
        self._inner = inner
        self._thread_id = thread_id

    async def get_items(self) -> list[PlanItem]:
        """Return all plan items for this conversation."""
        return await self._inner.get_items()

    async def set_items(self, items: list[PlanItem]) -> None:
        """Replace all plan items under the active write permit when bound."""
        await commit_if_permitted(self._thread_id, lambda: self._inner.set_items(items))

    async def get_item(self, item_id: str) -> PlanItem | None:
        """Return one plan item by identifier."""
        return await self._inner.get_item(item_id)

    async def add_item(self, item: PlanItem) -> PlanItem:
        """Append one plan item under the active write permit when bound."""
        return await commit_if_permitted(self._thread_id, lambda: self._inner.add_item(item))

    async def update_item(
        self,
        item_id: str,
        **updates: Unpack[PlanUpdate],
    ) -> PlanItem | None:
        """Update one plan item under the active write permit when bound."""
        return await commit_if_permitted(
            self._thread_id,
            lambda: self._inner.update_item(item_id, **updates),
        )

    async def remove_item(self, item_id: str) -> bool:
        """Delete one plan item under the active write permit when bound."""
        return await commit_if_permitted(
            self._thread_id,
            lambda: self._inner.remove_item(item_id),
        )


def open_plan_store(db_path: Path, session: str) -> PlanStore:
    """Open a conversation-scoped SQLite PlanStore wrapped with write-permit fencing."""
    ensure_database_directory(db_path)
    return FencedPlanStore(SqlitePlanStore(str(db_path), session=session), session)


async def read_plan_items_if_exists(db_path: Path, session: str) -> list[PlanItem]:
    """Read persisted plan items without creating plans.db when it does not yet exist."""
    if not await asyncio.to_thread(db_path.is_file):
        return []
    return await SqlitePlanStore(str(db_path), session=session).get_items()
