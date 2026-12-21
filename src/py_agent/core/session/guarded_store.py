"""Fail-closed StepStore fencing preserving Harness SQLite incremental saves."""

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    RunRecord,
    SqliteStepStore,
    StepEvent,
    StepStore,
    ToolEffectRecord,
)

from py_agent.config import PySettings
from py_agent.config.state import session_database
from py_agent.core.session.writer_memory import MemoryWriterCoordinator
from py_agent.core.session.writer_sqlite import SqliteWriterCoordinator
from py_agent.core.session.writers import WriterCoordinator, WriterLease
from py_agent.plugins.session_write import active_write_permit
from py_agent.protocol import ConcurrentRunError

_NON_TURN_KINDS: frozenset[str] = frozenset({"rename", "delete", "interrupted", "session_titles"})


def _is_unfenced_titles_record(record: RunRecord) -> bool:
    return record.conversation_id is None and record.metadata.get("kind") == "session_titles"


async def _fence_mutation(
    thread_id: str | None,
    operation: Callable[[], Awaitable[None]],
    *,
    allow_unfenced: bool = False,
    registered_run: tuple[str, str | None] | None = None,
) -> None:
    permit = active_write_permit()
    if permit is None:
        if allow_unfenced:
            await operation()
            return
        msg = "Session store mutation requires an active write permit."
        raise ConcurrentRunError(msg)
    if thread_id is not None and permit.thread_id != thread_id:
        msg = f"Write permit for '{permit.thread_id}' cannot write '{thread_id}'."
        raise ConcurrentRunError(msg)
    await permit.commit(operation)
    if registered_run is not None and isinstance(permit, WriterLease):
        run_id, kind = registered_run
        if thread_id == permit.thread_id and kind not in _NON_TURN_KINDS:
            permit.record_run(run_id)


class FencedSqliteStepStore(SqliteStepStore):
    """SqliteStepStore subclass fencing all four write operations through the active permit."""

    async def register_run(self, record: RunRecord) -> None:
        """Register a run record under the active write permit, except unfenced title rows."""
        raw_kind = record.metadata.get("kind")
        kind = raw_kind if isinstance(raw_kind, str) else None
        await _fence_mutation(
            record.conversation_id,
            lambda: super(FencedSqliteStepStore, self).register_run(record),
            allow_unfenced=_is_unfenced_titles_record(record),
            registered_run=(record.run_id, kind),
        )

    async def append_event(self, event: StepEvent) -> None:
        """Append a step event under the active write permit."""
        await _fence_mutation(
            event.conversation_id,
            lambda: super(FencedSqliteStepStore, self).append_event(event),
        )

    async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
        """Persist a snapshot under the active write permit, keeping Harness incremental hints."""
        await _fence_mutation(
            snapshot.conversation_id,
            lambda: super(FencedSqliteStepStore, self).save_snapshot(snapshot),
        )

    async def record_tool_effect(self, record: ToolEffectRecord) -> None:
        """Record a tool side-effect marker under the active write permit."""
        await _fence_mutation(
            None,
            lambda: super(FencedSqliteStepStore, self).record_tool_effect(record),
        )


class GuardedStepStore:
    """Proxy fencing mutations on a caller-supplied StepStore without changing its identity."""

    def __init__(self, inner: StepStore) -> None:
        self._inner = inner

    async def register_run(self, record: RunRecord) -> None:
        """Register a run record under the active write permit, except unfenced title rows."""
        raw_kind = record.metadata.get("kind")
        kind = raw_kind if isinstance(raw_kind, str) else None
        await _fence_mutation(
            record.conversation_id,
            lambda: self._inner.register_run(record),
            allow_unfenced=_is_unfenced_titles_record(record),
            registered_run=(record.run_id, kind),
        )

    async def get_run(self, *, run_id: str) -> RunRecord | None:
        """Fetch one persisted run record."""
        return await self._inner.get_run(run_id=run_id)

    async def list_runs(
        self, *, parent_run_id: str | None = None, conversation_id: str | None = None
    ) -> list[RunRecord]:
        """List persisted runs matching the optional parent or conversation filter."""
        return await self._inner.list_runs(
            parent_run_id=parent_run_id, conversation_id=conversation_id
        )

    async def append_event(self, event: StepEvent) -> None:
        """Append a step event under the active write permit."""
        await _fence_mutation(event.conversation_id, lambda: self._inner.append_event(event))

    async def list_events(self, *, run_id: str) -> list[StepEvent]:
        """Return step events recorded for `run_id`."""
        return await self._inner.list_events(run_id=run_id)

    async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
        """Persist a snapshot under the active write permit."""
        await _fence_mutation(
            snapshot.conversation_id,
            lambda: self._inner.save_snapshot(snapshot),
        )

    async def latest_snapshot(
        self, *, run_id: str, include_interrupted: bool = False
    ) -> ContinuableSnapshot | None:
        """Return the latest snapshot for `run_id`."""
        return await self._inner.latest_snapshot(
            run_id=run_id, include_interrupted=include_interrupted
        )

    async def list_snapshots(
        self, *, run_id: str, include_interrupted: bool = False
    ) -> list[ContinuableSnapshot]:
        """Forward retained snapshot listing when supported by the wrapped store."""
        list_fn = getattr(self._inner, "list_snapshots", None)
        if list_fn is None:
            msg = f"{type(self._inner).__name__} does not support list_snapshots."
            raise AttributeError(msg)
        return await list_fn(run_id=run_id, include_interrupted=include_interrupted)

    async def record_tool_effect(self, record: ToolEffectRecord) -> None:
        """Record a tool effect under the active write permit."""
        await _fence_mutation(None, lambda: self._inner.record_tool_effect(record))

    async def get_tool_effect(self, *, run_id: str, tool_call_id: str) -> ToolEffectRecord | None:
        """Return a recorded tool effect for `(run_id, tool_call_id)`."""
        return await self._inner.get_tool_effect(run_id=run_id, tool_call_id=tool_call_id)

    async def list_unresolved_tool_effects(self, *, run_id: str) -> list[ToolEffectRecord]:
        """List unresolved tool effects for `run_id`."""
        return await self._inner.list_unresolved_tool_effects(run_id=run_id)


async def has_session_db(session_db: str | None) -> bool:
    """Return True for supplied stores or when the default sessions.db file already exists."""
    if session_db is None:
        return True
    return await asyncio.to_thread(Path(session_db).is_file)


def create_runtime_stores(
    settings: PySettings, step_store: StepStore | None
) -> tuple[StepStore, StepStore, str | None, WriterCoordinator]:
    """Build fenced store, plain read/recall store, DB path, and writer coordinator."""
    if step_store is None:
        db_path = session_database(settings)
        resolved = str(settings.resolved_session_db)
        return (
            FencedSqliteStepStore(database=db_path),
            SqliteStepStore(database=db_path),
            resolved,
            SqliteWriterCoordinator(Path(resolved)),
        )
    return (
        GuardedStepStore(step_store),
        step_store,
        None,
        MemoryWriterCoordinator.for_store(step_store),
    )
