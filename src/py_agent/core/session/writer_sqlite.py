"""Cross-process session writer coordinator backed by sibling rollback-journal SQLite."""

import asyncio
import os
import sqlite3
import time
import weakref
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path

from py_agent.config.paths import ensure_database_directory
from py_agent.core.session.writer_sqlite_ops import (
    ClaimArgs,
    begin_verified_tx,
    claim_body,
    finish_tx,
    has_pending_sync,
    read_owner_sync,
    release_body,
    require_owner,
    run_immediate,
)
from py_agent.core.session.writers import (
    AbandonedOwner,
    ClaimHandle,
    ClaimOutcome,
    PendingRecovery,
    WriterLease,
    WriterOwner,
    build_lease,
    check_not_nested_gate,
    claim_shielded,
    commit_gate_scope,
    drain_shielded,
    is_owner_live,
    new_operation_ids,
    register_live_claim,
    unregister_live_claim,
)
from py_agent.protocol import ConcurrentRunError

_BUSY_RETRY_BUDGET_SECONDS = 35.0
_PATH_LOCKS: weakref.WeakValueDictionary[tuple[int, Path], asyncio.Lock] = (
    weakref.WeakValueDictionary()
)


def _path_lock(path: Path) -> asyncio.Lock:
    key = (id(asyncio.get_running_loop()), path)
    if (lock := _PATH_LOCKS.get(key)) is None:
        lock = asyncio.Lock()
        _PATH_LOCKS[key] = lock
    return lock


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    text = str(exc).lower()
    return "locked" in text or "busy" in text


async def _retry_busy[T](fn: Callable[[], T], *, budget: float = _BUSY_RETRY_BUDGET_SECONDS) -> T:
    deadline = time.monotonic() + budget
    delay = 0.01
    while True:
        try:
            return await asyncio.to_thread(fn)
        except sqlite3.OperationalError as exc:
            if not _is_busy_error(exc) or time.monotonic() >= deadline:
                raise
            await asyncio.sleep(min(delay, max(0.0, deadline - time.monotonic())))
            delay = min(delay * 1.5, 0.05)


class SqliteWriterCoordinator:
    """Durable sibling rollback-journal SQLite coordinator for default session stores."""

    def __init__(self, session_db: Path) -> None:
        self._path = Path(f"{session_db.resolve()}.writers")

    @property
    def path(self) -> Path:
        """Return the resolved sibling `.writers` coordinator database path."""
        return self._path

    async def inspect_owner(self, thread_id: str) -> WriterOwner | None:
        """Read current ownership state without creating `.writers` on missing files."""
        return await _retry_busy(lambda: read_owner_sync(self._path, thread_id))

    async def has_pending_recovery(self, thread_id: str) -> bool:
        """Return True when a pending recovery marker exists without creating `.writers`."""
        return await _retry_busy(lambda: has_pending_sync(self._path, thread_id))

    async def claim(
        self,
        thread_id: str,
        *,
        instance_id: str,
        kind: str,
        client_run_id: str | None = None,
        on_claim: Callable[[ClaimOutcome], None] | None = None,
    ) -> ClaimOutcome:
        """Acquire exclusive durable ownership, superseding only confirmed dead/abandoned owners."""
        return await claim_shielded(
            self,
            self._claim_inner(thread_id, instance_id, kind, client_run_id),
            on_claim=on_claim,
        )

    async def _claim_inner(
        self, thread_id: str, instance_id: str, kind: str, client_run_id: str | None
    ) -> ClaimOutcome:
        claim_id, run_id, claimed_at = new_operation_ids()
        pid = os.getpid()
        handle: ClaimHandle | None = register_live_claim(instance_id, claim_id)
        try:
            while True:
                existing = await self.inspect_owner(thread_id)
                if existing is not None and existing.is_active and await is_owner_live(existing):
                    msg = (
                        f"Thread '{thread_id}' is busy (already has an active run)."
                        if kind == "turn"
                        else f"Thread '{thread_id}' is busy in another client."
                    )
                    raise ConcurrentRunError(msg)
                args = ClaimArgs(
                    thread_id,
                    existing,
                    instance_id,
                    claim_id,
                    pid,
                    run_id,
                    client_run_id,
                    kind,
                    claimed_at,
                )
                async with _path_lock(self._path):
                    claimed = await _retry_busy(partial(self._try_claim, args))
                if claimed is None:
                    continue
                gen, abandoned, pending = claimed
                committed = WriterOwner(
                    thread_id,
                    gen,
                    instance_id,
                    claim_id,
                    pid,
                    run_id,
                    client_run_id,
                    kind,
                    claimed_at,
                )
                permit = build_lease(self, committed, handle)
                handle = None
                return ClaimOutcome(permit=permit, abandoned=abandoned, pending_recovery=pending)
        finally:
            if handle is not None:
                unregister_live_claim(instance_id, claim_id)

    def _try_claim(
        self, args: ClaimArgs
    ) -> tuple[int, AbandonedOwner | None, PendingRecovery | None] | None:
        ensure_database_directory(self._path)
        return run_immediate(self._path, lambda conn: claim_body(conn, args))

    async def mark_pending_recovery(self, permit: WriterLease, *, kind: str) -> None:
        """Record an active operation in `pending_recovery` under owner-qualified fencing."""
        check_not_nested_gate()
        await drain_shielded(self._update_pending(permit, kind))

    async def clear_pending_recovery(self, permit: WriterLease) -> None:
        """Clear `pending_recovery` once crash reconciliation writes have committed."""
        check_not_nested_gate()
        await drain_shielded(self._update_pending(permit, None))

    async def _update_pending(self, permit: WriterLease, kind: str | None) -> None:
        def _body(conn: sqlite3.Connection) -> None:
            require_owner(conn, permit)
            if kind is None:
                conn.execute(
                    "DELETE FROM pending_recovery WHERE thread_id = ?", (permit.thread_id,)
                )
            else:
                conn.execute(
                    "INSERT INTO pending_recovery VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(thread_id) DO UPDATE SET "
                    "generation=excluded.generation, run_id=excluded.run_id, kind=excluded.kind",
                    (permit.thread_id, permit.generation, permit.run_id, kind),
                )

        async with _path_lock(self._path):
            await _retry_busy(lambda: run_immediate(self._path, _body))

    async def commit[T](self, permit: WriterLease, operation: Callable[[], Awaitable[T]]) -> T:
        """Verify ownership in a short BEGIN IMMEDIATE gate, run operation, then commit."""
        check_not_nested_gate()
        return await drain_shielded(self._commit_inner(permit, operation))

    async def _commit_inner[T](
        self, permit: WriterLease, operation: Callable[[], Awaitable[T]]
    ) -> T:
        async with _path_lock(self._path):
            with commit_gate_scope():
                conn = await _retry_busy(lambda: begin_verified_tx(self._path, permit))
                try:
                    result = await operation()
                except BaseException:
                    await asyncio.to_thread(finish_tx, conn, commit=False)
                    raise
                await asyncio.to_thread(finish_tx, conn, commit=True)
                return result

    async def release(self, permit: WriterLease, *, clear_pending: bool = True) -> bool:
        """Release ownership with an owner-qualified CAS and unregister the local handle."""
        check_not_nested_gate()
        try:
            return await drain_shielded(self._release_inner(permit, clear_pending=clear_pending))
        finally:
            permit.drop_handle()

    async def _release_inner(self, permit: WriterLease, *, clear_pending: bool) -> bool:
        if not self._path.is_file():
            return False
        async with _path_lock(self._path):
            return await _retry_busy(
                lambda: run_immediate(
                    self._path,
                    lambda conn: release_body(conn, permit, clear_pending=clear_pending),
                )
            )
