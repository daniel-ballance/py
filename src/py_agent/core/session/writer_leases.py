"""Session writer ownership dataclasses, protocols, lease handles, and commit-gate shielding."""

import asyncio
from collections.abc import Awaitable, Callable, Coroutine, Generator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol
from uuid import uuid4

_IN_COMMIT_GATE: ContextVar[bool] = ContextVar("py_writer_in_commit_gate", default=False)


class ClaimHandle:
    """Strong reference token kept alive while a same-PID writer lease is active."""

    __slots__ = ("__weakref__", "_release_fn", "key")

    def __init__(self, key: tuple[str, str], release_fn: Callable[[str, str], None]) -> None:
        self.key = key
        self._release_fn = release_fn

    def release(self) -> None:
        """Unregister this handle from its owning live registry."""
        self._release_fn(self.key[0], self.key[1])


def check_not_nested_gate() -> None:
    """Reject nested coordinator commit-gate acquisition to preserve strict lock ordering."""
    if _IN_COMMIT_GATE.get():
        msg = "Nested session writer commit gate is forbidden."
        raise RuntimeError(msg)


@contextmanager
def commit_gate_scope() -> Generator[None]:
    """Mark the current async context as holding a coordinator commit gate."""
    check_not_nested_gate()
    token = _IN_COMMIT_GATE.set(True)
    try:
        yield
    finally:
        _IN_COMMIT_GATE.reset(token)


async def _drain_uninterruptible[T](task: asyncio.Task[T]) -> None:
    while not task.done():
        with suppress(asyncio.CancelledError):
            await asyncio.wait({task})
    if not task.cancelled():
        task.exception()


async def drain_shielded[T](coro: Coroutine[object, object, T]) -> T:
    """Run an operation in a shielded task that always drains before propagating cancellation."""
    task: asyncio.Task[T] = asyncio.create_task(coro)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await _drain_uninterruptible(task)
        raise


async def _finalize_claim(
    coordinator: WriterCoordinator,
    outcome: ClaimOutcome,
    on_claim: Callable[[ClaimOutcome], None] | None,
    *,
    release: bool,
) -> ClaimOutcome:
    try:
        if on_claim is not None:
            on_claim(outcome)
    except BaseException:
        await coordinator.release(outcome.permit, clear_pending=False)
        raise
    if release:
        await coordinator.release(outcome.permit, clear_pending=False)
    return outcome


async def claim_shielded(
    coordinator: WriterCoordinator,
    coro: Coroutine[object, object, ClaimOutcome],
    *,
    on_claim: Callable[[ClaimOutcome], None] | None = None,
) -> ClaimOutcome:
    """Run a claim in a shielded task, notifying `on_claim` even if cancelled as it commits."""
    check_not_nested_gate()
    task: asyncio.Task[ClaimOutcome] = asyncio.create_task(coro)
    try:
        outcome = await asyncio.shield(task)
    except asyncio.CancelledError:
        await _drain_uninterruptible(task)
        if not task.cancelled() and task.exception() is None:
            await _finalize_claim(coordinator, task.result(), on_claim, release=True)
        raise
    return await _finalize_claim(coordinator, outcome, on_claim, release=False)


@dataclass(frozen=True, slots=True)
class WriterOwner:
    """Durable or in-memory ownership row for one conversation thread."""

    thread_id: str
    generation: int
    instance_id: str | None = None
    claim_id: str | None = None
    pid: int | None = None
    run_id: str | None = None
    client_run_id: str | None = None
    kind: str | None = None
    claimed_at: datetime | None = None

    @property
    def is_active(self) -> bool:
        """Return True when all required active-owner identity fields are populated."""
        return (
            self.instance_id is not None
            and self.claim_id is not None
            and self.pid is not None
            and self.run_id is not None
        )


@dataclass(frozen=True, slots=True)
class PendingRecovery:
    """Unfinished write operation marker requiring crash reconciliation before next read/write."""

    thread_id: str
    generation: int
    run_id: str
    kind: str


@dataclass(frozen=True, slots=True)
class AbandonedOwner:
    """Identity of a previous dead or orphaned owner superseded by a fresh claim."""

    run_id: str
    kind: str | None
    claimed_at: datetime | None


def new_operation_ids() -> tuple[str, str, datetime]:
    """Allocate a fresh claim ID, operation run ID, and aware UTC timestamp."""
    return uuid4().hex, f"op-{uuid4().hex[:12]}", datetime.now(UTC)


class WriterCoordinator(Protocol):
    """Per-store writer coordination backend enforcing single-writer ownership and fencing."""

    async def inspect_owner(self, thread_id: str) -> WriterOwner | None: ...

    async def has_pending_recovery(self, thread_id: str) -> bool: ...

    async def claim(
        self,
        thread_id: str,
        *,
        instance_id: str,
        kind: str,
        client_run_id: str | None = None,
        on_claim: Callable[[ClaimOutcome], None] | None = None,
    ) -> ClaimOutcome: ...

    async def mark_pending_recovery(self, permit: WriterLease, *, kind: str) -> None: ...

    async def clear_pending_recovery(self, permit: WriterLease) -> None: ...

    async def commit[T](
        self,
        permit: WriterLease,
        operation: Callable[[], Awaitable[T]],
    ) -> T: ...

    async def release(self, permit: WriterLease, *, clear_pending: bool = True) -> bool: ...


@dataclass(slots=True)
class WriterLease:
    """Concrete WritePermit backed by a WriterCoordinator and same-PID liveness handle."""

    thread_id: str
    generation: int
    instance_id: str
    claim_id: str
    pid: int
    run_id: str
    client_run_id: str | None
    kind: str
    claimed_at: datetime
    _coordinator: WriterCoordinator
    _handle: ClaimHandle | None
    recorded_run_ids: list[str] = field(default_factory=list)

    async def commit[T](self, operation: Callable[[], Awaitable[T]]) -> T:
        """Execute one short storage mutation inside the coordinator's fenced commit gate."""
        return await self._coordinator.commit(self, operation)

    def record_run(self, run_id: str) -> None:
        """Track a persisted StepStore run ID registered under this lease."""
        self.recorded_run_ids.append(run_id)

    @property
    def last_recorded_run_id(self) -> str | None:
        """Return the most recent content run ID registered under this lease, if any."""
        return self.recorded_run_ids[-1] if self.recorded_run_ids else None

    def drop_handle(self) -> None:
        """Release this lease's same-PID liveness registration."""
        handle = self._handle
        self._handle = None
        if handle is not None:
            handle.release()


def build_lease(
    coordinator: WriterCoordinator,
    owner: WriterOwner,
    handle: ClaimHandle,
) -> WriterLease:
    """Construct an active WriterLease from a committed WriterOwner row."""
    if (
        owner.instance_id is None
        or owner.claim_id is None
        or owner.pid is None
        or owner.run_id is None
        or owner.kind is None
        or owner.claimed_at is None
    ):
        msg = "Active writer owner is missing identity fields."
        raise RuntimeError(msg)
    return WriterLease(
        thread_id=owner.thread_id,
        generation=owner.generation,
        instance_id=owner.instance_id,
        claim_id=owner.claim_id,
        pid=owner.pid,
        run_id=owner.run_id,
        client_run_id=owner.client_run_id,
        kind=owner.kind,
        claimed_at=owner.claimed_at,
        _coordinator=coordinator,
        _handle=handle,
    )


@dataclass(frozen=True, slots=True)
class ClaimOutcome:
    """Result of acquiring a writer lease, including any recovery work inherited."""

    permit: WriterLease
    abandoned: AbandonedOwner | None = None
    pending_recovery: PendingRecovery | None = None

    @property
    def needs_recovery(self) -> bool:
        """Return True when interrupted work from a previous writer must be reconciled."""
        return self.abandoned is not None or self.pending_recovery is not None
