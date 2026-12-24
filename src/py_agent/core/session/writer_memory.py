"""Process-local writer coordinator keyed by supplied StepStore object identity."""

import asyncio
import os
import threading
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from py_agent.core.session import writers
from py_agent.protocol import ConcurrentRunError


@dataclass
class _StoreState:
    owners: dict[str, writers.WriterOwner] = field(default_factory=dict)
    pending: dict[str, writers.PendingRecovery] = field(default_factory=dict)
    gate_locks: weakref.WeakValueDictionary[tuple[int, str], asyncio.Lock] = field(
        default_factory=weakref.WeakValueDictionary
    )
    state_lock: threading.Lock = field(default_factory=threading.Lock)

    def lock_for(self, thread_id: str) -> asyncio.Lock:
        key = (id(asyncio.get_running_loop()), thread_id)
        with self.state_lock:
            lock = self.gate_locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self.gate_locks[key] = lock
            return lock

    def commit_claim(
        self, owner: writers.WriterOwner
    ) -> tuple[writers.WriterOwner, writers.AbandonedOwner | None, writers.PendingRecovery | None]:
        with self.state_lock:
            current = self.owners.get(owner.thread_id)
            new_gen = (current.generation + 1) if current is not None else 1
            pending = self.pending.get(owner.thread_id)
            abandoned: writers.AbandonedOwner | None = None
            if current is not None and current.is_active and current.run_id is not None:
                abandoned = writers.AbandonedOwner(current.run_id, current.kind, current.claimed_at)
                if pending is None:
                    self.pending[owner.thread_id] = writers.PendingRecovery(
                        owner.thread_id, current.generation, current.run_id, current.kind or "turn"
                    )
            committed = writers.WriterOwner(
                thread_id=owner.thread_id,
                generation=new_gen,
                instance_id=owner.instance_id,
                claim_id=owner.claim_id,
                pid=owner.pid,
                run_id=owner.run_id,
                client_run_id=owner.client_run_id,
                kind=owner.kind,
                claimed_at=owner.claimed_at,
            )
            self.owners[owner.thread_id] = committed
            return committed, abandoned, pending


_REGISTRY_LOCK = threading.Lock()
_STORE_STATES: dict[int, tuple[weakref.ref[object], _StoreState]] = {}


def _evict(store_id: int, ref: weakref.ref[object]) -> None:
    with _REGISTRY_LOCK:
        entry = _STORE_STATES.get(store_id)
        if entry is not None and entry[0] is ref:
            del _STORE_STATES[store_id]


def _state_for_store(store: object) -> _StoreState:
    store_id = id(store)
    with _REGISTRY_LOCK:
        entry = _STORE_STATES.get(store_id)
        if entry is not None and entry[0]() is store:
            return entry[1]
        state = _StoreState()
        try:
            ref = weakref.ref(store)
        except TypeError:
            return state
        _STORE_STATES[store_id] = (ref, state)
        weakref.finalize(store, _evict, store_id, ref)
        return state


def _matches(owner: writers.WriterOwner | None, permit: writers.WriterLease) -> bool:
    return (
        owner is not None
        and owner.generation == permit.generation
        and owner.instance_id == permit.instance_id
        and owner.claim_id == permit.claim_id
        and owner.run_id == permit.run_id
    )


class MemoryWriterCoordinator:
    """In-memory single-writer coordinator for caller-supplied StepStore instances."""

    def __init__(self, state: _StoreState) -> None:
        self._state = state

    @classmethod
    def for_store(cls, store: object) -> MemoryWriterCoordinator:
        """Return a coordinator sharing ownership state across all runtimes on `store`."""
        return cls(_state_for_store(store))

    async def inspect_owner(self, thread_id: str) -> writers.WriterOwner | None:
        """Return the current ownership row for `thread_id`, if any."""
        with self._state.state_lock:
            return self._state.owners.get(thread_id)

    async def has_pending_recovery(self, thread_id: str) -> bool:
        """Return True when `thread_id` has an unrecovered write marker."""
        with self._state.state_lock:
            return thread_id in self._state.pending

    async def claim(
        self,
        thread_id: str,
        *,
        instance_id: str,
        kind: str,
        client_run_id: str | None = None,
        on_claim: Callable[[writers.ClaimOutcome], None] | None = None,
    ) -> writers.ClaimOutcome:
        """Claim exclusive ownership on `thread_id` within this process."""
        return await writers.claim_shielded(
            self,
            self._claim_inner(thread_id, instance_id, kind, client_run_id),
            on_claim=on_claim,
        )

    async def _claim_inner(
        self, thread_id: str, instance_id: str, kind: str, client_run_id: str | None
    ) -> writers.ClaimOutcome:
        claim_id, run_id, claimed_at = writers.new_operation_ids()
        pid = os.getpid()
        handle: writers.ClaimHandle | None = writers.register_live_claim(instance_id, claim_id)
        try:
            async with self._state.lock_for(thread_id):
                existing = await self.inspect_owner(thread_id)
                if (
                    existing is not None
                    and existing.is_active
                    and await writers.is_owner_live(existing)
                ):
                    msg = (
                        f"Thread '{thread_id}' is busy (already has an active run)."
                        if kind == "turn"
                        else f"Thread '{thread_id}' is busy in another client."
                    )
                    raise ConcurrentRunError(msg)
                proposed = writers.WriterOwner(
                    thread_id,
                    0,
                    instance_id,
                    claim_id,
                    pid,
                    run_id,
                    client_run_id,
                    kind,
                    claimed_at,
                )
                committed, abandoned, pending = self._state.commit_claim(proposed)
                permit = writers.build_lease(self, committed, handle)
                handle = None
                return writers.ClaimOutcome(
                    permit=permit, abandoned=abandoned, pending_recovery=pending
                )
        finally:
            if handle is not None:
                writers.unregister_live_claim(instance_id, claim_id)

    async def mark_pending_recovery(self, permit: writers.WriterLease, *, kind: str) -> None:
        """Record an active write operation in `pending` under ownership verification."""
        writers.check_not_nested_gate()
        async with self._state.lock_for(permit.thread_id):
            with self._state.state_lock:
                if not _matches(self._state.owners.get(permit.thread_id), permit):
                    msg = "Session ownership was lost to another writer."
                    raise ConcurrentRunError(msg)
                self._state.pending[permit.thread_id] = writers.PendingRecovery(
                    permit.thread_id, permit.generation, permit.run_id, kind
                )

    async def clear_pending_recovery(self, permit: writers.WriterLease) -> None:
        """Clear `pending` once crash reconciliation commits."""
        writers.check_not_nested_gate()
        async with self._state.lock_for(permit.thread_id):
            with self._state.state_lock:
                if not _matches(self._state.owners.get(permit.thread_id), permit):
                    msg = "Session ownership was lost to another writer."
                    raise ConcurrentRunError(msg)
                self._state.pending.pop(permit.thread_id, None)

    async def commit[T](
        self, permit: writers.WriterLease, operation: Callable[[], Awaitable[T]]
    ) -> T:
        """Serialize and fence one storage mutation against `permit`."""
        writers.check_not_nested_gate()
        return await writers.drain_shielded(self._commit_inner(permit, operation))

    async def _commit_inner[T](
        self, permit: writers.WriterLease, operation: Callable[[], Awaitable[T]]
    ) -> T:
        async with self._state.lock_for(permit.thread_id):
            with writers.commit_gate_scope():
                with self._state.state_lock:
                    if not _matches(self._state.owners.get(permit.thread_id), permit):
                        msg = "Session ownership was lost to another writer."
                        raise ConcurrentRunError(msg)
                return await operation()

    async def release(self, permit: writers.WriterLease, *, clear_pending: bool = True) -> bool:
        """Release ownership with an owner-qualified CAS and drop the local handle."""
        writers.check_not_nested_gate()
        try:
            return await writers.drain_shielded(
                self._release_inner(permit, clear_pending=clear_pending)
            )
        finally:
            permit.drop_handle()

    async def _release_inner(self, permit: writers.WriterLease, *, clear_pending: bool) -> bool:
        async with self._state.lock_for(permit.thread_id):
            with self._state.state_lock:
                if not _matches(self._state.owners.get(permit.thread_id), permit):
                    return False
                self._state.owners[permit.thread_id] = writers.WriterOwner(
                    thread_id=permit.thread_id, generation=permit.generation
                )
                if clear_pending:
                    pending = self._state.pending.get(permit.thread_id)
                    if (
                        pending is not None
                        and pending.generation == permit.generation
                        and pending.run_id == permit.run_id
                    ):
                        del self._state.pending[permit.thread_id]
                return True
