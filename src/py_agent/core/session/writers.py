"""Process-wide, fail-fast session writer registry for LocalRuntime instances.

Claims span an entire turn through interrupted-turn saving, turn teardown,
cost ledger settlement (`costs.refresh(..., turn_ended=True)`), and SQLite WAL
anchor teardown (`AsyncExitStack` LIFO order releases the writer claim last).
Abandoned turns are normally released by async generator finalization; weakref
ownership acts as a backstop if an owner is collected without running teardown.

Two separate caller-supplied `StepStore` instances targeting the same backing
file are outside this in-process runtime guard; cross-process and multi-store
coordination is tracked separately.
"""

import asyncio
import os
import subprocess
import threading
import weakref
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from pydantic_ai_harness.step_persistence.conversations import process_running

from py_agent.core.session.writer_leases import (
    AbandonedOwner,
    ClaimHandle,
    ClaimOutcome,
    PendingRecovery,
    WriterCoordinator,
    WriterLease,
    WriterOwner,
    build_lease,
    check_not_nested_gate,
    claim_shielded,
    commit_gate_scope,
    drain_shielded,
    new_operation_ids,
)
from py_agent.protocol import ConcurrentRunError


class _StoreRef:
    """Identity-keyed wrapper for caller-supplied stores, including unhashable ones."""

    __slots__ = ("store",)

    def __init__(self, store: object) -> None:
        self.store = store

    def __hash__(self) -> int:
        return id(self.store)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _StoreRef) and self.store is other.store


type StoreKey = tuple[str, Path] | _StoreRef


@dataclass(frozen=True, slots=True)
class _Claim:
    owner: weakref.ref[SessionWriters]


_LOCK = threading.RLock()
_ACTIVE: dict[tuple[StoreKey, str], _Claim] = {}


def _prune_dead_locked() -> None:
    dead = [key for key, entry in list(_ACTIVE.items()) if entry.owner() is None]
    for key in dead:
        del _ACTIVE[key]


class SessionWriters:
    """Serialize mutating session operations per backing store and thread ID."""

    def __init__(self, store: object, session_db: str | None) -> None:
        self._key: StoreKey = (
            ("sqlite", Path(session_db).resolve()) if session_db is not None else _StoreRef(store)
        )
        self._reloading = False

    def busy(self, thread_id: str) -> bool:
        """Return whether any live runtime currently holds a writer claim on thread_id."""
        key = (self._key, thread_id)
        with _LOCK:
            entry = _ACTIVE.get(key)
            if entry is None:
                return False
            if entry.owner() is None:
                del _ACTIVE[key]
                return False
            return True

    @contextmanager
    def claim(self, thread_id: str, *, run: bool = False) -> Generator[None]:
        """Claim exclusive writer access to thread_id for the duration of the block."""
        key = (self._key, thread_id)
        with _LOCK:
            _prune_dead_locked()
            if self._reloading:
                msg = "Runtime is reloading."
                raise ConcurrentRunError(msg)
            if key in _ACTIVE:
                msg = (
                    f"Thread '{thread_id}' already has an active run."
                    if run
                    else f"Thread '{thread_id}' is busy."
                )
                raise ConcurrentRunError(msg)
            entry = _Claim(weakref.ref(self))
            _ACTIVE[key] = entry
        try:
            yield
        finally:
            with _LOCK:
                if _ACTIVE.get(key) is entry:
                    del _ACTIVE[key]

    @contextmanager
    def reload(self) -> Generator[None]:
        """Mark this runtime as reloading while it owns no live writer claims."""
        with _LOCK:
            _prune_dead_locked()
            if self._reloading or any(entry.owner() is self for entry in list(_ACTIVE.values())):
                msg = "Cannot reload while an agent run is active."
                raise ConcurrentRunError(msg)
            self._reloading = True
        try:
            yield
        finally:
            with _LOCK:
                self._reloading = False


class _LiveRegistry:
    """Process-local, fork-safe registry tracking active same-PID writer claims."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._claims: weakref.WeakValueDictionary[tuple[str, str], ClaimHandle] = (
            weakref.WeakValueDictionary()
        )

    def _reset_if_forked(self) -> None:
        current_pid = os.getpid()
        if current_pid != self._pid:
            self._claims.clear()
            self._pid = current_pid

    def register(self, instance_id: str, claim_id: str) -> ClaimHandle:
        key = (instance_id, claim_id)
        handle = ClaimHandle(key, self.unregister)
        with self._lock:
            self._reset_if_forked()
            self._claims[key] = handle
        return handle

    def unregister(self, instance_id: str, claim_id: str) -> None:
        key = (instance_id, claim_id)
        with self._lock:
            self._reset_if_forked()
            self._claims.pop(key, None)

    def is_live(self, instance_id: str, claim_id: str) -> bool:
        key = (instance_id, claim_id)
        with self._lock:
            self._reset_if_forked()
            return key in self._claims


_REGISTRY = _LiveRegistry()


def register_live_claim(instance_id: str, claim_id: str) -> ClaimHandle:
    """Register an active same-PID writer claim and return its strong handle."""
    return _REGISTRY.register(instance_id, claim_id)


def unregister_live_claim(instance_id: str, claim_id: str) -> None:
    """Remove a same-PID writer claim from the live process registry."""
    _REGISTRY.unregister(instance_id, claim_id)


def is_local_claim_live(instance_id: str, claim_id: str) -> bool:
    """Return True when the given same-PID claim handle is still live."""
    return _REGISTRY.is_live(instance_id, claim_id)


async def is_owner_live(owner: WriterOwner) -> bool:
    """Determine whether an active owner is still live without any inactivity timeout."""
    if (
        owner.instance_id is None
        or owner.claim_id is None
        or owner.pid is None
        or owner.run_id is None
    ):
        return False
    if owner.pid == os.getpid():
        return is_local_claim_live(owner.instance_id, owner.claim_id)
    if owner.pid <= 0 or owner.claimed_at is None:
        return True
    try:
        return bool(await asyncio.to_thread(process_running, owner.pid, since=owner.claimed_at))
    except OSError, ValueError, RuntimeError, subprocess.SubprocessError:
        return True


__all__ = [
    "AbandonedOwner",
    "ClaimHandle",
    "ClaimOutcome",
    "PendingRecovery",
    "SessionWriters",
    "WriterCoordinator",
    "WriterLease",
    "WriterOwner",
    "build_lease",
    "check_not_nested_gate",
    "claim_shielded",
    "commit_gate_scope",
    "drain_shielded",
    "is_local_claim_live",
    "is_owner_live",
    "new_operation_ids",
    "register_live_claim",
    "unregister_live_claim",
]
