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

import threading
import weakref
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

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
