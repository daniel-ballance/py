"""Narrow write-permit protocol and ContextVar for fencing plugin session mutations."""

from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol, runtime_checkable

from py_agent.protocol import ConcurrentRunError


@runtime_checkable
class WritePermit(Protocol):
    """Active writer ownership token gating mutations on one conversation."""

    @property
    def thread_id(self) -> str: ...

    @property
    def generation(self) -> int: ...

    @property
    def run_id(self) -> str: ...

    async def commit[T](self, operation: Callable[[], Awaitable[T]]) -> T: ...


current_write_permit: ContextVar[WritePermit | None] = ContextVar(
    "py_session_write_permit",
    default=None,
)


def active_write_permit() -> WritePermit | None:
    """Return the write permit bound to the current async execution context."""
    return current_write_permit.get()


@contextmanager
def bind_write_permit(permit: WritePermit | None) -> Generator[None]:
    """Bind a write permit for the duration of a single storage or turn step."""
    token = current_write_permit.set(permit)
    try:
        yield
    finally:
        current_write_permit.reset(token)


async def commit_if_permitted[T](
    thread_id: str,
    operation: Callable[[], Awaitable[T]],
) -> T:
    """Fence a plugin mutation when a write permit is bound; allow standalone callers."""
    permit = current_write_permit.get()
    if permit is None:
        return await operation()
    if permit.thread_id != thread_id:
        msg = f"Write permit for '{permit.thread_id}' cannot mutate '{thread_id}'."
        raise ConcurrentRunError(msg)
    return await permit.commit(operation)
