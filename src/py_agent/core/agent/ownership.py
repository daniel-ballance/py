"""Run ownership metadata, active-run tracking, and cross-process liveness probes."""

import asyncio
import os
import socket
import subprocess
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Literal, Protocol

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler
from pydantic_ai.run import AgentRunResult
from pydantic_ai_harness import StepPersistence
from pydantic_ai_harness.step_persistence import RunRecord
from pydantic_ai_harness.step_persistence.conversations import process_running
lazy from pydantic_ai_harness.sub_agents import DelegationTasks

from py_agent.core.agent.preview import first_prompt

OWNER_PID_KEY = "owner_pid"
OWNER_HOST_KEY = "owner_host"

type OwnerState = Literal["active", "gone", "unconfirmed"]


class ProcessProbe(Protocol):
    """Callable matching `process_running(pid, *, since=...)`."""

    def __call__(self, pid: int, *, since: datetime) -> bool: ...


_ACTIVE_LOCK = threading.Lock()
_ACTIVE_RUNS: set[str] = set()


def register_active_run(run_id: str) -> None:
    """Record a materialized run ID as live in the current process."""
    with _ACTIVE_LOCK:
        _ACTIVE_RUNS.add(run_id)


def release_active_run(run_id: str) -> None:
    """Remove a materialized run ID from the current process's live set."""
    with _ACTIVE_LOCK:
        _ACTIVE_RUNS.discard(run_id)


def is_active_run(run_id: str) -> bool:
    """Return True while `run_id` is owned by a live turn in this process."""
    with _ACTIVE_LOCK:
        return run_id in _ACTIVE_RUNS


@dataclass(slots=True)
class _TurnSlot:
    run_id: str | None = None


class TurnOwnership:
    """Keep a thread's materialized run active through LocalRuntime cleanup."""

    def __init__(self) -> None:
        self._threads: dict[str, _TurnSlot] = {}

    @contextmanager
    def turn(self, thread_id: str) -> Generator[None]:
        """Hold active-run ownership for `thread_id` until its cleanup completes."""
        slot = _TurnSlot()
        self._threads[thread_id] = slot
        try:
            yield
        finally:
            if self._threads.get(thread_id) is slot:
                del self._threads[thread_id]
            if slot.run_id is not None:
                release_active_run(slot.run_id)

    def attach(self, thread_id: str | None, run_id: str) -> bool:
        """Transfer release responsibility for `run_id` to an enclosing turn scope."""
        if thread_id is None or (slot := self._threads.get(thread_id)) is None:
            return False
        slot.run_id = run_id
        return True

    def run_id(self, thread_id: str) -> str | None:
        """Return the materialized run ID attached to `thread_id`, if any."""
        slot = self._threads.get(thread_id)
        return slot.run_id if slot is not None else None


@dataclass(kw_only=True)
class ParentSteps(StepPersistence[None]):
    """Persist parent-agent steps with owner metadata while excluding managed children."""

    delegation: bool = False
    capture_frontier: bool = True
    owners: TurnOwnership | None = field(default=None, repr=False, compare=False)

    async def before_run(self, ctx: RunContext[None]) -> None:
        """Stamp owner PID and host before Harness registers the run record."""
        self.metadata = {
            **self.metadata,
            OWNER_PID_KEY: str(os.getpid()),
            OWNER_HOST_KEY: socket.gethostname(),
        }
        await super().before_run(ctx)

    async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
        """Exclude managed children and stamp prompt titles on each materialized parent run."""
        if self.delegation and DelegationTasks.child_id() is not None:
            return AbstractCapability()
        steps = await super().for_run(ctx)
        preview = first_prompt(ctx.messages[-1:])
        if isinstance(steps, ParentSteps) and preview is not None:
            key = "preview" if len(ctx.messages) == 1 else "latest_prompt"
            return replace(steps, metadata={**steps.metadata, key: preview})
        return steps

    async def wrap_run(
        self,
        ctx: RunContext[None],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[object]:
        """Keep this materialized run registered as active across execution."""
        run_id = self.run_id
        held = False
        if run_id is not None:
            register_active_run(run_id)
            held = self.owners is not None and self.owners.attach(ctx.conversation_id, run_id)
        try:
            return await super().wrap_run(ctx, handler=handler)
        finally:
            if run_id is not None and not held:
                release_active_run(run_id)


def _parse_positive_pid(raw: str) -> int | None:
    if not (raw.isascii() and raw.isdigit()):
        return None
    pid = int(raw)
    return pid if pid > 0 else None


async def owner_state(record: RunRecord, *, probe: ProcessProbe = process_running) -> OwnerState:
    """Determine whether a run's owning process is active, confirmed gone, or unconfirmed."""
    if is_active_run(record.run_id):
        return "active"
    raw_host = record.metadata.get(OWNER_HOST_KEY)
    if raw_host is not None and raw_host != socket.gethostname():
        return "active"
    raw_pid = record.metadata.get(OWNER_PID_KEY)
    pid = _parse_positive_pid(raw_pid) if raw_pid is not None else None
    if pid is None:
        return "unconfirmed"
    if pid == os.getpid():
        return "active"
    try:
        running = await asyncio.to_thread(probe, pid, since=record.started_at)
    except OSError, ValueError, RuntimeError, subprocess.SubprocessError:
        return "active"
    return "active" if running else "gone"
