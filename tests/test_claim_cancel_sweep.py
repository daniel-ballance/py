"""Cancel a writer claim at every suspension point instead of at hand-picked ones."""

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from pydantic_ai_harness.step_persistence import InMemoryStepStore

from py_agent.core.session.turn import ExclusiveClaimEnv, claim_and_recover
from py_agent.core.session.writer_memory import MemoryWriterCoordinator
from py_agent.core.session.writer_recovery import RecoveryContext
from py_agent.core.session.writer_sqlite import SqliteWriterCoordinator

MAX_CANCEL_POINTS = 500


async def cancelled_at(step: int, operation: Callable[[], Awaitable[object]]) -> bool:
    """Cancel `operation` after `step` loop turns; return False once it finishes first."""
    task = asyncio.ensure_future(operation())
    for _ in range(step):
        await asyncio.sleep(0)
        if task.done():
            break
    if task.done():
        await task
        return False
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    return True


async def _inline[**P, T](fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """Replace `asyncio.to_thread` so each cancellation point is reached on every run."""
    await asyncio.sleep(0)
    return fn(*args, **kwargs)


@pytest.mark.parametrize("inherited", [False, True], ids=["fresh", "inherited-recovery"])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_a_claim_cancelled_anywhere_leaves_no_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, *, inherited: bool
) -> None:
    monkeypatch.setattr(asyncio, "to_thread", _inline)
    reconciled: list[str] = []

    async def _reconcile(_ctx: RecoveryContext, thread_id: str, **_kwargs: object) -> int:
        await asyncio.sleep(0)
        reconciled.append(thread_id)
        return 0

    monkeypatch.setattr("py_agent.core.session.turn.reconcile_interrupted_thread", _reconcile)
    coord = (
        MemoryWriterCoordinator.for_store(tmp_path)
        if backend == "memory"
        else SqliteWriterCoordinator(tmp_path / "sweep.db")
    )
    announced: list[int] = []
    raw = InMemoryStepStore()
    recovery = RecoveryContext(
        fenced_store=raw,
        raw_store=raw,
        writers=coord,
        instance_id="sweep",
        on_claim=lambda outcome: announced.append(outcome.permit.generation),
    )
    env = ExclusiveClaimEnv(recovery=recovery, active_permits={})

    for step in range(1, MAX_CANCEL_POINTS):
        thread = f"thread-{step}"
        first = 1
        if inherited:
            earlier = await coord.claim(thread, instance_id="crashed", kind="turn")
            await coord.mark_pending_recovery(earlier.permit, kind="turn")
            await coord.release(earlier.permit, clear_pending=False)
            first = 2
        announced.clear()
        where = f"cancelled after {step} loop turns"
        if not await cancelled_at(step, lambda t=thread: claim_and_recover(env, t, kind="turn")):
            assert step > 1
            return
        assert thread not in env.active_permits, where
        owner = await coord.inspect_owner(thread)
        assert owner is None or not owner.is_active, f"the lease leaked when {where}"
        following = await coord.claim(thread, instance_id="next", kind="turn")
        assert announced == list(range(first, following.permit.generation)), (
            f"a committed claim was not announced exactly once when {where}"
        )
        assert following.needs_recovery == (inherited and thread not in reconciled), (
            f"wrong crash recovery state when {where}"
        )
        await coord.release(following.permit)
    pytest.fail("the claim never finished")
