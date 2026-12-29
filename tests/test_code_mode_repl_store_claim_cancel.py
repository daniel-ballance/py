"""Regression tests for hard task cancellation during claim_shielded()."""

import asyncio
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic_ai import RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.step_persistence import InMemoryStepStore

from py_agent.core.agent.tools import InMemoryCodeModeReplStore
from py_agent.core.session import LocalRuntime
from py_agent.core.session.repl_lifecycle import ReplSessionTracker
from py_agent.core.session.turn import (
    ExclusiveClaimEnv,
    claim_and_recover,
    exclusive_write_scope,
)
from py_agent.core.session.writer_memory import MemoryWriterCoordinator
from py_agent.core.session.writer_recovery import RecoveryContext, recover_if_abandoned
from py_agent.core.session.writer_sqlite import SqliteWriterCoordinator
from py_agent.core.session.writers import ClaimOutcome, PendingRecovery, WriterLease
from py_agent.protocol import RunRequest
from tests.repl_store_helpers import (
    ScriptedCodeModel,
    assert_undefined,
    repl_settings,
    run_snippet,
)


def _ctx(conversation_id: str | None) -> RunContext[None]:
    return RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        conversation_id=conversation_id,
    )


async def _cancel_claim_after_commit(
    coord: MemoryWriterCoordinator | SqliteWriterCoordinator,
    monkeypatch: pytest.MonkeyPatch,
    thread_id: str,
    *,
    on_claim: Callable[[ClaimOutcome], None] | None,
) -> asyncio.Task[ClaimOutcome]:
    orig_inner = coord._claim_inner
    committed = asyncio.Event()
    allow_return = asyncio.Event()

    async def _paused_inner(
        tid: str, instance_id: str, kind: str, client_run_id: str | None
    ) -> ClaimOutcome:
        outcome = await orig_inner(tid, instance_id, kind, client_run_id)
        committed.set()
        await allow_return.wait()
        return outcome

    monkeypatch.setattr(coord, "_claim_inner", _paused_inner)
    task = asyncio.create_task(
        coord.claim(thread_id, instance_id="inst-a", kind="turn", on_claim=on_claim)
    )
    await asyncio.wait_for(committed.wait(), 5)
    monkeypatch.setattr(coord, "_claim_inner", orig_inner)
    task.cancel()
    await asyncio.sleep(0)
    allow_return.set()
    return task


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_claim_shielded_cancel_preserves_or_discards_repl_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    coord: MemoryWriterCoordinator | SqliteWriterCoordinator = (
        MemoryWriterCoordinator.for_store(object())
        if backend == "memory"
        else SqliteWriterCoordinator(tmp_path / "claim-cancel.db")
    )
    store = InMemoryCodeModeReplStore()
    tracker = ReplSessionTracker()

    await store.save(_ctx("t-cancel"), b"v1")
    first = await coord.claim("t-cancel", instance_id="inst-a", kind="turn")
    assert not tracker.observe_claim(first, store)
    await coord.release(first.permit)

    cancelled_task = await _cancel_claim_after_commit(
        coord, monkeypatch, "t-cancel", on_claim=tracker.on_claim(store)
    )
    with pytest.raises(asyncio.CancelledError):
        await cancelled_task
    assert store.has_state("t-cancel")

    follow = await coord.claim(
        "t-cancel", instance_id="inst-a", kind="turn", on_claim=tracker.on_claim(store)
    )
    assert follow.abandoned is None
    assert follow.pending_recovery is None
    assert store.has_state("t-cancel")
    await coord.release(follow.permit)

    external = await coord.claim("t-cancel", instance_id="inst-b", kind="turn")
    await coord.release(external.permit)
    ext_cancelled = await _cancel_claim_after_commit(
        coord, monkeypatch, "t-cancel", on_claim=tracker.on_claim(store)
    )
    with pytest.raises(asyncio.CancelledError):
        await ext_cancelled
    assert not store.has_state("t-cancel")
    after_ext = await coord.claim("t-cancel", instance_id="inst-a", kind="turn")
    assert after_ext.abandoned is None
    await coord.release(after_ext.permit)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_claim_shielded_cancel_callback_error_and_pre_commit_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    coord: MemoryWriterCoordinator | SqliteWriterCoordinator = (
        MemoryWriterCoordinator.for_store(object())
        if backend == "memory"
        else SqliteWriterCoordinator(tmp_path / "claim-cancel-edges.db")
    )

    def _boom(_outcome: ClaimOutcome) -> None:
        msg = "cancel on_claim boom"
        raise RuntimeError(msg)

    boom_task = await _cancel_claim_after_commit(coord, monkeypatch, "t-cancel", on_claim=_boom)
    with pytest.raises(RuntimeError, match="cancel on_claim boom"):
        await boom_task
    owner = await coord.inspect_owner("t-cancel")
    assert owner is not None
    assert not owner.is_active
    after_boom = await coord.claim("t-cancel", instance_id="inst-a", kind="turn")
    assert after_boom.abandoned is None
    await coord.release(after_boom.permit)

    none_cb_task = await _cancel_claim_after_commit(coord, monkeypatch, "t-cancel", on_claim=None)
    with pytest.raises(asyncio.CancelledError):
        await none_cb_task
    after_none = await coord.claim("t-cancel", instance_id="inst-a", kind="turn")
    assert after_none.abandoned is None
    await coord.release(after_none.permit)

    observed: list[int] = []
    entered = asyncio.Event()
    allow_fail = asyncio.Event()
    orig_inner = coord._claim_inner

    async def _fail_inner(
        tid: str, instance_id: str, kind: str, client_run_id: str | None
    ) -> ClaimOutcome:
        del tid, instance_id, kind, client_run_id
        entered.set()
        await allow_fail.wait()
        msg = "pre-commit failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(coord, "_claim_inner", _fail_inner)
    pre_commit_task = asyncio.create_task(
        coord.claim(
            "t-cancel",
            instance_id="inst-a",
            kind="turn",
            on_claim=lambda outcome: observed.append(outcome.permit.generation),
        )
    )
    await asyncio.wait_for(entered.wait(), 5)
    monkeypatch.setattr(coord, "_claim_inner", orig_inner)
    pre_commit_task.cancel()
    await asyncio.sleep(0)
    allow_fail.set()
    with pytest.raises(asyncio.CancelledError):
        await pre_commit_task
    assert observed == []


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_claim_callers_invoke_on_claim_once(tmp_path: Path, backend: str) -> None:
    coord: MemoryWriterCoordinator | SqliteWriterCoordinator = (
        MemoryWriterCoordinator.for_store(object())
        if backend == "memory"
        else SqliteWriterCoordinator(tmp_path / "claim-once.db")
    )
    observed: list[int] = []
    raw = InMemoryStepStore()
    ctx = RecoveryContext(
        fenced_store=raw,
        raw_store=raw,
        writers=coord,
        instance_id="inst-a",
        extensions=(),
        on_claim=lambda outcome: observed.append(outcome.permit.generation),
    )
    env = ExclusiveClaimEnv(recovery=ctx, active_permits={})
    permit = await claim_and_recover(env, "t-once", kind="turn")
    await coord.release(permit)
    assert len(observed) == 1
    async with exclusive_write_scope(env, "t-once", kind="panel", clear_pending=False):
        pass
    assert len(observed) == 2
    seed = await coord.claim("t-once-rec", instance_id="inst-seed", kind="turn")
    await coord.mark_pending_recovery(seed.permit, kind="turn")
    await coord.release(seed.permit, clear_pending=False)
    await recover_if_abandoned(ctx, "t-once-rec")
    assert len(observed) == 3


@pytest.mark.integration
async def test_hard_cancel_during_claim_shielded_preserves_or_invalidates_repl_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared_store = InMemoryStepStore()
    model_a = ScriptedCodeModel()
    model_b = ScriptedCodeModel()

    async with (
        LocalRuntime(repl_settings(tmp_path), model=model_a, step_store=shared_store) as runtime_a,
        LocalRuntime(repl_settings(tmp_path), model=model_b, step_store=shared_store) as runtime_b,
    ):
        assert "777" in await run_snippet(runtime_a, model_a, "t-claim-cancel", "kept = 777\nkept")

        async def _hard_cancel_next_turn() -> None:
            coord = runtime_a._writers
            assert isinstance(coord, MemoryWriterCoordinator)
            orig_inner = coord._claim_inner
            committed = asyncio.Event()
            allow_return = asyncio.Event()

            async def _paused_inner(
                tid: str, instance_id: str, kind: str, client_run_id: str | None
            ):
                outcome = await orig_inner(tid, instance_id, kind, client_run_id)
                committed.set()
                await allow_return.wait()
                return outcome

            monkeypatch.setattr(coord, "_claim_inner", _paused_inner)
            task = asyncio.create_task(run_snippet(runtime_a, model_a, "t-claim-cancel", "kept"))
            await asyncio.wait_for(committed.wait(), 5)
            monkeypatch.setattr(coord, "_claim_inner", orig_inner)
            task.cancel()
            await asyncio.sleep(0)
            allow_return.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            owner = await coord.inspect_owner("t-claim-cancel")
            assert owner is not None
            assert not owner.is_active

        await _hard_cancel_next_turn()
        assert runtime_a._bindings.tools.repl_store.has_state("t-claim-cancel")
        assert "777" in await run_snippet(runtime_a, model_a, "t-claim-cancel", "kept")

        assert "3" in await run_snippet(runtime_b, model_b, "t-claim-cancel", "1 + 2")
        await _hard_cancel_next_turn()
        assert not runtime_a._bindings.tools.repl_store.has_state("t-claim-cancel")
        assert_undefined(
            await run_snippet(runtime_a, model_a, "t-claim-cancel", "kept"),
            "kept",
        )


async def _drain_turn(runtime: LocalRuntime, thread_id: str) -> None:
    async for _ in runtime.run_stream(RunRequest(thread_id=thread_id, prompt="cancelled turn")):
        pass


@pytest.mark.integration
async def test_sqlite_cancel_during_mark_pending_recovery_preserves_repl_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedCodeModel()
    async with LocalRuntime(repl_settings(tmp_path), model=model) as runtime:
        coord = runtime._writers
        assert isinstance(coord, SqliteWriterCoordinator)
        assert "4242" in await run_snippet(runtime, model, "t-mark-cancel", "kept = 4242\nkept")
        assert runtime._bindings.tools.repl_store.has_state("t-mark-cancel")

        orig_update = coord._update_pending
        committed = asyncio.Event()
        allow_return = asyncio.Event()

        async def _paused_update(permit: WriterLease, kind: str | None) -> None:
            await orig_update(permit, kind)
            if kind is not None:
                committed.set()
                await allow_return.wait()

        monkeypatch.setattr(coord, "_update_pending", _paused_update)
        task = asyncio.create_task(_drain_turn(runtime, "t-mark-cancel"))
        try:
            await asyncio.wait_for(committed.wait(), 5)
            assert await coord.has_pending_recovery("t-mark-cancel")
            monkeypatch.setattr(coord, "_update_pending", orig_update)
            task.cancel()
            await asyncio.sleep(0)
        finally:
            allow_return.set()

        with pytest.raises(asyncio.CancelledError):
            await task
        owner = await coord.inspect_owner("t-mark-cancel")
        assert owner is not None
        assert not owner.is_active
        assert not await coord.has_pending_recovery("t-mark-cancel")
        assert runtime._bindings.tools.repl_store.has_state("t-mark-cancel")
        assert "4242" in await run_snippet(runtime, model, "t-mark-cancel", "kept")


@pytest.mark.integration
async def test_sqlite_cancel_during_reconcile_keeps_inherited_pending_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ScriptedCodeModel()
    async with LocalRuntime(repl_settings(tmp_path), model=model) as runtime:
        coord = runtime._writers
        assert isinstance(coord, SqliteWriterCoordinator)

        seeded = await coord.claim("t-reconcile-cancel", instance_id="earlier-writer", kind="turn")
        await coord.mark_pending_recovery(seeded.permit, kind="turn")
        await coord.release(seeded.permit, clear_pending=False)
        expected_pending = PendingRecovery(
            thread_id="t-reconcile-cancel",
            generation=seeded.permit.generation,
            run_id=seeded.permit.run_id,
            kind="turn",
        )
        assert await coord.has_pending_recovery("t-reconcile-cancel")

        entered = asyncio.Event()

        async def _paused_reconcile(*_args: object, **_kwargs: object) -> int:
            entered.set()
            await asyncio.Future()
            return 0

        with monkeypatch.context() as patch:
            patch.setattr(
                "py_agent.core.session.turn.reconcile_interrupted_thread",
                _paused_reconcile,
            )
            task = asyncio.create_task(_drain_turn(runtime, "t-reconcile-cancel"))
            try:
                await asyncio.wait_for(entered.wait(), 5)
            finally:
                task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await task

        owner = await coord.inspect_owner("t-reconcile-cancel")
        assert owner is not None
        assert not owner.is_active
        assert await coord.has_pending_recovery("t-reconcile-cancel")

        follow = await coord.claim("t-reconcile-cancel", instance_id="verifier", kind="recovery")
        try:
            assert follow.pending_recovery == expected_pending
        finally:
            await coord.release(follow.permit, clear_pending=True)
        assert await coord.has_pending_recovery("t-reconcile-cancel")

        assert "2" in await run_snippet(runtime, model, "t-reconcile-cancel", "1 + 1")
        assert not await coord.has_pending_recovery("t-reconcile-cancel")
