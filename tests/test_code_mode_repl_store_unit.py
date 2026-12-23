"""Unit tests for InMemoryCodeModeReplStore, build_code_mode wiring, and ReplSessionTracker."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic_ai import RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.step_persistence import InMemoryStepStore
from pydantic_ai_harness.sub_agents import DelegationTasks

from py_agent.config import PySettings
from py_agent.core.agent.tools import (
    InMemoryCodeModeReplStore,
    ObserveTools,
    build_code_mode,
)
from py_agent.core.session.repl_lifecycle import ReplSessionTracker
from py_agent.core.session.turn import (
    ExclusiveClaimEnv,
    claim_and_recover,
    exclusive_write_scope,
)
from py_agent.core.session.writer_memory import MemoryWriterCoordinator
from py_agent.core.session.writer_recovery import RecoveryContext, recover_if_abandoned
from py_agent.core.session.writers import ClaimOutcome, PendingRecovery
from py_agent.plugins import PluginRegistry
from py_agent.plugins.contracts import AgentServices


def _ctx(conversation_id: str | None) -> RunContext[None]:
    return RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        conversation_id=conversation_id,
    )


async def test_store_unit_lru_oversized_overwrite_and_anonymous() -> None:
    store = InMemoryCodeModeReplStore(max_threads=2, max_state_bytes=10, max_total_bytes=15)

    for blank in (None, "", "   "):
        ctx = _ctx(blank)
        await store.save(ctx, b"abc")
        assert await store.load(ctx) is None
    assert len(store) == 0

    await store.save(_ctx("a"), b"123456")
    await store.save(_ctx("b"), b"abcdef")
    assert len(store) == 2
    assert store.has_state("a")
    assert await store.load(_ctx("a")) == b"123456"

    await store.save(_ctx("c"), b"xyz123")
    assert not store.has_state("b")
    assert store.has_state("a")
    assert store.has_state("c")

    await store.save(_ctx("c"), b"1234567890")
    assert not store.has_state("a")
    assert await store.load(_ctx("c")) == b"1234567890"

    await store.save(_ctx("c"), b"12345")
    assert await store.load(_ctx("c")) == b"12345"

    await store.save(_ctx("c"), b"01234567890")
    assert not store.has_state("c")
    assert len(store) == 0

    await store.save(_ctx("d"), b"hello")
    await store.save(_ctx("d"), None)
    assert not store.has_state("d")
    assert not store.discard("missing")

    await store.save(_ctx("e"), b"hello")
    assert store.discard("e")
    assert not store.has_state("e")

    await store.save(_ctx("f"), b"1234")
    store.clear()
    assert len(store) == 0


async def test_store_delegated_child_isolation_and_parent_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryCodeModeReplStore(delegation=True)

    @dataclass
    class _FakeTask:
        id: str
        conversation_id: str
        parent_id: str | None = None

    def _set_child(cid: str | None) -> None:
        monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: cid))

    _set_child(None)
    await store.save(_ctx("thread-a"), b"parent-state")
    _set_child("child-1")
    monkeypatch.setattr(DelegationTasks, "current", staticmethod(lambda: None))
    await store.save(_ctx("thread-a"), b"child-same-conv")
    await store.save(_ctx("child-1"), b"child-own-conv")
    assert await store.load(_ctx("thread-a")) == b"child-same-conv"
    assert await store.load(_ctx("child-1")) == b"child-own-conv"

    owner = SimpleNamespace(
        records={
            "root-task": _FakeTask("root-task", "thread-a", None),
            "mid-task": _FakeTask("mid-task", "mid-conv", "root-task"),
            "leaf-task": _FakeTask("leaf-task", "leaf-conv", "mid-task"),
            "orphan-task": _FakeTask("orphan-task", "thread-b", "missing-parent"),
            "cycle-a": _FakeTask("cycle-a", "thread-c", "cycle-b"),
            "cycle-b": _FakeTask("cycle-b", "thread-c", "cycle-a"),
        }
    )
    monkeypatch.setattr(DelegationTasks, "current", staticmethod(lambda: owner))
    for task_id, payload in (
        ("leaf-task", b"leaf-state"),
        ("orphan-task", b"orphan-state"),
        ("cycle-a", b"cycle-state"),
        ("unknown-task", b"unknown-state"),
    ):
        _set_child(task_id)
        await store.save(_ctx(task_id), payload)
        assert await store.load(_ctx(task_id)) == payload

    _set_child(None)
    assert await store.load(_ctx("thread-a")) == b"parent-state"
    for colliding in ("child-1", "leaf-task", "orphan-task", "thread-a\x00child:child-1"):
        assert not store.has_state(colliding)
        assert await store.load(_ctx(colliding)) is None
    await store.save(_ctx("leaf-task"), b"top-leaf-state")
    assert store.has_state("leaf-task")
    _set_child("leaf-task")
    assert await store.load(_ctx("leaf-task")) == b"leaf-state"

    _set_child(None)
    assert store.discard("thread-a")
    assert not store.has_state("thread-a")
    assert store.has_state("leaf-task")
    assert await store.load(_ctx("leaf-task")) == b"top-leaf-state"
    _set_child("child-1")
    assert await store.load(_ctx("thread-a")) is None
    assert await store.load(_ctx("child-1")) == b"child-own-conv"
    _set_child("leaf-task")
    assert await store.load(_ctx("leaf-task")) is None

    _set_child(None)
    assert store.discard("thread-b")
    _set_child("orphan-task")
    assert await store.load(_ctx("orphan-task")) is None
    _set_child(None)
    assert store.discard("thread-c")
    _set_child("cycle-a")
    assert await store.load(_ctx("cycle-a")) is None
    _set_child("unknown-task")
    assert await store.load(_ctx("unknown-task")) == b"unknown-state"


def test_build_code_mode_default_and_custom_store_wiring(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), reasoning_effort=False)
    registry = PluginRegistry([])
    observer = ObserveTools(delegation=True)
    host = AgentServices(TestModel(), lambda spec: spec)

    default_cm = build_code_mode(settings, registry, observer, (), host)
    assert default_cm.repl_store is observer.repl_store
    assert observer.repl_store.delegation is True

    custom_store = InMemoryCodeModeReplStore()
    custom_cm = build_code_mode(settings, registry, observer, (), host, repl_store=custom_store)
    assert custom_cm.repl_store is custom_store


async def test_repl_session_tracker_generation_fencing() -> None:
    store = InMemoryCodeModeReplStore()
    tracker = ReplSessionTracker()

    await store.save(_ctx("t1"), b"state")
    coord = MemoryWriterCoordinator.for_store(object())

    first = await coord.claim("t1", instance_id="inst-a", kind="turn")
    assert not tracker.observe_claim(first, store)
    assert store.has_state("t1")
    await coord.release(first.permit)

    second = await coord.claim("t1", instance_id="inst-a", kind="compaction")
    callback = tracker.on_claim(store)
    callback(second)
    assert store.has_state("t1")
    await coord.release(second.permit)

    external = await coord.claim("t1", instance_id="inst-b", kind="turn")
    await coord.release(external.permit)

    third = await coord.claim("t1", instance_id="inst-a", kind="turn")
    assert tracker.observe_claim(third, store)
    assert not store.has_state("t1")
    await coord.release(third.permit)

    await store.save(_ctx("t1"), b"state")
    fourth = await coord.claim("t1", instance_id="inst-a", kind="turn")
    recovered = ClaimOutcome(
        permit=fourth.permit,
        abandoned=None,
        pending_recovery=PendingRecovery(
            thread_id="t1", generation=fourth.permit.generation - 1, run_id="r-old", kind="turn"
        ),
    )
    assert tracker.observe_claim(recovered, store)
    assert not store.has_state("t1")
    await coord.release(fourth.permit)

    await store.save(_ctx("t1"), b"state")
    tracker.discard("t1", store)
    assert not store.has_state("t1")

    await store.save(_ctx("t2"), b"state")
    tracker.clear(store)
    assert len(store) == 0


async def test_on_claim_failure_releases_writer_leases() -> None:
    raw = InMemoryStepStore()
    coord = MemoryWriterCoordinator.for_store(raw)

    def _boom(_outcome: ClaimOutcome) -> None:
        msg = "on_claim boom"
        raise RuntimeError(msg)

    ctx = RecoveryContext(
        fenced_store=raw,
        raw_store=raw,
        writers=coord,
        instance_id="inst-a",
        extensions=(),
        on_claim=_boom,
    )
    env = ExclusiveClaimEnv(recovery=ctx, active_permits={})

    with pytest.raises(RuntimeError, match="on_claim boom"):
        await claim_and_recover(env, "t-claim", kind="turn")
    assert "t-claim" not in env.active_permits
    follow_claim = await coord.claim("t-claim", instance_id="inst-b", kind="turn")
    await coord.release(follow_claim.permit)

    with pytest.raises(RuntimeError, match="on_claim boom"):
        async with exclusive_write_scope(env, "t-scope", kind="delete", clear_pending=True):
            pytest.fail("scope should not enter when on_claim raises")
    assert "t-scope" not in env.active_permits
    follow_scope = await coord.claim("t-scope", instance_id="inst-b", kind="turn")
    await coord.release(follow_scope.permit)

    seed = await coord.claim("t-recover", instance_id="inst-seed", kind="turn")
    await coord.mark_pending_recovery(seed.permit, kind="turn")
    await coord.release(seed.permit, clear_pending=False)
    with pytest.raises(RuntimeError, match="on_claim boom"):
        await recover_if_abandoned(ctx, "t-recover")
    follow_recover = await coord.claim("t-recover", instance_id="inst-b", kind="turn")
    await coord.release(follow_recover.permit)
