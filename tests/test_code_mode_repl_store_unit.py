"""Unit tests for InMemoryCodeModeReplStore, build_code_mode wiring, and ReplSessionTracker."""

import asyncio
import gc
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


async def test_build_code_mode_default_and_custom_store_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    assert observer.repl_store is custom_store
    assert custom_store.delegation is True

    monkeypatch.setattr(DelegationTasks, "current", staticmethod(lambda: None))
    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: "shared-id"))
    await custom_store.save(_ctx("shared-id"), b"child-state")
    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: None))
    assert not custom_store.has_state("shared-id")
    await custom_store.save(_ctx("shared-id"), b"top-state")
    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: "shared-id"))
    assert await custom_store.load(_ctx("shared-id")) == b"child-state"
    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: None))

    marker = object()

    async def _fenced_handler():
        custom_store.discard("t-custom")
        await custom_store.save(_ctx("t-custom"), b"stale-custom")
        assert not custom_store.has_state("t-custom")
        return marker

    assert await observer.wrap_run(_ctx("t-custom"), handler=_fenced_handler) is marker

    class _StubReplStore:
        async def load(self, ctx: RunContext[None]) -> bytes | None:
            del ctx
            return None

        async def save(self, ctx: RunContext[None], state: bytes | None) -> None:
            del ctx, state

    stub = _StubReplStore()
    stub_cm = build_code_mode(settings, registry, observer, (), host, repl_store=stub)
    assert stub_cm.repl_store is stub
    assert observer.repl_store is custom_store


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
    assert follow_claim.abandoned is None
    await coord.release(follow_claim.permit)

    with pytest.raises(RuntimeError, match="on_claim boom"):
        async with exclusive_write_scope(env, "t-scope", kind="delete", clear_pending=True):
            pytest.fail("scope should not enter when on_claim raises")
    assert "t-scope" not in env.active_permits
    follow_scope = await coord.claim("t-scope", instance_id="inst-b", kind="turn")
    assert follow_scope.abandoned is None
    await coord.release(follow_scope.permit)

    seed = await coord.claim("t-recover", instance_id="inst-seed", kind="turn")
    await coord.mark_pending_recovery(seed.permit, kind="turn")
    await coord.release(seed.permit, clear_pending=False)
    with pytest.raises(RuntimeError, match="on_claim boom"):
        await recover_if_abandoned(ctx, "t-recover")
    follow_recover = await coord.claim("t-recover", instance_id="inst-b", kind="turn")
    assert follow_recover.abandoned is None
    await coord.release(follow_recover.permit)


async def test_store_max_total_bytes_rejects_oversized_singleton() -> None:
    store = InMemoryCodeModeReplStore(max_threads=4, max_state_bytes=8, max_total_bytes=3)
    await store.save(_ctx("t1"), b"ab")
    assert await store.load(_ctx("t1")) == b"ab"

    await store.save(_ctx("t1"), b"12345")
    assert not store.has_state("t1")
    assert len(store) == 0

    await store.save(_ctx("t2"), b"12345")
    assert len(store) == 0

    await store.save(_ctx("t2"), b"xyz")
    assert await store.load(_ctx("t2")) == b"xyz"


async def test_store_blank_parent_conversation_skips_child_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryCodeModeReplStore(delegation=True)

    @dataclass
    class _FakeTask:
        id: str
        conversation_id: str
        parent_id: str | None = None

    owner = SimpleNamespace(
        records={
            "blank-root": _FakeTask("blank-root", "", None),
            "ws-root": _FakeTask("ws-root", "   ", None),
            "nested-blank": _FakeTask("nested-blank", "nested-conv", "ws-root"),
        }
    )
    monkeypatch.setattr(DelegationTasks, "current", staticmethod(lambda: owner))
    for task_id in ("blank-root", "ws-root", "nested-blank"):
        monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda tid=task_id: tid))
        ctx = _ctx(task_id)
        await store.save(ctx, b"secret")
        assert await store.load(ctx) is None
        assert store.capture_fence(ctx) is None
    assert len(store) == 0


async def test_store_epoch_fencing_discard_clear_restart_and_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryCodeModeReplStore(max_threads=2, delegation=True)

    fence_a1 = store.capture_fence(_ctx("t1"))
    fence_b1 = store.capture_fence(_ctx("t2"))
    store.discard("t2")
    await store.save(_ctx("t2"), b"stale-restart-skip-load", fence=fence_b1)
    assert not store.has_state("t2")
    assert await store.load(_ctx("t2"), fence=fence_b1) is None

    await store.save(_ctx("t1"), b"still-valid", fence=fence_a1)
    assert await store.load(_ctx("t1"), fence=fence_a1) == b"still-valid"

    fence_b2 = store.capture_fence(_ctx("t2"))
    await store.save(_ctx("t2"), b"fresh-after-discard", fence=fence_b2)
    assert await store.load(_ctx("t2"), fence=fence_b2) == b"fresh-after-discard"

    await store.save(_ctx("t2"), None, fence=fence_b1)
    assert await store.load(_ctx("t2"), fence=fence_b2) == b"fresh-after-discard"

    @dataclass
    class _FakeTask:
        id: str
        conversation_id: str
        parent_id: str | None = None

    owner = SimpleNamespace(
        records={
            "c1": _FakeTask("c1", "parent-1", None),
            "c2": _FakeTask("c2", "c2-conv", "c1"),
        }
    )
    monkeypatch.setattr(DelegationTasks, "current", staticmethod(lambda: owner))
    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: "c2"))
    child_fence = store.capture_fence(_ctx("c2"))
    owner.records.clear()
    store.discard("parent-1")
    await store.save(_ctx("c2"), b"late-child", fence=child_fence)
    assert await store.load(_ctx("c2"), fence=child_fence) is None

    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: "unknown-c"))
    unknown_fence = store.capture_fence(_ctx("unknown-c"))
    store.clear()
    await store.save(_ctx("unknown-c"), b"stale-after-clear", fence=unknown_fence)
    assert await store.load(_ctx("unknown-c"), fence=unknown_fence) is None
    fresh_fence = store.capture_fence(_ctx("unknown-c"))
    await store.save(_ctx("unknown-c"), b"post-clear", fence=fresh_fence)
    assert await store.load(_ctx("unknown-c"), fence=fresh_fence) == b"post-clear"


async def test_store_unrelated_discards_preserve_active_runs_and_bounded_tokens(
    tmp_path: Path,
) -> None:
    bounded = InMemoryCodeModeReplStore(max_threads=2)
    await bounded.save(_ctx("active-normal"), b"before-normal")
    await bounded.save(_ctx("active-restart"), b"before-restart")

    old_fence = bounded.capture_fence(_ctx("evicted-thread"))
    normal_fence = bounded.capture_fence(_ctx("active-normal"))
    restart_fence = bounded.capture_fence(_ctx("active-restart"))
    bounded.discard("evicted-thread")
    for idx in range(50):
        bounded.discard(f"nonexistent-{idx}")

    await bounded.save(_ctx("evicted-thread"), b"must-not-persist", fence=old_fence)
    assert not bounded.has_state("evicted-thread")
    await bounded.save(_ctx("active-normal"), b"after-normal", fence=normal_fence)
    assert await bounded.load(_ctx("active-normal"), fence=normal_fence) == b"after-normal"
    await bounded.save(_ctx("active-restart"), b"after-restart", fence=restart_fence)
    assert await bounded.load(_ctx("active-restart"), fence=restart_fence) == b"after-restart"
    await bounded.save(_ctx("active-restart"), None, fence=restart_fence)
    assert not bounded.has_state("active-restart")

    fresh_fence = bounded.capture_fence(_ctx("evicted-thread"))
    await bounded.save(_ctx("evicted-thread"), b"ok-now", fence=fresh_fence)
    assert await bounded.load(_ctx("evicted-thread"), fence=fresh_fence) == b"ok-now"

    del old_fence, normal_fence, restart_fence, fresh_fence
    gc.collect()
    bounded.discard("nonexistent-prune")
    assert len(bounded._active_tokens) == 0
    for idx in range(50):
        bounded.discard(f"ghost-{idx}")
    assert len(bounded._active_tokens) == 0
    for idx in range(50):
        bounded.capture_fence(_ctx(f"seq-{idx}"))
    gc.collect()
    assert len(bounded._active_tokens) <= 1

    settings = PySettings(workspace=tmp_path, enabled_plugins=(), reasoning_effort=False)
    registry = PluginRegistry([])
    observer = ObserveTools(delegation=True)
    other_store = InMemoryCodeModeReplStore()
    host = AgentServices(TestModel(), lambda spec: spec)

    code_mode = build_code_mode(settings, registry, observer, (), host)
    assert type(code_mode).__name__ == "CodeMode"
    assert code_mode.repl_store is observer.repl_store
    marker = object()

    async def _handler():
        observer.repl_store.discard("t-wrap")
        await observer.repl_store.save(_ctx("t-wrap"), b"stale-in-wrap")
        assert not observer.repl_store.has_state("t-wrap")
        await other_store.save(_ctx("t-wrap"), b"other-store-ok")
        assert await other_store.load(_ctx("t-wrap")) == b"other-store-ok"
        return marker

    assert await observer.wrap_run(_ctx("t-wrap"), handler=_handler) is marker


@pytest.mark.parametrize("clear_records", [False, True])
async def test_store_inherited_parent_fence_invalidates_child_entering_after_discard(
    monkeypatch: pytest.MonkeyPatch, *, clear_records: bool
) -> None:
    @dataclass
    class _FakeTask:
        id: str
        conversation_id: str
        parent_id: str | None = None

    observer = ObserveTools(delegation=True, repl_store=InMemoryCodeModeReplStore(delegation=True))
    owner = SimpleNamespace(records={"child-bg": _FakeTask("child-bg", "parent-inherit", None)})
    monkeypatch.setattr(DelegationTasks, "current", staticmethod(lambda: owner))
    release_child = asyncio.Event()
    child_done = object()
    parent_done = object()
    child_task: asyncio.Task[object] | None = None

    async def _child_coro() -> object:
        await release_child.wait()
        monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: "child-bg"))

        async def _child_handler():
            await observer.repl_store.save(_ctx("child-bg"), b"late-inherited-child")
            return child_done

        try:
            return await observer.wrap_run(_ctx("child-bg"), handler=_child_handler)
        finally:
            monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: None))

    async def _parent_handler():
        nonlocal child_task
        child_task = asyncio.create_task(_child_coro())
        return parent_done

    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: None))
    assert await observer.wrap_run(_ctx("parent-inherit"), handler=_parent_handler) is parent_done
    assert child_task is not None
    if clear_records:
        owner.records.clear()
    observer.repl_store.discard("parent-inherit")
    release_child.set()
    assert await child_task is child_done
    assert len(observer.repl_store) == 0


async def test_build_code_mode_shared_store_and_reused_observer_multi_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), reasoning_effort=False)
    registry = PluginRegistry([])
    host = AgentServices(TestModel(), lambda spec: spec)

    shared_store = InMemoryCodeModeReplStore()
    obs_delegated = ObserveTools(delegation=True)
    obs_plain = ObserveTools(delegation=False)
    build_code_mode(settings, registry, obs_delegated, (), host, repl_store=shared_store)
    assert shared_store.delegation is True
    build_code_mode(settings, registry, obs_plain, (), host, repl_store=shared_store)
    assert shared_store.delegation is True

    monkeypatch.setattr(DelegationTasks, "current", staticmethod(lambda: None))
    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: "c-1"))
    await shared_store.save(_ctx("shared-t"), b"child-bytes")
    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: None))
    await shared_store.save(_ctx("shared-t"), b"parent-bytes")
    assert await shared_store.load(_ctx("shared-t")) == b"parent-bytes"
    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: "c-1"))
    assert await shared_store.load(_ctx("shared-t")) == b"child-bytes"
    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: None))

    reused_observer = ObserveTools(delegation=True)
    store_a = InMemoryCodeModeReplStore()
    store_b = InMemoryCodeModeReplStore()
    unbound_store = InMemoryCodeModeReplStore()
    cm_a = build_code_mode(settings, registry, reused_observer, (), host, repl_store=store_a)
    cm_b = build_code_mode(settings, registry, reused_observer, (), host, repl_store=store_b)
    assert cm_a.repl_store is store_a
    assert cm_b.repl_store is store_b
    assert reused_observer.repl_store is store_b
    assert store_a.delegation is True
    assert store_b.delegation is True

    outer_observer = ObserveTools()
    marker = object()

    async def _multi_handler():
        store_a.discard("t-multi")
        await store_a.save(_ctx("t-multi"), b"stale-a")
        assert not store_a.has_state("t-multi")

        await store_b.save(_ctx("t-multi"), b"live-b")
        assert await store_b.load(_ctx("t-multi")) == b"live-b"

        store_b.discard("t-multi")
        await store_b.save(_ctx("t-multi"), b"stale-b")
        assert not store_b.has_state("t-multi")

        unbound_store.discard("t-multi")
        await unbound_store.save(_ctx("t-multi"), b"unbound-ok")
        assert await unbound_store.load(_ctx("t-multi")) == b"unbound-ok"

        outer_observer.repl_store.discard("t-multi")
        await outer_observer.repl_store.save(_ctx("t-multi"), b"stale-outer")
        assert not outer_observer.repl_store.has_state("t-multi")
        return marker

    async def _outer_handler():
        return await reused_observer.wrap_run(_ctx("t-multi"), handler=_multi_handler)

    assert await outer_observer.wrap_run(_ctx("t-multi"), handler=_outer_handler) is marker
