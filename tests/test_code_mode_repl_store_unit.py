"""Unit tests for InMemoryCodeModeReplStore, build_code_mode wiring, and ReplSessionTracker."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic_ai import RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.sub_agents import DelegationTasks

from py_agent.config import PySettings
from py_agent.core.agent.tools import (
    InMemoryCodeModeReplStore,
    ObserveTools,
    build_code_mode,
)
from py_agent.core.session.repl_lifecycle import ReplSessionTracker
from py_agent.core.session.writer_memory import MemoryWriterCoordinator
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
    assert store.discard("thread-a")
    for dropped in ("thread-a", "thread-a\x00child:child-1", "leaf-task"):
        assert not store.has_state(dropped)
    for kept in ("child-1", "orphan-task", "cycle-a", "unknown-task"):
        assert store.has_state(kept)

    assert store.discard("thread-b")
    assert not store.has_state("orphan-task")
    assert store.discard("thread-c")
    assert not store.has_state("cycle-a")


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
