"""Deterministic lifecycle, teardown, reload, compaction, and read/fork writer tests."""

import asyncio
import gc
import weakref
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import BaseEvent, EventType
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session import runtime as runtime_mod
from py_agent.core.session.costs import SessionCosts

try:
    from py_agent.core.session import writers as writers_mod
except ImportError:
    writers_mod = None
from py_agent.plugins import PluginContext, PluginRegistry, PyPlugin
from py_agent.plugins.session import SessionExtension
from py_agent.protocol import (
    CompactionSummary,
    ConcurrentRunError,
    PanelSpec,
    PanelView,
    RunRequest,
)


def _wal_sidecars(db: Path) -> tuple[bool, bool]:
    return db.with_name(f"{db.name}-wal").exists(), db.with_name(f"{db.name}-shm").exists()


def _settings(workspace: Path, *, session_db: Path, no_plugins: bool = True) -> PySettings:
    workspace.mkdir(parents=True, exist_ok=True)
    return PySettings(
        workspace=workspace,
        session_db=session_db,
        no_plugins=no_plugins,
        enabled_plugins=(),
        reasoning_effort=False,
    )


def _echo_model(reply: str = "ok") -> FunctionModel:
    async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield reply

    return FunctionModel(stream_function=_stream)


def _gated_model(
    entered: asyncio.Event, release: asyncio.Event, reply: str = "ok"
) -> FunctionModel:
    async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        entered.set()
        await asyncio.wait_for(release.wait(), timeout=5)
        yield reply

    return FunctionModel(stream_function=_stream)


async def _drain_turn(runtime: LocalRuntime, thread_id: str, prompt: str = "hi") -> list[BaseEvent]:
    stream = runtime.run_stream(RunRequest(thread_id=thread_id, prompt=prompt))
    try:
        return [event async for event in stream]
    finally:
        if isinstance(stream, AsyncGenerator):
            await stream.aclose()


async def _expect_run_conflict(runtime: LocalRuntime, thread_id: str) -> None:
    with pytest.raises(ConcurrentRunError):
        await _drain_turn(runtime, thread_id, "blocked")


async def test_claim_spans_history_load_and_cost_settlement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    db = tmp_path / "span.db"
    entered_load, release_load = asyncio.Event(), asyncio.Event()
    entered_cost, release_cost = asyncio.Event(), asyncio.Event()
    real_load = runtime_mod.load_thread_history

    async def _gated_load(store, thread_id: str):
        if thread_id == "shared" and not entered_load.is_set():
            entered_load.set()
            await asyncio.wait_for(release_load.wait(), timeout=5)
        return await real_load(store, thread_id)

    monkeypatch.setattr(runtime_mod, "load_thread_history", _gated_load)
    rt_a = LocalRuntime(_settings(ws, session_db=db), model=_echo_model("a"))
    rt_b = LocalRuntime(_settings(ws, session_db=db), model=_echo_model("b"))
    real_refresh = SessionCosts.refresh

    async def _gated_refresh(
        self: SessionCosts, store, thread_id: str, *, turn_ended: bool = False
    ) -> float:
        if self is rt_a._costs and turn_ended and thread_id == "shared":
            entered_cost.set()
            await asyncio.wait_for(release_cost.wait(), timeout=5)
        return await real_refresh(self, store, thread_id, turn_ended=turn_ended)

    monkeypatch.setattr(SessionCosts, "refresh", _gated_refresh)
    async with rt_a, rt_b:
        task_a = asyncio.create_task(_drain_turn(rt_a, "shared", "first"))
        try:
            await asyncio.wait_for(entered_load.wait(), timeout=5)
            await _expect_run_conflict(rt_b, "shared")
            release_load.set()
            await asyncio.wait_for(entered_cost.wait(), timeout=5)
            assert "shared" not in rt_a._turns
            await _expect_run_conflict(rt_b, "shared")
        finally:
            release_load.set()
            release_cost.set()
            a_events = await asyncio.wait_for(task_a, timeout=5)
        assert a_events[-1].type == EventType.RUN_FINISHED
        assert (await _drain_turn(rt_b, "shared", "after"))[-1].type == EventType.RUN_FINISHED


async def test_claim_and_wal_release_after_aclose_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    db = tmp_path / "errors.db"
    rt_b = LocalRuntime(_settings(ws, session_db=db), model=_echo_model("next"))

    async def _multi(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield "one"
        yield "two"

    async def _fail(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield "partial"
        msg = "stream boom"
        raise RuntimeError(msg)

    async with rt_b:
        async with LocalRuntime(
            _settings(ws, session_db=db), model=FunctionModel(stream_function=_multi)
        ) as rt_early:
            gen = rt_early.run_stream(RunRequest(thread_id="early", prompt="hi"))
            assert isinstance(gen, AsyncGenerator)
            await anext(gen)
            await _expect_run_conflict(rt_b, "early")
            await gen.aclose()
        assert _wal_sidecars(db) == (False, False)
        assert (await _drain_turn(rt_b, "early"))[-1].type == EventType.RUN_FINISHED

        real_load = runtime_mod.load_thread_history

        async def _boom_load(store, thread_id: str):
            if thread_id == "load-err":
                msg = "history boom"
                raise RuntimeError(msg)
            return await real_load(store, thread_id)

        monkeypatch.setattr(runtime_mod, "load_thread_history", _boom_load)
        async with LocalRuntime(_settings(ws, session_db=db), model=_echo_model("a")) as rt_load:
            with pytest.raises(RuntimeError, match="history boom"):
                await _drain_turn(rt_load, "load-err")
        monkeypatch.setattr(runtime_mod, "load_thread_history", real_load)
        assert _wal_sidecars(db) == (False, False)
        assert (await _drain_turn(rt_b, "load-err"))[-1].type == EventType.RUN_FINISHED

        async with LocalRuntime(
            _settings(ws, session_db=db), model=FunctionModel(stream_function=_fail)
        ) as rt_err:
            assert (await _drain_turn(rt_err, "run-err"))[-1].type == EventType.RUN_ERROR
        assert _wal_sidecars(db) == (False, False)
        assert (await _drain_turn(rt_b, "run-err"))[-1].type == EventType.RUN_FINISHED


async def test_claim_and_wal_release_after_cancellations(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    db = tmp_path / "cancel.db"
    rt_b = LocalRuntime(_settings(ws, session_db=db), model=_echo_model("next"))
    async with rt_b:
        entered_tc, release_tc = asyncio.Event(), asyncio.Event()
        async with LocalRuntime(
            _settings(ws, session_db=db), model=_gated_model(entered_tc, release_tc)
        ) as rt_tc:
            task = asyncio.create_task(_drain_turn(rt_tc, "task-cancel"))
            await asyncio.wait_for(entered_tc.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert _wal_sidecars(db) == (False, False)
        assert (await _drain_turn(rt_b, "task-cancel"))[-1].type == EventType.RUN_FINISHED

        entered_rc, release_rc = asyncio.Event(), asyncio.Event()
        async with LocalRuntime(
            _settings(ws, session_db=db), model=_gated_model(entered_rc, release_rc)
        ) as rt_rc:
            task = asyncio.create_task(_drain_turn(rt_rc, "rt-cancel"))
            await asyncio.wait_for(entered_rc.wait(), timeout=5)
            assert rt_rc.cancel("rt-cancel") is True
            release_rc.set()
            await asyncio.wait_for(task, timeout=5)
        assert _wal_sidecars(db) == (False, False)
        assert (await _drain_turn(rt_b, "rt-cancel"))[-1].type == EventType.RUN_FINISHED


def test_dead_weakref_owner_recovered_and_pruned(tmp_path: Path) -> None:
    assert writers_mod is not None
    mod = writers_mod
    store_a, store_b = object(), object()
    ref_a = mod._StoreRef(store_a)
    assert ref_a == mod._StoreRef(store_a)
    assert ref_a != mod._StoreRef(store_b)
    assert ref_a != ("sqlite", tmp_path / "x.db")
    assert hash(ref_a) == hash(mod._StoreRef(store_a))

    db = str(tmp_path / "gc.db")
    live = mod.SessionWriters(store_a, db)
    assert live.busy("t1") is False

    def _plant_dead(thread_id: str):
        owner = mod.SessionWriters(store_a, db)
        key = (owner._key, thread_id)
        mod._ACTIVE[key] = mod._Claim(weakref.ref(owner))
        del owner
        gc.collect()
        return key

    key_busy = _plant_dead("dead-busy")
    assert mod._ACTIVE[key_busy].owner() is None
    assert live.busy("dead-busy") is False
    assert key_busy not in mod._ACTIVE

    key_claim = _plant_dead("dead-claim")
    with live.claim("dead-claim", run=True):
        assert live.busy("dead-claim") is True
    assert key_claim not in mod._ACTIVE

    key_reload = _plant_dead("dead-reload")
    with live.reload():
        assert key_reload not in mod._ACTIVE

    key_replaced = (live._key, "replaced")
    with live.claim("replaced"):
        replacement = mod._Claim(weakref.ref(live))
        mod._ACTIVE[key_replaced] = replacement
    assert mod._ACTIVE.pop(key_replaced) is replacement


async def test_turn_and_compaction_mutual_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    db = tmp_path / "ops-compact.db"
    entered_t, release_t = asyncio.Event(), asyncio.Event()
    rt_a = LocalRuntime(_settings(ws, session_db=db), model=_gated_model(entered_t, release_t))
    rt_b = LocalRuntime(_settings(ws, session_db=db), model=_echo_model("b"))

    async with rt_a, rt_b:
        assert (await _drain_turn(rt_b, "shared", "seed"))[-1].type == EventType.RUN_FINISHED
        task_t = asyncio.create_task(_drain_turn(rt_a, "shared", "hold"))
        try:
            await asyncio.wait_for(entered_t.wait(), timeout=5)
            with pytest.raises(ConcurrentRunError, match="busy"):
                await rt_b.compact_session("shared")
            with pytest.raises(ConcurrentRunError, match="busy"):
                await rt_b.catalog.delete_session("shared")
        finally:
            release_t.set()
            await asyncio.wait_for(task_t, timeout=5)

        entered_c, release_c = asyncio.Event(), asyncio.Event()

        async def _gated_compact(*_args, **_kwargs) -> CompactionSummary:
            entered_c.set()
            await asyncio.wait_for(release_c.wait(), timeout=5)
            return CompactionSummary(
                thread_id="shared",
                messages_before=2,
                messages_after=2,
                cleared_tool_returns=0,
                compacted=False,
            )

        monkeypatch.setattr(runtime_mod, "compact_thread_history", _gated_compact)
        task_c = asyncio.create_task(rt_a.compact_session("shared"))
        try:
            await asyncio.wait_for(entered_c.wait(), timeout=5)
            await _expect_run_conflict(rt_b, "shared")
            with pytest.raises(ConcurrentRunError, match="busy"):
                await rt_b.compact_session("shared")
            with pytest.raises(ConcurrentRunError, match="busy"):
                await rt_b.catalog.delete_session("shared")
        finally:
            release_c.set()
            await asyncio.wait_for(task_c, timeout=5)


async def test_delete_mutual_exclusion_and_thread_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    db = tmp_path / "ops-delete.db"
    rt_a = LocalRuntime(
        _settings(ws, session_db=db, no_plugins=False),
        plugins=PluginRegistry([_ProbePlugin([])]),
        model=_echo_model("a"),
    )
    rt_b = LocalRuntime(_settings(ws, session_db=db), model=_echo_model("b"))

    async with rt_a, rt_b:
        assert (await _drain_turn(rt_a, "shared", "seed"))[-1].type == EventType.RUN_FINISHED
        entered_d, release_d = asyncio.Event(), asyncio.Event()
        real_delete = runtime_mod.delete_thread

        async def _gated_delete(store, thread_id: str) -> bool:
            entered_d.set()
            await asyncio.wait_for(release_d.wait(), timeout=5)
            return await real_delete(store, thread_id)

        monkeypatch.setattr(runtime_mod, "delete_thread", _gated_delete)
        task_d = asyncio.create_task(rt_a.catalog.delete_session("shared"))
        try:
            await asyncio.wait_for(entered_d.wait(), timeout=5)
            await _expect_run_conflict(rt_b, "shared")
            with pytest.raises(ConcurrentRunError, match="busy"):
                await rt_b.compact_session("shared")
        finally:
            release_d.set()
            assert await asyncio.wait_for(task_d, timeout=5) is True
        assert await rt_b.catalog.delete_session("missing-thread") is False
        assert (await _drain_turn(rt_b, "shared", "reused"))[-1].type == EventType.RUN_FINISHED


async def test_reload_blocks_own_runs_and_allows_peer_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    db = tmp_path / "reload-peer.db"
    entered_t, release_t = asyncio.Event(), asyncio.Event()
    rt_a = LocalRuntime(_settings(ws, session_db=db), model=_gated_model(entered_t, release_t))
    rt_b = LocalRuntime(_settings(ws, session_db=db), model=_echo_model("b"))

    async with rt_a, rt_b:
        task_a = asyncio.create_task(_drain_turn(rt_a, "shared", "hold"))
        try:
            await asyncio.wait_for(entered_t.wait(), timeout=5)
            with pytest.raises(ConcurrentRunError, match="Cannot reload"):
                await rt_a.catalog.reload()
            assert (await rt_b.catalog.reload()).model
        finally:
            release_t.set()
            await asyncio.wait_for(task_a, timeout=5)

        entered_r, release_r = asyncio.Event(), asyncio.Event()
        real_list = rt_b.catalog.list_models

        async def _gated_list():
            entered_r.set()
            await asyncio.wait_for(release_r.wait(), timeout=5)
            return await real_list()

        monkeypatch.setattr(rt_b.catalog, "list_models", _gated_list)
        task_r = asyncio.create_task(rt_b.catalog.reload())
        try:
            await asyncio.wait_for(entered_r.wait(), timeout=5)
            await _expect_run_conflict(rt_b, "shared")
            with pytest.raises(ConcurrentRunError, match="reloading"):
                await rt_b.compact_session("shared")
            with pytest.raises(ConcurrentRunError, match="Cannot reload"):
                await rt_b.catalog.reload()
        finally:
            release_r.set()
            await asyncio.wait_for(task_r, timeout=5)


async def test_reload_failure_recovers_and_preserves_store_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    db = tmp_path / "reload-recover.db"
    rt_b = LocalRuntime(_settings(ws, session_db=db), model=_echo_model("b"))
    assert (await rt_b.catalog.reload()).model

    async with rt_b:
        real_rebuild = runtime_mod.rebuild_settings_and_plugins

        def _broken(*_args, **_kwargs):
            msg = "broken config"
            raise ValueError(msg)

        monkeypatch.setattr(runtime_mod, "rebuild_settings_and_plugins", _broken)
        with pytest.raises(ValueError, match="broken config"):
            await rt_b.catalog.reload()
        monkeypatch.setattr(runtime_mod, "rebuild_settings_and_plugins", real_rebuild)

        await rt_b.catalog.reload()
        entered_after, release_after = asyncio.Event(), asyncio.Event()
        async with LocalRuntime(
            _settings(ws, session_db=db), model=_gated_model(entered_after, release_after)
        ) as rt_a2:
            task_a2 = asyncio.create_task(_drain_turn(rt_a2, "shared", "hold"))
            try:
                await asyncio.wait_for(entered_after.wait(), timeout=5)
                await _expect_run_conflict(rt_b, "shared")
            finally:
                release_after.set()
                await asyncio.wait_for(task_a2, timeout=5)


class _ProbeExtension(SessionExtension):
    def __init__(self, seen_current: list[bool]) -> None:
        self._seen_current = seen_current

    async def fork_session(
        self, source: str, target: str, messages: list[ModelMessage], *, current: bool
    ) -> None:
        _ = source, target, messages
        self._seen_current.append(current)


class _ProbePlugin(PyPlugin):
    name = "probe"
    description = "Probe panel and fork extension."
    panel = PanelSpec(command="probe", description="Probe panel.", live_commands=False)

    def __init__(self, seen_current: list[bool]) -> None:
        self._seen_current = seen_current

    def session_extension(self, ctx: PluginContext) -> SessionExtension:
        _ = ctx
        return _ProbeExtension(self._seen_current)

    async def session_panel(self, ctx: PluginContext, thread_id: str, argument: str) -> PanelView:
        _ = ctx
        return PanelView(text=f"{thread_id}:{argument or 'view'}")


async def test_snapshot_fork_and_panel_while_other_runtime_owns_thread(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    db = tmp_path / "readers.db"
    seen_current: list[bool] = []
    entered, release = asyncio.Event(), asyncio.Event()
    rt_a = LocalRuntime(_settings(ws, session_db=db), model=_gated_model(entered, release))
    rt_b = LocalRuntime(
        _settings(ws, session_db=db, no_plugins=False),
        plugins=PluginRegistry([_ProbePlugin(seen_current)]),
        model=_echo_model("seed-b"),
    )

    async with rt_a, rt_b:
        assert (await _drain_turn(rt_b, "shared", "seed"))[-1].type == EventType.RUN_FINISHED
        task_a = asyncio.create_task(_drain_turn(rt_a, "shared", "active"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            snapshot = await rt_b.load_messages_snapshot("shared")
            assert len(snapshot.messages) >= 2
            assert rt_b.session_info("shared").session_cost_usd is not None
            await rt_b.fork_session("shared")
            assert seen_current == [False]
            assert (await rt_b.catalog.session_panel("probe", "shared")).text == "shared:view"
            with pytest.raises(ConcurrentRunError, match="Wait for this turn to finish"):
                await rt_b.catalog.session_panel("probe", "shared", "mutate")
        finally:
            release.set()
            await asyncio.wait_for(task_a, timeout=5)
        await rt_b.fork_session("shared")
        assert seen_current == [False, True]
        mutated = await rt_b.catalog.session_panel("probe", "shared", "mutate")
        assert mutated.text == "shared:mutate"
