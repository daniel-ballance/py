"""Focused tests for scoped idle SQLite WAL anchoring during active LocalRuntime turns."""

import asyncio
import sqlite3
import threading
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import closing
from functools import partial
from pathlib import Path

import pytest
from ag_ui.core import EventType
from pydantic_ai.messages import ModelMessage, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.step_persistence import InMemoryStepStore, SqliteStepStore

from py_agent._shims.pydantic_ai_harness import sqlite_step_wal as wal_mod
from py_agent._shims.pydantic_ai_harness.sqlite_step_wal import SessionWalAnchor
from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.protocol import RunRequest


def _connection(anchor: SessionWalAnchor) -> sqlite3.Connection | None:
    return anchor._opening.result() if anchor._opening is not None else None


def _wal_sidecars(db: Path) -> tuple[bool, bool]:
    return (
        db.with_name(f"{db.name}-wal").exists(),
        db.with_name(f"{db.name}-shm").exists(),
    )


def _settings(workspace: Path, *, session_db: Path | None = None) -> PySettings:
    return PySettings(
        workspace=workspace,
        session_db=session_db,
        enabled_plugins=(),
        reasoning_effort=False,
        project_trusted=True,
    )


def _echo_model(reply: str = "ok") -> FunctionModel:
    async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield reply

    return FunctionModel(stream_function=_stream)


async def _collect_turn(runtime: LocalRuntime, thread_id: str = "t1", prompt: str = "hi") -> None:
    events = [ev async for ev in runtime.run_stream(RunRequest(thread_id=thread_id, prompt=prompt))]
    assert events[-1].type == EventType.RUN_FINISHED


async def test_startup_is_lazy_and_active_turn_holds_unpinned_wal_until_end(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path / "work")
    db = settings.resolved_session_db
    observed: dict[str, object] = {}

    async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        conn = _connection(runtime._bindings.wal)
        observed["open_during_turn"] = conn is not None
        observed["in_transaction"] = conn.in_transaction if conn is not None else None
        observed["wal_exists_during_turn"] = db.with_name(f"{db.name}-wal").exists()
        with closing(sqlite3.connect(db, isolation_level=None, timeout=5)) as external:
            observed["checkpoint_result"] = external.execute(
                "PRAGMA wal_checkpoint(TRUNCATE)"
            ).fetchone()
            observed["journal_mode"] = external.execute("PRAGMA journal_mode").fetchone()
        yield "done"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_stream)) as runtime:
        assert not db.exists()
        assert _connection(runtime._bindings.wal) is None
        await _collect_turn(runtime)
        assert _connection(runtime._bindings.wal) is None
        assert _wal_sidecars(db) == (False, False)

    assert observed == {
        "open_during_turn": True,
        "in_transaction": False,
        "wal_exists_during_turn": True,
        "checkpoint_result": (0, 0, 0),
        "journal_mode": ("wal",),
    }


async def test_anchor_skips_non_wal_corrupt_and_missing_db(tmp_path: Path) -> None:
    missing = tmp_path / "missing.db"
    for candidate in (missing, tmp_path / "corrupt.db"):
        if candidate.name == "corrupt.db":
            candidate.write_bytes(b"not sqlite")
        anchor = SessionWalAnchor(candidate)
        async with anchor.hold():
            assert _connection(anchor) is None
    assert not missing.exists()

    delete_db = tmp_path / "delete.db"
    with closing(sqlite3.connect(delete_db, isolation_level=None)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("CREATE TABLE probe (n INTEGER)")
    delete_anchor = SessionWalAnchor(delete_db)
    async with delete_anchor.hold():
        assert _connection(delete_anchor) is None
    with closing(sqlite3.connect(delete_db, isolation_level=None)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("delete",)


async def test_custom_tricky_path_and_legacy_adoption_preserve_behavior(tmp_path: Path) -> None:
    custom = tmp_path / "dir with space #1 ?q %20" / "sessions #?.db"
    custom_settings = _settings(tmp_path / "w1", session_db=custom)
    runtime = LocalRuntime(custom_settings, model=_echo_model("custom"))
    assert not custom.exists()
    await _collect_turn(runtime)
    assert custom.is_file()
    assert _connection(runtime._bindings.wal) is None
    assert _wal_sidecars(custom) == (False, False)

    legacy_ws = tmp_path / "legacy-ws"
    legacy_db = legacy_ws / ".py" / "sessions.db"
    await _collect_turn(
        LocalRuntime(_settings(legacy_ws, session_db=legacy_db), model=_echo_model("old")),
        thread_id="old-thread",
    )
    before = legacy_db.read_bytes()
    adopted_settings = _settings(legacy_ws)
    async with LocalRuntime(adopted_settings, model=_echo_model("new")) as adopted_rt:
        await _collect_turn(adopted_rt, thread_id="new-thread")
        assert _connection(adopted_rt._bindings.wal) is None
    assert legacy_db.read_bytes() == before
    assert _wal_sidecars(adopted_settings.resolved_session_db) == (False, False)


async def test_supplied_step_stores_are_not_anchored(tmp_path: Path) -> None:
    workspace = tmp_path / "work"
    workspace.mkdir()
    settings = _settings(workspace)
    in_memory = InMemoryStepStore()
    async with LocalRuntime(settings, model=_echo_model(), step_store=in_memory) as rt_mem:
        await _collect_turn(rt_mem)
        assert rt_mem._bindings.wal._database is None
        assert not settings.resolved_session_db.exists()

    custom_db = tmp_path / "caller-owned.db"
    caller_store = SqliteStepStore(database=custom_db)
    async with LocalRuntime(settings, model=_echo_model(), step_store=caller_store) as rt_sql:
        await _collect_turn(rt_sql)
        assert rt_sql._bindings.wal._database is None
        assert not settings.resolved_session_db.exists()


async def test_store_errors_are_not_suppressed_and_anchor_open_errors_do_not_break_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database")
    corrupt_settings = _settings(tmp_path / "w1", session_db=corrupt_db)
    async with LocalRuntime(corrupt_settings, model=_echo_model()) as rt:
        with pytest.raises(sqlite3.DatabaseError):
            await _collect_turn(rt)
        assert _connection(rt._bindings.wal) is None

    def _boom(_path: Path) -> sqlite3.Connection | None:
        return None

    monkeypatch.setattr(wal_mod, "_open_anchor", _boom)
    ok_settings = _settings(tmp_path / "w2")
    async with LocalRuntime(ok_settings, model=_echo_model("still-works")) as rt_ok:
        await _collect_turn(rt_ok)
        assert _connection(rt_ok._bindings.wal) is None
        assert _wal_sidecars(ok_settings.resolved_session_db) == (False, False)


async def test_concurrent_turns_share_anchor_and_concurrent_runtimes_coexist(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path / "work")
    db = settings.resolved_session_db
    both_entered = asyncio.Event()
    gates = {"a": asyncio.Event(), "b": asyncio.Event()}
    seen_conns: list[int] = []

    async def _stream(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        conn = _connection(rt._bindings.wal)
        assert conn is not None
        seen_conns.append(id(conn))
        if len(seen_conns) == 2:
            both_entered.set()
        last_part = messages[-1].parts[-1]
        assert isinstance(last_part, UserPromptPart)
        tag = str(last_part.content)
        await gates[tag].wait()
        yield f"reply-{tag}"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_stream)) as rt:
        catalog = asyncio.create_task(rt.list_sessions())
        task_a = asyncio.create_task(_collect_turn(rt, thread_id="a", prompt="a"))
        task_b = asyncio.create_task(_collect_turn(rt, thread_id="b", prompt="b"))
        await catalog
        await asyncio.wait_for(both_entered.wait(), timeout=8)
        assert seen_conns[0] == seen_conns[1]
        gates["a"].set()
        await task_a
        assert _connection(rt._bindings.wal) is not None
        gates["b"].set()
        await task_b
        assert _connection(rt._bindings.wal) is None
        assert _wal_sidecars(db) == (False, False)

    async with (
        LocalRuntime(settings, model=_echo_model("r1")) as rt1,
        LocalRuntime(settings, model=_echo_model("r2")) as rt2,
    ):
        await asyncio.gather(
            _collect_turn(rt1, thread_id="ext-1"),
            _collect_turn(rt2, thread_id="ext-2"),
        )
    assert _wal_sidecars(db) == (False, False)


async def test_cleanup_on_error_and_early_generator_close(tmp_path: Path) -> None:
    settings = _settings(tmp_path / "work")
    db = settings.resolved_session_db

    async def _fail(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield "partial"
        msg = "boom"
        raise RuntimeError(msg)

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_fail)) as rt_err:
        events = [ev async for ev in rt_err.run_stream(RunRequest(thread_id="err", prompt="hi"))]
        assert events[-1].type == EventType.RUN_ERROR
        assert _connection(rt_err._bindings.wal) is None
        assert _wal_sidecars(db) == (False, False)

    async def _multi(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield "one"
        yield "two"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_multi)) as rt_close:
        gen = rt_close.run_stream(RunRequest(thread_id="early", prompt="hi"))
        assert isinstance(gen, AsyncGenerator)
        await anext(gen)
        assert _connection(rt_close._bindings.wal) is not None
        await gen.aclose()
        assert _connection(rt_close._bindings.wal) is None
        assert _wal_sidecars(db) == (False, False)


async def test_cleanup_on_cancellation_reload_and_shutdown(tmp_path: Path) -> None:
    settings = _settings(tmp_path / "work")
    db = settings.resolved_session_db
    started = asyncio.Event()
    gate = asyncio.Event()

    async def _blocked(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await gate.wait()
        yield "ok"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_blocked)) as rt_cancel:
        task = asyncio.create_task(_collect_turn(rt_cancel, thread_id="cancel"))
        await started.wait()
        assert _connection(rt_cancel._bindings.wal) is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert _connection(rt_cancel._bindings.wal) is None
        assert _wal_sidecars(db) == (False, False)
        await rt_cancel.catalog.reload()
        assert _connection(rt_cancel._bindings.wal) is None
        gate.set()
        await _collect_turn(rt_cancel, thread_id="after-reload")
        assert _connection(rt_cancel._bindings.wal) is None
        assert _wal_sidecars(db) == (False, False)

    async def _multi(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield "one"
        yield "two"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_multi)) as rt_drop:
        abandoned = rt_drop.run_stream(RunRequest(thread_id="abandoned", prompt="hi"))
        assert isinstance(abandoned, AsyncGenerator)
        await anext(abandoned)
        assert _connection(rt_drop._bindings.wal) is not None
    assert _connection(rt_drop._bindings.wal) is None
    assert _wal_sidecars(db) == (False, False)
    await abandoned.aclose()


async def test_anchor_open_and_close_run_off_event_loop_and_cancel_mid_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "threaded.db"
    with closing(sqlite3.connect(db, isolation_level=None)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE t (n INTEGER)")

    loop_tid = threading.get_ident()
    open_tids: list[int] = []
    close_tids: list[int] = []
    real_open = wal_mod._open_anchor

    def _trace_open(path: Path) -> sqlite3.Connection | None:
        open_tids.append(threading.get_ident())
        return real_open(path)

    class TracedConnection(sqlite3.Connection):
        def close(self) -> None:
            close_tids.append(threading.get_ident())
            super().close()

    monkeypatch.setattr(wal_mod, "_open_anchor", _trace_open)
    monkeypatch.setattr(sqlite3, "connect", partial(sqlite3.connect, factory=TracedConnection))

    anchor = SessionWalAnchor(db)
    async with anchor.hold():
        assert _connection(anchor) is not None
    assert _connection(anchor) is None
    assert open_tids
    assert all(tid != loop_tid for tid in open_tids)
    assert close_tids
    assert all(tid != loop_tid for tid in close_tids)
    assert _wal_sidecars(db) == (False, False)

    # Cancel while _open_anchor is mid-flight in worker thread: must close connection cleanly
    entered = threading.Event()
    proceed = threading.Event()

    def _slow_open(path: Path) -> sqlite3.Connection | None:
        conn = real_open(path)
        entered.set()
        proceed.wait(timeout=5)
        return conn

    monkeypatch.setattr(wal_mod, "_open_anchor", _slow_open)
    slow_anchor = SessionWalAnchor(db)

    async def _try_activate() -> None:
        async with slow_anchor.hold():
            pytest.fail("The cancelled caller entered the scope")

    task = asyncio.create_task(_try_activate())
    assert await asyncio.to_thread(entered.wait, 5)
    task.cancel()
    proceed.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await slow_anchor.aclose()
    assert _connection(slow_anchor) is None
    assert _wal_sidecars(db) == (False, False)
