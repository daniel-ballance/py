"""Tests for cross-process session writer ownership, WAL safety, and stale-writer fencing."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import sys
from collections.abc import AsyncIterator
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from ag_ui.core import EventType
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.planning import PlanItem, SqlitePlanStore, TaskStatus
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    StepEvent,
    ToolEffectRecord,
)
from pydantic_ai_harness.work_log import WorkLogRecord

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session.costs import SessionCosts
from py_agent.core.session.guarded_store import FencedSqliteStepStore, GuardedStepStore
from py_agent.core.session.interrupted import PartialTurn
from py_agent.core.session.previews import index_steer
from py_agent.core.session.writer_memory import MemoryWriterCoordinator
from py_agent.core.session.writer_sqlite import SqliteWriterCoordinator, _retry_busy
from py_agent.core.session.writer_sqlite_ops import _as_int, _parse_timestamp
from py_agent.core.session.writers import (
    WriterOwner,
    build_lease,
    is_owner_live,
    register_live_claim,
    unregister_live_claim,
)
from py_agent.plugins.builtin.plan_store import FencedPlanStore, read_plan_items_if_exists
from py_agent.plugins.builtin.recall_store import SqliteWorkLog
from py_agent.plugins.session_write import bind_write_permit
from py_agent.protocol import ConcurrentRunError, RunRequest, SessionCheckpoints

_HOLDER_SCRIPT = """
import asyncio, os, sys
from pathlib import Path
from pydantic_ai.models.function import FunctionModel
from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.protocol import RunRequest

async def main():
    workspace, db = Path(sys.argv[1]), Path(sys.argv[2])
    thread, ready_file, release_file = sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5])

    async def stream(_messages, _info):
        ready_file.write_text(str(os.getpid()))
        while not release_file.exists():
            await asyncio.sleep(0.02)
        yield "holder-done"

    settings = PySettings(
        workspace=workspace, session_db=db, enabled_plugins=("plan",), reasoning_effort=False
    )
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as rt:
        async for _ in rt.run_stream(RunRequest(thread_id=thread, prompt="hold")):
            pass

asyncio.run(main())
"""


def _settings(
    workspace: Path,
    *,
    session_db: Path | None = None,
    plugins: tuple[str, ...] = ("plan", "recall"),
) -> PySettings:
    return PySettings(
        workspace=workspace,
        session_db=session_db,
        enabled_plugins=plugins,
        reasoning_effort=False,
    )


def _echo_model(reply: str = "ok") -> FunctionModel:
    async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield reply

    return FunctionModel(stream_function=_stream)


def _sidecar_exists(path: Path) -> bool:
    return path.exists()


def _write_corrupt(path: Path) -> None:
    path.write_bytes(b"not sqlite")


async def _collect_turn(runtime: LocalRuntime, thread_id: str, prompt: str = "hi") -> None:
    events = [ev async for ev in runtime.run_stream(RunRequest(thread_id=thread_id, prompt=prompt))]
    assert events[-1].type == EventType.RUN_FINISHED


async def test_lazy_creation_and_rollback_journal_wal_coexistence(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    settings = _settings(work, plugins=())
    db = settings.resolved_session_db
    writers_db = Path(f"{db.resolve()}.writers")
    started, release = asyncio.Event(), asyncio.Event()

    async def _blocked(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await release.wait()
        yield "finished"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_blocked)) as rt:
        assert not _sidecar_exists(db)
        assert not _sidecar_exists(writers_db)
        assert await rt.list_sessions() == []
        assert (await rt.load_messages_snapshot("t1")).messages == []
        assert isinstance(rt.catalog, SessionCheckpoints)
        assert await rt.catalog.latest_checkpoint("t1") is None
        assert not _sidecar_exists(db)
        assert not _sidecar_exists(writers_db)

        task = asyncio.create_task(_collect_turn(rt, "t1", "first"))
        await started.wait()
        assert _sidecar_exists(writers_db)
        assert not _sidecar_exists(Path(f"{writers_db}-wal"))
        assert not _sidecar_exists(Path(f"{writers_db}-shm"))

        with closing(sqlite3.connect(writers_db, autocommit=True)) as wconn:
            assert wconn.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        with closing(sqlite3.connect(db, isolation_level=None, timeout=5)) as ext:
            ext.execute("CREATE TABLE IF NOT EXISTS external_probe (n INTEGER)")
            ext.execute("INSERT INTO external_probe VALUES (42)")
            assert ext.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0

        release.set()
        await task

    for sidecar in (f"{db}-wal", f"{db}-shm", f"{writers_db}-wal", f"{writers_db}-shm"):
        assert not _sidecar_exists(Path(sidecar))


async def test_cross_process_busy_exclusion_and_rename_allowed(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    db = tmp_path / "sessions.db"
    settings = _settings(workspace, session_db=db, plugins=("plan",))

    async with LocalRuntime(settings, model=_echo_model("seed")) as rt:
        await _collect_turn(rt, "shared", "initial")

    ready, release = tmp_path / "ready", tmp_path / "release"
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _HOLDER_SCRIPT,
        str(workspace),
        str(db),
        "shared",
        str(ready),
        str(release),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        for _ in range(200):
            if _sidecar_exists(ready):
                break
            await asyncio.sleep(0.02)
        assert _sidecar_exists(ready)

        async with LocalRuntime(settings, model=_echo_model("competing")) as other:
            with pytest.raises(ConcurrentRunError, match="busy"):
                async for _ in other.run_stream(RunRequest(thread_id="shared", prompt="collide")):
                    pass
            with pytest.raises(ConcurrentRunError, match="busy"):
                await other.compact_session("shared")
            with pytest.raises(ConcurrentRunError, match="busy"):
                await other.catalog.delete_session("shared")
            with pytest.raises(ConcurrentRunError, match="busy"):
                await other.catalog.session_panel("plan", "shared", "clear")
            renamed = await other.catalog.rename_session("shared", "Still Renameable")
            assert renamed.label == "Still Renameable"
            assert await other.catalog.latest_checkpoint("shared") is not None
            await other.load_messages_snapshot("shared")
    finally:
        release.write_text("go")
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=15)
        assert proc.returncode == 0, stderr.decode()

    async with LocalRuntime(settings, model=_echo_model("after")) as after_rt:
        await _collect_turn(after_rt, "shared", "next")


async def test_supplied_store_uses_memory_coordinator_without_touching_disk(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws, plugins=())
    shared_store = InMemoryStepStore()
    started, release = asyncio.Event(), asyncio.Event()

    async def _blocked(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await release.wait()
        yield "done"

    async with (
        LocalRuntime(
            settings, model=FunctionModel(stream_function=_blocked), step_store=shared_store
        ) as rt1,
        LocalRuntime(settings, model=_echo_model("rt2"), step_store=shared_store) as rt2,
    ):
        task = asyncio.create_task(_collect_turn(rt1, "mem-t", "first"))
        await started.wait()
        with pytest.raises(ConcurrentRunError, match="busy"):
            async for _ in rt2.run_stream(RunRequest(thread_id="mem-t", prompt="second")):
                pass
        with pytest.raises(ConcurrentRunError, match="busy"):
            await rt2.compact_session("mem-t")
        release.set()
        await task
        assert [s.thread_id for s in await rt2.list_sessions()] == ["mem-t"]
        await _collect_turn(rt2, "mem-t", "after")

    assert not _sidecar_exists(settings.resolved_session_db)
    assert not _sidecar_exists(Path(f"{settings.resolved_session_db.resolve()}.writers"))


async def _assert_fenced_cycle(
    active_coord: SqliteWriterCoordinator | MemoryWriterCoordinator,
    store: FencedSqliteStepStore | GuardedStepStore,
    run_rec: RunRecord,
    snap: ContinuableSnapshot,
) -> None:
    event = StepEvent(run_id="r1", kind="run_started", step_index=0, conversation_id="t1")
    effect = ToolEffectRecord(tool_call_id="c1", tool_name="t", run_id="r1", status="started")
    first = await active_coord.claim("t1", instance_id="inst1", kind="turn")
    other = await active_coord.claim("t2", instance_id="inst1", kind="turn")
    with bind_write_permit(other.permit), pytest.raises(ConcurrentRunError):
        await store.register_run(run_rec)
    with bind_write_permit(first.permit):
        await store.register_run(run_rec)
        await store.append_event(event)
        await store.save_snapshot(snap)
        await store.record_tool_effect(effect)
        assert first.permit.last_recorded_run_id == "r1"
    assert await store.get_run(run_id="r1") is not None
    assert len(await store.list_runs(conversation_id="t1")) == 1
    assert len(await store.list_events(run_id="r1")) == 1
    assert await store.latest_snapshot(run_id="r1") is not None
    assert len(await store.list_snapshots(run_id="r1")) == 1
    assert await store.get_tool_effect(run_id="r1", tool_call_id="c1") is not None
    assert len(await store.list_unresolved_tool_effects(run_id="r1")) == 1
    first.permit.drop_handle()
    second = await active_coord.claim("t1", instance_id="inst2", kind="turn")
    await active_coord.mark_pending_recovery(second.permit, kind="turn")
    with bind_write_permit(first.permit):
        for call in (
            store.register_run(RunRecord(run_id="r-stale", conversation_id="t1")),
            store.append_event(event),
            store.save_snapshot(snap),
            store.record_tool_effect(effect),
            index_steer(store, "t1", "late steer", run_id="r1"),
            PartialTurn(chunks=["stale"]).save(store, "t1", "p", run_id="r1"),
        ):
            with pytest.raises(ConcurrentRunError):
                await call
    with pytest.raises(ConcurrentRunError):
        await active_coord.mark_pending_recovery(first.permit, kind="turn")
    with pytest.raises(ConcurrentRunError):
        await active_coord.clear_pending_recovery(first.permit)
    assert await active_coord.release(first.permit, clear_pending=True) is False
    assert await active_coord.has_pending_recovery("t1") is True
    assert await active_coord.release(second.permit, clear_pending=True) is True
    assert await active_coord.release(other.permit, clear_pending=True) is True


async def test_fenced_stores_fail_closed_and_block_stale_writers(tmp_path: Path) -> None:
    db = tmp_path / "sessions.db"
    coord = SqliteWriterCoordinator(db)
    fenced_sql = FencedSqliteStepStore(database=db)
    mem_inner = InMemoryStepStore()
    mem_coord = MemoryWriterCoordinator.for_store(mem_inner)
    guarded_mem = GuardedStepStore(mem_inner)

    run_rec = RunRecord(run_id="r1", conversation_id="t1", agent_name="py")
    snap = ContinuableSnapshot(
        run_id="r1",
        step_index=0,
        messages=[ModelRequest(parts=[UserPromptPart("hi")])],
        conversation_id="t1",
        agent_name="py",
        state="complete",
    )
    event = StepEvent(run_id="r1", kind="run_started", step_index=0, conversation_id="t1")
    effect = ToolEffectRecord(tool_call_id="c1", tool_name="t", run_id="r1", status="started")
    titles_rec = RunRecord(
        run_id="py-titles-1", metadata={"kind": "session_titles", "preview/r1": "hi"}
    )

    for store in (fenced_sql, guarded_mem):
        for op in (
            store.register_run(run_rec),
            store.append_event(event),
            store.save_snapshot(snap),
            store.record_tool_effect(effect),
        ):
            with pytest.raises(ConcurrentRunError):
                await op
        await store.register_run(titles_rec)

    await _assert_fenced_cycle(coord, fenced_sql, run_rec, snap)
    await _assert_fenced_cycle(mem_coord, guarded_mem, run_rec, snap)

    class _MinimalStore(InMemoryStepStore):
        list_snapshots = None  # type: ignore[assignment]

    with pytest.raises(AttributeError):
        await GuardedStepStore(_MinimalStore()).list_snapshots(run_id="r1")


async def test_plan_store_cost_ledger_and_work_log_fencing_and_unfenced_append(
    tmp_path: Path,
) -> None:
    db, plan_db = tmp_path / "sessions.db", tmp_path / "plans.db"
    coord = SqliteWriterCoordinator(db)
    fenced_sql = FencedSqliteStepStore(database=db)
    work_log = SqliteWorkLog(db)

    assert await read_plan_items_if_exists(plan_db, "t1") == []
    assert not _sidecar_exists(plan_db)

    first = await coord.claim("t1", instance_id="i1", kind="turn")
    plan = FencedPlanStore(SqlitePlanStore(str(plan_db), session="t1"), "t1")

    with bind_write_permit(first.permit):
        await plan.set_items([PlanItem(id="p1", content="Step 1", status=TaskStatus.pending)])
        assert (await plan.add_item(PlanItem(id="p2", content="Step 2"))).id == "p2"
        assert (await plan.get_item("p2")) is not None
        updated = await plan.update_item("p2", status=TaskStatus.completed)
        assert updated is not None
        assert updated.status == TaskStatus.completed
        assert await plan.remove_item("p2") is True
        assert len(await plan.get_items()) == 1

        msg_resp = ModelResponse(
            parts=[TextPart("ok")],
            usage=RequestUsage(input_tokens=500, output_tokens=50),
            model_name="claude-opus-5-5",
            provider_name="anthropic",
            timestamp=datetime(2026, 12, 1, 12, 0, tzinfo=UTC),
            provider_response_id="resp-1",
        )
        await fenced_sql.register_run(RunRecord(run_id="r1", conversation_id="t1"))
        await fenced_sql.save_snapshot(
            ContinuableSnapshot(
                run_id="r1",
                step_index=0,
                messages=[ModelRequest(parts=[UserPromptPart("hi")]), msg_resp],
                conversation_id="t1",
                state="complete",
            )
        )

    other = await coord.claim("t2", instance_id="i1", kind="turn")
    with bind_write_permit(other.permit), pytest.raises(ConcurrentRunError):
        await plan.set_items([])

    first.permit.drop_handle()
    second = await coord.claim("t1", instance_id="i2", kind="turn")
    costs = SessionCosts(db)
    with bind_write_permit(first.permit):
        for op in (
            plan.set_items([]),
            plan.add_item(PlanItem(id="p3", content="Stale")),
            plan.update_item("p1", status=TaskStatus.completed),
            plan.remove_item("p1"),
            work_log.discard("t1"),
        ):
            with pytest.raises(ConcurrentRunError):
                await op
        assert await costs.refresh(fenced_sql, "t1", turn_ended=True) == 0.0
        assert costs.get("t1") is None

    with bind_write_permit(other.permit), pytest.raises(ConcurrentRunError):
        await work_log.inherit("t1", "t1", set())

    assert await coord.release(second.permit) is True
    assert await coord.release(other.permit) is True
    rec: WorkLogRecord = {
        "key": "bg-1",
        "run_id": "r-bg",
        "tool_call_id": "call-bg",
        "parent_tool_call_id": None,
        "tool_name": "read_file",
        "args": '{"path": "a.txt"}',
        "step": 1,
        "context": 0,
        "kind": "tool",
        "outcome": "success",
        "content": "hello",
        "chars": 5,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    assert await work_log.append("t1", rec) == 1


async def test_nested_gate_busy_retry_and_corrupt_db(tmp_path: Path) -> None:
    db = tmp_path / "sessions.db"
    coord = SqliteWriterCoordinator(db)
    assert coord.path == Path(f"{db.resolve()}.writers")

    mem_coord = MemoryWriterCoordinator.for_store(object())
    c1 = await coord.claim("nested", instance_id="i1", kind="turn")
    with pytest.raises(RuntimeError, match="Nested"):
        await c1.permit.commit(lambda: c1.permit.commit(lambda: asyncio.sleep(0)))
    await coord.release(c1.permit)

    m1 = await mem_coord.claim("nested", instance_id="i1", kind="turn")
    with pytest.raises(RuntimeError, match="Nested"):
        await m1.permit.commit(lambda: m1.permit.commit(lambda: asyncio.sleep(0)))
    await mem_coord.release(m1.permit)

    attempts = 0

    def _flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            busy_msg = "database is locked"
            raise sqlite3.OperationalError(busy_msg)
        return "ok"

    assert await _retry_busy(_flaky, budget=2.0) == "ok"
    assert attempts == 3

    def _syntax_fail() -> None:
        syntax_msg = "syntax error"
        raise sqlite3.OperationalError(syntax_msg)

    with pytest.raises(sqlite3.OperationalError, match="syntax"):
        await _retry_busy(_syntax_fail)

    corrupt = tmp_path / "corrupt.db"
    _write_corrupt(Path(f"{corrupt.resolve()}.writers"))
    with pytest.raises(sqlite3.DatabaseError):
        await SqliteWriterCoordinator(corrupt).inspect_owner("t1")


async def test_liveness_helpers_and_missing_coordinator_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gone_coord = SqliteWriterCoordinator(tmp_path / "never-created.db")
    fake_owner = WriterOwner("t", 1, "i", "c", os.getpid(), "r", None, "turn", datetime.now(UTC))
    h = register_live_claim("i", "c")
    fake_lease = build_lease(gone_coord, fake_owner, h)
    assert await gone_coord.release(fake_lease) is False
    with pytest.raises(ConcurrentRunError):
        await gone_coord.commit(fake_lease, lambda: asyncio.sleep(0))
    unregister_live_claim("i", "c")

    with pytest.raises(RuntimeError, match="missing identity"):
        build_lease(gone_coord, WriterOwner("t", 1), h)

    assert _as_int(5) == 5
    assert _as_int("7") == 7
    assert _parse_timestamp(None) is None
    assert _parse_timestamp("not-a-date") is None
    assert _parse_timestamp("2026-12-01T12:00:00") is not None
    assert await is_owner_live(WriterOwner("t", 1)) is False
    assert (
        await is_owner_live(WriterOwner("t", 1, "i", "c", -1, "r", None, "turn", datetime.now(UTC)))
        is True
    )
    assert (
        await is_owner_live(
            WriterOwner("t", 1, "i", "c", os.getpid() + 999999, "r", None, "turn", None)
        )
        is True
    )

    def _probe_boom(_pid: int, *, since: datetime) -> bool:
        _ = since
        err_msg = "probe failed"
        raise OSError(err_msg)

    monkeypatch.setattr("py_agent.core.session.writers.process_running", _probe_boom)
    probed = WriterOwner(
        "t",
        1,
        "i",
        "c",
        os.getpid() + 12345,
        "r",
        None,
        "turn",
        datetime.now(UTC) - timedelta(seconds=10),
    )
    assert await is_owner_live(probed) is True


async def test_cancellation_safety_and_coordinator_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "sessions.db"
    coord = SqliteWriterCoordinator(db)
    gate_entered, gate_release = asyncio.Event(), asyncio.Event()
    c2 = await coord.claim("cancel-test", instance_id="i1", kind="turn")

    async def _slow_op() -> str:
        gate_entered.set()
        await gate_release.wait()
        return "done"

    commit_task = asyncio.create_task(c2.permit.commit(_slow_op))
    await gate_entered.wait()
    commit_task.cancel()
    await asyncio.sleep(0.02)
    gate_release.set()
    with pytest.raises(asyncio.CancelledError):
        await commit_task
    await coord.release(c2.permit)

    orig_inspect = coord.inspect_owner
    inspect_started, inspect_go = asyncio.Event(), asyncio.Event()

    async def _slow_inspect(thread_id: str) -> WriterOwner | None:
        inspect_started.set()
        await inspect_go.wait()
        return await orig_inspect(thread_id)

    monkeypatch.setattr(coord, "inspect_owner", _slow_inspect)
    claim_task = asyncio.create_task(coord.claim("cancel-claim", instance_id="i1", kind="turn"))
    await inspect_started.wait()
    claim_task.cancel()
    inspect_go.set()
    with pytest.raises(asyncio.CancelledError):
        await claim_task
    monkeypatch.setattr(coord, "inspect_owner", orig_inspect)
    owner_after_cancel = await coord.inspect_owner("cancel-claim")
    assert owner_after_cancel is None or not owner_after_cancel.is_active
