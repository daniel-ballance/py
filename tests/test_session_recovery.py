"""Tests for abandoned-owner detection and idempotent interrupted-work reconciliation."""

from __future__ import annotations

import asyncio
import os
import signal
import sqlite3
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pytest
from ag_ui.core import EventType
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.planning import SqlitePlanStore
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    SqliteStepStore,
    is_provider_valid,
)

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session.previews import index_steer
from py_agent.core.session.turn import ExclusiveClaimEnv, claim_and_recover
from py_agent.core.session.writer_memory import MemoryWriterCoordinator
from py_agent.core.session.writer_recovery import (
    RecoveryContext,
    reconcile_interrupted_thread,
    recover_if_abandoned,
)
from py_agent.core.session.writer_sqlite import SqliteWriterCoordinator
from py_agent.core.session.writers import (
    ClaimOutcome,
    WriterLease,
    WriterOwner,
    is_owner_live,
    register_live_claim,
)
from py_agent.plugins.builtin.plan_session import PlanSession
from py_agent.plugins.session_write import bind_write_permit
from py_agent.protocol import ConcurrentRunError, RunRequest

_CRASH_WORKER = """
import asyncio, os, sys
from pathlib import Path
from pydantic_ai.messages import (
    ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart,
)
from pydantic_ai_harness.planning import PlanItem, SqlitePlanStore, TaskStatus
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, SqliteStepStore
from py_agent.core.session.writer_sqlite import SqliteWriterCoordinator

async def main():
    db, plan_db = Path(sys.argv[1]), Path(sys.argv[2])
    thread, ready = sys.argv[3], Path(sys.argv[4])

    coord = SqliteWriterCoordinator(db)
    outcome = await coord.claim(thread, instance_id="crash-inst", kind="turn")
    await coord.mark_pending_recovery(outcome.permit, kind="turn")
    store = SqliteStepStore(database=db)
    await store.register_run(
        RunRecord(run_id="crashed-run", conversation_id=thread, agent_name="py")
    )
    messages = [
        ModelRequest(parts=[UserPromptPart("do work")]),
        ModelResponse(
            parts=[
                ToolCallPart(tool_name="read_file", args={"path": "a.txt"}, tool_call_id="done-1"),
                ToolCallPart(tool_name="shell", args={"command": "echo hi"}, tool_call_id="hung-2"),
            ],
            run_id="crashed-run",
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name="read_file", content="contents", tool_call_id="done-1")
            ],
            run_id="crashed-run",
        ),
    ]
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="crashed-run",
            step_index=1,
            messages=messages,
            conversation_id=thread,
            agent_name="py",
            state="interrupted",
            idempotency_key="orig-interrupted-key",
        )
    )
    await SqlitePlanStore(str(plan_db), session=thread).set_items(
        [PlanItem(id="k1", content="Survived plan step", status=TaskStatus.in_progress)]
    )
    ready.write_text(str(os.getpid()))
    await asyncio.sleep(60)

asyncio.run(main())
"""


def _settings(workspace: Path, *, plugins: tuple[str, ...] = ("plan", "recall")) -> PySettings:
    return PySettings(workspace=workspace, enabled_plugins=plugins, reasoning_effort=False)


def _echo_model(reply: str = "ok") -> FunctionModel:
    async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield reply

    return FunctionModel(stream_function=_stream)


def _file_exists(path: Path) -> bool:
    return path.exists()


async def test_killed_subprocess_abandoned_owner_reconciles_idempotently(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws)
    db, plan_db, ready = settings.resolved_session_db, settings.resolved_plan_db, tmp_path / "ready"

    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _CRASH_WORKER,
        str(db),
        str(plan_db),
        "crashed-thread",
        str(ready),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    for _ in range(200):
        if _file_exists(ready):
            break
        await asyncio.sleep(0.02)
    assert _file_exists(ready)
    proc.send_signal(signal.SIGKILL)
    await proc.wait()

    async def _verify_model(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        assert is_provider_valid(messages)
        returns = [
            part
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        ]
        by_id = {part.tool_call_id: part for part in returns}
        assert by_id["done-1"].content == "contents"
        assert "outcome unknown after crash" in str(by_id["hung-2"].content)
        assert (by_id["hung-2"].metadata or {}).get("py.tool_outcome") == "interrupted"
        yield "recovered-ok"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_verify_model)) as rt:
        assert len((await rt.load_messages_snapshot("crashed-thread")).messages) >= 3
        raw_store = SqliteStepStore(database=db)
        settled = await raw_store.latest_snapshot(run_id="crashed-run", include_interrupted=False)
        assert settled is not None
        assert settled.idempotency_key is not None
        assert settled.idempotency_key.startswith("py-recover:crashed-run:")
        assert (settled.messages[-1].metadata or {}).get("py.plan") is not None

        coord = SqliteWriterCoordinator(db)
        assert await coord.has_pending_recovery("crashed-thread") is False
        claim = await coord.claim("crashed-thread", instance_id="idemp", kind="recovery")
        with bind_write_permit(claim.permit):
            ctx = RecoveryContext(rt._step_store, raw_store, coord, "idemp", rt._bindings.sessions)
            assert (
                await reconcile_interrupted_thread(
                    ctx, "crashed-thread", abandoned=None, pending=None
                )
                == 0
            )
        await coord.release(claim.permit)

        events = [
            ev
            async for ev in rt.run_stream(RunRequest(thread_id="crashed-thread", prompt="continue"))
        ]
        assert events[-1].type == EventType.RUN_FINISHED

        child = await rt.fork_session("crashed-thread", run_id="crashed-run")
        assert child.parent_run_id == "crashed-run"
        child_plan = await SqlitePlanStore(str(plan_db), session=child.thread_id).get_items()
        assert [item.content for item in child_plan] == ["Survived plan step"]


async def test_same_pid_orphaned_owner_and_empty_crash_leave_settled_intact(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws, plugins=())
    db = settings.resolved_session_db

    async with LocalRuntime(settings, model=_echo_model("settled-1")) as rt:
        events = [ev async for ev in rt.run_stream(RunRequest(thread_id="orphan", prompt="hello"))]
        assert events[-1].type == EventType.RUN_FINISHED
        coord = SqliteWriterCoordinator(db)
        orphan_claim = await coord.claim("orphan", instance_id="dead-inst", kind="turn")
        await coord.mark_pending_recovery(orphan_claim.permit, kind="turn")
        orphan_claim.permit.drop_handle()
        assert len((await rt.load_messages_snapshot("orphan")).messages) == 2
        assert await coord.has_pending_recovery("orphan") is False


async def test_recovery_edge_branches_multistep_validation_and_claim_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws)
    db = settings.resolved_session_db
    raw_store = SqliteStepStore(database=db)
    coord = SqliteWriterCoordinator(db)

    empty_claim = await coord.claim("empty-runs", instance_id="i", kind="turn")
    with bind_write_permit(empty_claim.permit):
        ctx = RecoveryContext(raw_store, raw_store, coord, "i", ())
        assert (
            await reconcile_interrupted_thread(ctx, "empty-runs", abandoned=None, pending=None) == 0
        )
    await coord.release(empty_claim.permit)

    await raw_store.register_run(
        RunRecord(run_id="r-step", conversation_id="multi-step", agent_name="py")
    )
    await raw_store.save_snapshot(
        ContinuableSnapshot(
            run_id="r-step",
            step_index=0,
            messages=[
                ModelRequest(parts=[UserPromptPart("go")]),
                ModelResponse(parts=[TextPart("step0")]),
            ],
            conversation_id="multi-step",
            state="complete",
        )
    )
    await raw_store.save_snapshot(
        ContinuableSnapshot(
            run_id="r-step",
            step_index=1,
            messages=[
                ModelRequest(parts=[UserPromptPart("go")]),
                ModelResponse(
                    parts=[
                        ToolCallPart(tool_name="shell", args={"command": "x"}, tool_call_id="c1")
                    ]
                ),
            ],
            conversation_id="multi-step",
            state="interrupted",
        )
    )
    abandoned = await coord.claim("multi-step", instance_id="dead", kind="turn")
    await coord.mark_pending_recovery(abandoned.permit, kind="turn")
    abandoned.permit.drop_handle()

    async with LocalRuntime(settings, model=_echo_model("after-recovery")) as rt:
        events = [
            ev async for ev in rt.run_stream(RunRequest(thread_id="multi-step", prompt="resume"))
        ]
        assert events[-1].type == EventType.RUN_FINISHED

    await raw_store.register_run(
        RunRecord(run_id="r-bad", conversation_id="bad-valid", agent_name="py")
    )
    await raw_store.save_snapshot(
        ContinuableSnapshot(
            run_id="r-bad",
            step_index=0,
            messages=[
                ModelRequest(parts=[UserPromptPart("x")]),
                ModelResponse(parts=[ToolCallPart(tool_name="t", args={}, tool_call_id="c1")]),
            ],
            conversation_id="bad-valid",
            state="interrupted",
        )
    )
    monkeypatch.setattr(
        "py_agent.core.session.writer_recovery.is_provider_valid", lambda _msgs: False
    )
    c_bad = await coord.claim("bad-valid", instance_id="i", kind="recovery")
    with bind_write_permit(c_bad.permit), pytest.raises(RuntimeError, match="provider-valid"):
        await reconcile_interrupted_thread(
            RecoveryContext(raw_store, raw_store, coord, "i", ()),
            "bad-valid",
            abandoned=None,
            pending=None,
        )
    await coord.release(c_bad.permit)

    class _BusyOnClaimCoord(MemoryWriterCoordinator):
        async def claim(
            self,
            thread_id: str,
            *,
            instance_id: str,
            kind: str,
            client_run_id: str | None = None,
            on_claim: Callable[[ClaimOutcome], None] | None = None,
        ) -> ClaimOutcome:
            _ = (thread_id, instance_id, kind, client_run_id, on_claim)
            busy_msg = "beat you"
            raise ConcurrentRunError(busy_msg)

    busy_coord = _BusyOnClaimCoord(MemoryWriterCoordinator.for_store(object())._state)
    c_pend = await MemoryWriterCoordinator.claim(
        busy_coord, "race-rec", instance_id="i", kind="turn"
    )
    await MemoryWriterCoordinator.mark_pending_recovery(busy_coord, c_pend.permit, kind="turn")
    c_pend.permit.drop_handle()
    await recover_if_abandoned(
        RecoveryContext(raw_store, raw_store, busy_coord, "other", ()), "race-rec"
    )
    await PlanSession(database=settings.resolved_plan_db).stamp_current_plan("empty", [])


async def test_coordinator_edge_cases_empty_db_race_fork_pid_and_memory_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_db = tmp_path / "empty.db"
    with closing(sqlite3.connect(Path(f"{empty_db.resolve()}.writers"))) as conn:
        conn.execute("CREATE TABLE unrelated (n INTEGER)")
    empty_coord = SqliteWriterCoordinator(empty_db)
    assert await empty_coord.inspect_owner("t") is None
    assert await empty_coord.has_pending_recovery("t") is False
    assert await SqliteWriterCoordinator(tmp_path / "no-file.db").has_pending_recovery("t") is False

    race_coord = SqliteWriterCoordinator(tmp_path / "race.db")
    race_inspect = race_coord.inspect_owner
    raced = False

    async def _inject_racer(thread_id: str) -> WriterOwner | None:
        nonlocal raced
        if not raced:
            raced = True
            first = await race_coord.claim(thread_id, instance_id="racer", kind="turn")
            first.permit.drop_handle()
            return None
        return await race_inspect(thread_id)

    monkeypatch.setattr(race_coord, "inspect_owner", _inject_racer)
    won = await race_coord.claim("raced-t", instance_id="winner", kind="turn")
    monkeypatch.setattr(race_coord, "inspect_owner", race_inspect)
    assert won.permit.generation == 2
    await race_coord.release(won.permit)

    h = register_live_claim("fork-inst", "fork-claim")
    real_getpid = os.getpid
    monkeypatch.setattr("py_agent.core.session.writers.os.getpid", lambda: real_getpid() + 1)
    fork_owner = WriterOwner(
        "t", 1, "fork-inst", "fork-claim", real_getpid() + 1, "r", None, "turn", datetime.now(UTC)
    )
    assert await is_owner_live(fork_owner) is False
    monkeypatch.setattr("py_agent.core.session.writers.os.getpid", real_getpid)
    del h

    mem_coord = MemoryWriterCoordinator.for_store(InMemoryStepStore())
    mc = await mem_coord.claim("mem-clear", instance_id="i", kind="turn")
    await mem_coord.mark_pending_recovery(mc.permit, kind="turn")
    await mem_coord.clear_pending_recovery(mc.permit)
    assert await mem_coord.has_pending_recovery("mem-clear") is False
    await mem_coord.release(mc.permit)

    raw_mem = InMemoryStepStore()
    await raw_mem.register_run(RunRecord(run_id="r1", conversation_id="s1"))
    await index_steer(raw_mem, "s1", "steered prompt")
    assert any(r.metadata.get("kind") == "session_titles" for r in await raw_mem.list_runs())


async def test_claim_and_recover_releases_permit_on_mark_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_mem = InMemoryStepStore()
    fail_coord = MemoryWriterCoordinator.for_store(raw_mem)

    async def _fail_mark(_permit: object, *, kind: str) -> None:
        _ = kind
        msg = "disk full"
        raise RuntimeError(msg)

    monkeypatch.setattr(fail_coord, "mark_pending_recovery", _fail_mark)
    permits: dict[str, WriterLease] = {}
    env = ExclusiveClaimEnv(RecoveryContext(raw_mem, raw_mem, fail_coord, "inst", ()), permits)
    with pytest.raises(RuntimeError, match="disk full"):
        await claim_and_recover(env, "fail-mark", kind="turn")
    assert "fail-mark" not in permits
    owner = await fail_coord.inspect_owner("fail-mark")
    assert owner is None or owner.claim_id is None
