"""Tests for pinned checkpoint resolution, busy-vs-idle fork state, and write-order publication."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.planning import PlanItem, SqlitePlanStore
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    SqliteStepStore,
)

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session.branching import ForkContext, _owner_changed, fork_session_checkpoint
from py_agent.core.session.checkpoints import latest_checkpoint_ref, resolve_checkpoint_snapshot
from py_agent.core.session.compaction import SnapshotWrite, persist_snapshot
from py_agent.core.session.writer_memory import MemoryWriterCoordinator
from py_agent.core.session.writers import WriterOwner
from py_agent.plugins.builtin.recall_store import SqliteWorkLog
from py_agent.plugins.session import SessionExtension
from py_agent.protocol import CheckpointRef, RunRequest, SessionCheckpoints


def _settings(workspace: Path, *, plugins: tuple[str, ...] = ("plan", "recall")) -> PySettings:
    return PySettings(workspace=workspace, enabled_plugins=plugins, reasoning_effort=False)


def _echo_model(reply: str = "ok") -> FunctionModel:
    async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield reply

    return FunctionModel(stream_function=_stream)


async def _drain(stream: AsyncIterator[object]) -> None:
    async for _ in stream:
        pass


async def test_busy_fork_pins_checkpoint_while_parent_advances_and_isolates_plan_and_recall(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws)
    db, plan_db = settings.resolved_session_db, settings.resolved_plan_db

    async with LocalRuntime(settings, model=_echo_model("turn1")) as rt:
        assert isinstance(rt.catalog, SessionCheckpoints)
        started_first, release_first = asyncio.Event(), asyncio.Event()

        async def _first_turn(_msgs: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
            started_first.set()
            await release_first.wait()
            yield "first-done"

        async with LocalRuntime(
            settings, model=FunctionModel(stream_function=_first_turn)
        ) as first_rt:
            t = asyncio.create_task(
                _drain(first_rt.run_stream(RunRequest(thread_id="brand-new", prompt="start")))
            )
            await started_first.wait()
            assert await rt.catalog.latest_checkpoint("brand-new") is None
            with pytest.raises(LookupError):
                await rt.fork_session("brand-new")
            release_first.set()
            await t

    raw_store = SqliteStepStore(database=db)
    await raw_store.register_run(
        RunRecord(run_id="run-shared", conversation_id="pinned", agent_name="py")
    )
    msg_n = [
        ModelRequest(parts=[UserPromptPart("step N")]),
        ModelResponse(
            parts=[ToolCallPart(tool_name="read_file", args={"path": "x"}, tool_call_id="c-n")],
            run_id="run-shared",
        ),
        ModelRequest(
            parts=[ToolReturnPart(tool_name="read_file", content="val-n", tool_call_id="c-n")],
            run_id="run-shared",
            metadata={
                "py.plan": [PlanItem(id="a", content="Settled plan").model_dump(mode="json")]
            },
        ),
        ModelResponse(parts=[TextPart("done N")], run_id="run-shared"),
    ]
    await raw_store.save_snapshot(
        ContinuableSnapshot(
            run_id="run-shared",
            step_index=1,
            messages=msg_n,
            conversation_id="pinned",
            agent_name="py",
            state="complete",
            idempotency_key="snap-N",
        )
    )
    work_log = SqliteWorkLog(db)
    await work_log.append(
        "pinned",
        {
            "key": "k-n",
            "run_id": "run-shared",
            "step": 1,
            "context": 0,
            "kind": "tool",
            "tool_call_id": "c-n",
            "parent_tool_call_id": None,
            "tool_name": "read_file",
            "args": '{"path": "x"}',
            "outcome": "success",
            "content": "val-n",
            "chars": 5,
            "timestamp": datetime.now(UTC).isoformat(),
        },
    )
    await SqlitePlanStore(str(plan_db), session="pinned").set_items(
        [PlanItem(id="a", content="Settled plan")]
    )
    ref_n = await latest_checkpoint_ref(raw_store, "pinned")
    assert ref_n is not None
    assert ref_n.step_index == 1

    msg_n1 = [
        *msg_n,
        ModelRequest(parts=[UserPromptPart("step N+1")]),
        ModelResponse(
            parts=[ToolCallPart(tool_name="read_file", args={"path": "y"}, tool_call_id="c-n1")],
            run_id="run-shared",
        ),
        ModelRequest(
            parts=[ToolReturnPart(tool_name="read_file", content="val-n1", tool_call_id="c-n1")],
            run_id="run-shared",
        ),
        ModelResponse(parts=[TextPart("done N+1")], run_id="run-shared"),
    ]
    await raw_store.save_snapshot(
        ContinuableSnapshot(
            run_id="run-shared",
            step_index=2,
            messages=msg_n1,
            conversation_id="pinned",
            agent_name="py",
            state="complete",
            idempotency_key="snap-N1",
        )
    )
    await work_log.append(
        "pinned",
        {
            "key": "k-n1",
            "run_id": "run-shared",
            "step": 2,
            "context": 0,
            "kind": "tool",
            "tool_call_id": "c-n1",
            "parent_tool_call_id": None,
            "tool_name": "read_file",
            "args": '{"path": "y"}',
            "outcome": "success",
            "content": "val-n1",
            "chars": 6,
            "timestamp": datetime.now(UTC).isoformat(),
        },
    )
    await SqlitePlanStore(str(plan_db), session="pinned").set_items(
        [PlanItem(id="b", content="Uncommitted in-flight plan")]
    )

    async with LocalRuntime(settings, model=_echo_model("child")) as rt:
        forked = await rt.catalog.fork_checkpoint("pinned", ref_n, label="Pinned N")
        assert forked.parent_run_id == "run-shared"
        assert forked.message_count == len(msg_n)
        assert forked.label == "Pinned N"
        child_plan = await SqlitePlanStore(str(plan_db), session=forked.thread_id).get_items()
        assert [item.content for item in child_plan] == ["Settled plan"]
        child_log = await work_log.read(forked.thread_id)
        assert [entry["tool_call_id"] for entry in child_log] == ["c-n"]
        missing_ref = CheckpointRef(
            run_id="run-shared",
            step_index=99,
            timestamp=datetime.now(UTC),
            idempotency_key="missing",
        )
        with pytest.raises(LookupError, match="no longer available"):
            await resolve_checkpoint_snapshot(raw_store, "pinned", missing_ref)


async def test_idle_implicit_fork_sees_plan_clear_and_falls_back_if_owner_changes(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws, plugins=("plan",))
    plan_db = settings.resolved_plan_db
    step = 0

    async def _plan_model(
        _msgs: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal step
        step += 1
        if step == 1:
            code = "await write_plan(items=[{'id':'p1','content':'Do it','status':'pending'}])"
            yield {
                0: DeltaToolCall(
                    name="run_code", json_args=json.dumps({"code": code}), tool_call_id="c1"
                )
            }
        else:
            yield "planned"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_plan_model)) as rt:
        await _drain(rt.run_stream(RunRequest(thread_id="idle-plan", prompt="plan")))
        assert len(await SqlitePlanStore(str(plan_db), session="idle-plan").get_items()) == 1
        view = await rt.catalog.session_panel("plan", "idle-plan", "clear")
        assert "Cleared" in view.notice
        child = await rt.fork_session("idle-plan")
        assert await SqlitePlanStore(str(plan_db), session=child.thread_id).get_items() == []

        class _RacingCoord(MemoryWriterCoordinator):
            def __init__(self) -> None:
                super().__init__(MemoryWriterCoordinator.for_store(object())._state)
                self.inspections = 0

            async def inspect_owner(self, thread_id: str) -> WriterOwner | None:
                self.inspections += 1
                if self.inspections >= 2:
                    return WriterOwner(thread_id=thread_id, generation=99)
                return await super().inspect_owner(thread_id)

        racer = _RacingCoord()
        raced_child = await fork_session_checkpoint(
            ForkContext(
                rt._step_store,
                rt._raw_step_store,
                racer,
                "fork-inst",
                rt._bindings.sessions,
                None,
                lambda _t: False,
            ),
            "idle-plan",
        )
        raced_items = await SqlitePlanStore(str(plan_db), session=raced_child.thread_id).get_items()
        assert [item.content for item in raced_items] == ["Do it"]


async def test_write_order_fork_crash_deleted_checkpoints_and_cleanup_branches(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws)
    db = settings.resolved_session_db
    raw_store = SqliteStepStore(database=db)

    assert await latest_checkpoint_ref(raw_store, "never-existed") is None
    with pytest.raises(LookupError):
        await resolve_checkpoint_snapshot(
            raw_store,
            "never-existed",
            CheckpointRef(run_id="r", step_index=0, timestamp=datetime.now(UTC)),
        )
    await raw_store.register_run(
        RunRecord(run_id="r-empty", conversation_id="no-snap", agent_name="py")
    )
    async with LocalRuntime(settings, model=_echo_model("ok")) as rt:
        with pytest.raises(LookupError):
            await rt.fork_session("no-snap", run_id="r-empty")

    await raw_store.register_run(
        RunRecord(run_id="r-del", conversation_id="del-t", agent_name="py")
    )
    await raw_store.save_snapshot(
        ContinuableSnapshot(
            run_id="r-del",
            step_index=0,
            messages=[ModelRequest(parts=[UserPromptPart("bye")])],
            conversation_id="del-t",
            state="complete",
        )
    )
    await raw_store.register_run(
        RunRecord(run_id="r-del-tomb", conversation_id="del-t", metadata={"kind": "delete"})
    )
    assert await latest_checkpoint_ref(raw_store, "del-t") is None

    mem = InMemoryStepStore()
    coord = MemoryWriterCoordinator.for_store(mem)
    await mem.register_run(RunRecord(run_id="r1", conversation_id="parent", agent_name="py"))
    await mem.save_snapshot(
        ContinuableSnapshot(
            run_id="r1",
            step_index=0,
            messages=[
                ModelRequest(parts=[UserPromptPart("hi")]),
                ModelResponse(parts=[TextPart("hello")]),
            ],
            conversation_id="parent",
            agent_name="py",
            state="complete",
        )
    )

    class _FailRegisterStore(InMemoryStepStore):
        async def register_run(self, record: RunRecord) -> None:
            _ = record
            err_msg = "crash on register_run"
            raise RuntimeError(err_msg)

    failing = _FailRegisterStore()
    with pytest.raises(RuntimeError, match="crash on register_run"):
        await fork_session_checkpoint(
            ForkContext(failing, mem, coord, "i1", (), None, lambda _t: False), "parent"
        )
    assert await failing.list_runs() == []

    class _BoomExt(SessionExtension):
        async def fork_session(
            self,
            source: str,
            target: str,
            messages: list[ModelMessage],
            *,
            current: bool,
        ) -> None:
            _ = (source, target, messages, current)
            err_msg = "fork ext boom"
            raise RuntimeError(err_msg)

        async def delete_session(self, thread_id: str) -> None:
            _ = thread_id
            err_msg = "cleanup boom"
            raise RuntimeError(err_msg)

    class _BoomLog(SqliteWorkLog):
        async def discard(self, thread: str) -> None:
            _ = thread
            err_msg = "log cleanup boom"
            raise RuntimeError(err_msg)

    with pytest.raises(RuntimeError, match="fork ext boom"):
        await fork_session_checkpoint(
            ForkContext(mem, mem, coord, "i", (_BoomExt(),), _BoomLog(db), lambda _t: False),
            "parent",
        )

    assert (
        await _owner_changed(
            ForkContext(mem, mem, coord, "i", (), None, lambda _t: True), "parent", 0
        )
        is True
    )
    live_c = await coord.claim("parent", instance_id="live", kind="turn")
    assert (
        await _owner_changed(
            ForkContext(mem, mem, coord, "i", (), None, lambda _t: False), "parent", 0
        )
        is True
    )
    await coord.release(live_c.permit)

    await persist_snapshot(
        mem,
        SnapshotWrite(
            run_id="r-inh",
            thread_id="t-inh",
            messages=[ModelRequest(parts=[UserPromptPart("orig")])],
            metadata={"kind": "fork"},
            inherited=[ModelRequest(parts=[UserPromptPart("inh")])],
        ),
    )
    assert len(await mem.list_snapshots(run_id="r-inh")) == 2
