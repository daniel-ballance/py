"""Tests for graceful cancellation with capture_frontier=True and cleanup guarantees."""

import asyncio
import json
import socket
import sqlite3
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from ag_ui.core import (
    ActivitySnapshotEvent,
    RunFinishedEvent,
    TextMessageContentEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolMessage,
)
from pydantic_ai.messages import (
    SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    StepEvent,
    ToolEffectRecord,
)

from py_agent.config import PySettings
from py_agent.core.agent.ownership import OWNER_HOST_KEY, OWNER_PID_KEY, is_active_run
from py_agent.core.session import LocalRuntime, load_thread_history
from py_agent.core.session import recovery as recovery_mod
from py_agent.core.session.interrupted import PartialTurn, save_interrupted_reply
from py_agent.core.session.recovery import RECOVERY_RUN_ID_KEY, resolve_thread_history
from py_agent.plugins.tool_activity import CODE_GROUP
from py_agent.protocol import RECOVERY_METADATA_KEY, RunRequest


def _prompts_and_texts(history: list[ModelMessage]) -> tuple[list[str], list[str]]:
    prompts = [
        str(p.content)
        for m in history
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart)
    ]
    texts = [
        p.content
        for m in history
        if isinstance(m, ModelResponse)
        for p in m.parts
        if isinstance(p, TextPart)
    ]
    return prompts, texts


@pytest.mark.integration
async def test_graceful_cancellation_with_frontier_avoids_duplication(tmp_path: Path) -> None:
    gate = asyncio.Event()
    step = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal step
        _ = messages, info
        step += 1
        if step == 1:
            yield "first-partial"
            await gate.wait()
            yield " never"
        elif step == 2:
            yield "turn-one-complete"
        else:
            yield "second-partial"
            await gate.wait()
            yield " never"

    store = InMemoryStepStore()
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    async with LocalRuntime(
        settings, model=FunctionModel(stream_function=stream), step_store=store
    ) as rt:
        async for ev in rt.run_stream(RunRequest(thread_id="first", prompt="hello first")):
            if isinstance(ev, TextMessageContentEvent):
                rt.cancel("first")

        h1 = await load_thread_history(store, "first")
        assert h1 is not None
        assert _prompts_and_texts(h1) == (["hello first"], ["first-partial"])

        async for _ in rt.run_stream(RunRequest(thread_id="later", prompt="ask 1")):
            pass
        async for ev in rt.run_stream(RunRequest(thread_id="later", prompt="ask 2")):
            if isinstance(ev, TextMessageContentEvent):
                rt.cancel("later")

        h2 = await load_thread_history(store, "later")
        assert h2 is not None
        assert _prompts_and_texts(h2) == (
            ["ask 1", "ask 2"],
            ["turn-one-complete", "second-partial"],
        )


@pytest.mark.integration
async def test_save_interrupted_reply_branches() -> None:
    store = InMemoryStepStore()
    await store.register_run(RunRecord(run_id="r-req", conversation_id="b1", agent_name="py"))
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="r-req",
            step_index=0,
            state="complete",
            messages=[ModelRequest(parts=[UserPromptPart("p1")])],
        )
    )
    assert await save_interrupted_reply(store, "b1", "p1", "streamed", run_id="r-req") is True
    b1_hist = await load_thread_history(store, "b1")
    assert b1_hist is not None
    assert len(b1_hist) == 2

    await store.register_run(RunRecord(run_id="r-diff", conversation_id="b2", agent_name="py"))
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="r-diff",
            step_index=0,
            state="complete",
            messages=[
                ModelRequest(parts=[UserPromptPart("p2")]),
                ModelResponse(parts=[TextPart("short")], state="interrupted"),
            ],
        )
    )
    assert (
        await save_interrupted_reply(store, "b2", "p2", "short extended", run_id="r-diff") is True
    )
    b2_hist = await load_thread_history(store, "b2")
    assert b2_hist is not None
    assert isinstance(b2_hist[-1], ModelResponse)
    assert isinstance(b2_hist[-1].parts[0], TextPart)
    assert b2_hist[-1].parts[0].content == "short extended"

    assert await save_interrupted_reply(store, "b3", "p3", "legacy", run_id=None) is True
    b3_hist = await load_thread_history(store, "b3")
    assert b3_hist is not None
    assert len(b3_hist) == 2

    await store.register_run(RunRecord(run_id="r-int", conversation_id="b4", agent_name="py"))
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="r-int",
            step_index=0,
            state="interrupted",
            messages=[
                ModelRequest(parts=[UserPromptPart("p4")]),
                ModelResponse(
                    parts=[ToolCallPart("run_code", {"code": "x"}, tool_call_id="c-int")]
                ),
            ],
        )
    )
    assert await save_interrupted_reply(store, "b4", "p4", "text", run_id="r-int") is False

    partial = PartialTurn(interrupted={"c-int": {"calls": [], "elapsed": 0.1}})
    await partial.save(store, "b4", "p4")
    saved = await store.latest_snapshot(run_id="r-int", include_interrupted=False)
    assert saved is not None


@pytest.mark.integration
async def test_cancellation_direct_tool_and_code_mode(tmp_path: Path) -> None:
    async def direct_shell_stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        _ = messages, info
        yield "running shell..."
        yield {
            0: DeltaToolCall(
                name="shell",
                json_args=json.dumps({"command": "sleep 5"}),
                tool_call_id="call-direct-sh",
            )
        }

    store = InMemoryStepStore()
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), fold_shell_into_code_mode=False)
    async with LocalRuntime(
        settings, model=FunctionModel(stream_function=direct_shell_stream), step_store=store
    ) as rt:
        async for ev in rt.run_stream(RunRequest(thread_id="direct", prompt="sleep now")):
            if isinstance(ev, ToolCallEndEvent):
                asyncio.get_running_loop().call_later(0.15, rt.cancel, "direct")

        history = await load_thread_history(store, "direct")
        assert history is not None
        returns = [
            p
            for m in history
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, ToolReturnPart) and p.tool_call_id == "call-direct-sh"
        ]
        assert len(returns) == 1
        assert returns[0].outcome == "interrupted"
        assert returns[0].metadata == {SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True}
        snap_direct = await rt.load_messages_snapshot("direct")
        direct_tool = next(m for m in snap_direct.messages if isinstance(m, ToolMessage))
        assert (direct_tool.metadata or {}).get(RECOVERY_METADATA_KEY) == "unknown"

    code_script = (
        "await write_file(path='a.txt', content='hello')\nawait shell(command='sleep 5')\n"
    )

    async def code_stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        _ = info
        if len(messages) == 1:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args=json.dumps({"code": code_script}),
                    tool_call_id="code-cancel-1",
                )
            }
        else:
            yield "done"

    code_store = InMemoryStepStore()
    code_settings = PySettings(workspace=tmp_path, enabled_plugins=())
    group = None
    async with LocalRuntime(
        code_settings, model=FunctionModel(stream_function=code_stream), step_store=code_store
    ) as rt:
        async for ev in rt.run_stream(RunRequest(thread_id="cm", prompt="run script")):
            if isinstance(ev, ActivitySnapshotEvent) and ev.content.get("toolName") == "shell":
                assert rt.cancel("cm")
            if isinstance(ev, ToolCallResultEvent):
                group = (ev.metadata or {}).get(CODE_GROUP)
        assert group is not None
        snap = await rt.load_messages_snapshot("cm")
        tool_msg = next(m for m in snap.messages if isinstance(m, ToolMessage))
        assert (tool_msg.metadata or {})[CODE_GROUP] == group


@pytest.mark.integration
async def test_cancellation_save_failure_releases_turns_and_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = asyncio.Event()
    observed_run_ids: list[str] = []

    async def failing_save_stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str]:
        _ = messages, info
        yield "partial"
        if not gate.is_set():
            await gate.wait()

    async def boom(*_args: object, **_kwargs: object) -> None:
        msg = "save failed"
        raise sqlite3.OperationalError(msg)

    err_store = InMemoryStepStore()
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    async with LocalRuntime(
        settings,
        model=FunctionModel(stream_function=failing_save_stream),
        step_store=err_store,
    ) as rt:
        monkeypatch.setattr(PartialTurn, "save", boom)

        async def cancel_turn() -> None:
            async for ev in rt.run_stream(RunRequest(thread_id="err-t", prompt="fail save")):
                if isinstance(ev, TextMessageContentEvent):
                    rid = rt._bindings.owners.run_id("err-t")
                    if rid is not None:
                        observed_run_ids.append(rid)
                    rt.cancel("err-t")

        with pytest.raises(sqlite3.OperationalError):
            await cancel_turn()

        assert len(observed_run_ids) == 1
        assert not is_active_run(observed_run_ids[0])
        assert "err-t" not in rt._turns

        gate.set()
        events = [e async for e in rt.run_stream(RunRequest(thread_id="err-t", prompt="recover"))]
        assert isinstance(events[-1], RunFinishedEvent)


def _dead_probe(_pid: int, *, since: datetime) -> bool:
    _ = _pid, since
    return False


@pytest.mark.integration
async def test_steered_prompt_mid_run_keeps_earlier_tool_returns_represented(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(recovery_mod, "process_running", _dead_probe)
    store = InMemoryStepStore()
    now = datetime.now(UTC)
    run_id = "r-steer"
    meta = {OWNER_PID_KEY: "999999", OWNER_HOST_KEY: socket.gethostname()}
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("earlier turn")], run_id="r-prev"),
        ModelResponse(
            parts=[ToolCallPart("read_file", {}, tool_call_id="c-reused")], run_id="r-prev"
        ),
        ModelRequest(parts=[ToolReturnPart("read_file", "old", "c-reused")], run_id="r-prev"),
        ModelResponse(parts=[TextPart("prev done")], run_id="r-prev"),
        ModelRequest(parts=[UserPromptPart("start work")], run_id=run_id),
        ModelResponse(
            parts=[ToolCallPart("write_file", {"path": "a.py"}, tool_call_id="c-write")],
            run_id=run_id,
        ),
        ModelRequest(parts=[ToolReturnPart("write_file", "wrote a.py", "c-write")], run_id=run_id),
        ModelResponse(
            parts=[ToolCallPart("shell", {"command": "ls"}, tool_call_id="c-shell")],
            run_id=run_id,
        ),
        ModelRequest(
            parts=[
                ToolReturnPart("shell", "a.py", "c-shell"),
                UserPromptPart("steered mid-run"),
            ],
            run_id=run_id,
        ),
        ModelResponse(parts=[TextPart("finished after steer")], run_id=run_id),
    ]
    await store.register_run(
        RunRecord(run_id=run_id, conversation_id="steered", agent_name="py", metadata=meta)
    )
    await store.append_event(
        StepEvent(run_id=run_id, kind="run_started", step_index=0, timestamp=now)
    )
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id=run_id,
            step_index=1,
            state="complete",
            messages=messages,
            conversation_id="steered",
            agent_name="py",
        )
    )
    for step, (cid, name) in enumerate((("c-write", "write_file"), ("c-shell", "shell")), start=1):
        await store.append_event(
            StepEvent(
                run_id=run_id,
                kind="tool_call_started",
                step_index=step,
                timestamp=now,
                tool_call_id=cid,
                tool_name=name,
            )
        )
        await store.record_tool_effect(
            ToolEffectRecord(
                tool_call_id=cid,
                tool_name=name,
                run_id=run_id,
                status="completed",
                started_at=now,
                ended_at=now,
            )
        )

    resolved = await resolve_thread_history(store, "steered")
    assert resolved is not None
    assert resolved[0] == run_id
    assert not any(
        isinstance(m, ModelResponse) and (m.metadata or {}).get(RECOVERY_METADATA_KEY)
        for m in resolved[1]
    )

    await store.append_event(
        StepEvent(
            run_id=run_id,
            kind="tool_call_started",
            step_index=3,
            timestamp=now,
            tool_call_id="c-reused",
            tool_name="read_file",
        )
    )
    await store.record_tool_effect(
        ToolEffectRecord(
            tool_call_id="c-reused",
            tool_name="read_file",
            run_id=run_id,
            status="completed",
            started_at=now,
            ended_at=now,
        )
    )
    with_unrep = await resolve_thread_history(store, "steered")
    assert with_unrep is not None
    assert with_unrep[1][-1].metadata == {
        RECOVERY_RUN_ID_KEY: run_id,
        RECOVERY_METADATA_KEY: "missing_checkpoint",
    }
