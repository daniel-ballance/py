"""Tests for live-writer exclusion, dead subprocess crash recovery, and liveness failure modes."""

import asyncio
import os
import socket
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from ag_ui.core import ToolMessage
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
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    SqliteStepStore,
    StepEvent,
    is_provider_valid,
)

from py_agent.config import PySettings
from py_agent.core.agent import ownership
from py_agent.core.agent.ownership import OWNER_HOST_KEY, OWNER_PID_KEY, owner_state
from py_agent.core.session import LocalRuntime, create_step_store, load_thread_history
from py_agent.core.session.recovery_effects import CODE_MODE_CAVEAT
from py_agent.protocol import RECOVERY_METADATA_KEY, ConcurrentRunError, RunRequest

_CRASH_CHILD = """
import asyncio
import json
import os
from pathlib import Path
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.protocol import RunRequest

async def main() -> None:
    ws = Path(os.environ["PY_CRASH_WS"])
    db = Path(os.environ["PY_CRASH_DB"])
    code = (
        "await write_file(path='written.txt', content='persisted before crash')\\n"
        "await read_file(path='written.txt')\\n"
    )

    async def stream(messages, info):
        yield {
            0: DeltaToolCall(
                name="run_code",
                json_args=json.dumps({"code": code}),
                tool_call_id="crash-code-1",
            )
        }

    settings = PySettings(workspace=ws, session_db=db, enabled_plugins=())
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream))
    orig = runtime._step_store.record_tool_effect

    async def crash_mid_tool(effect):
        await orig(effect)
        if effect.tool_name == "write_file" and effect.status == "completed":
            os._exit(42)

    runtime._step_store.record_tool_effect = crash_mid_tool
    async with runtime:
        async for _ in runtime.run_stream(RunRequest(thread_id="crash-thread", prompt="write it")):
            pass

asyncio.run(main())
"""


async def _verify_live_writer_exclusion(tmp_path: Path) -> None:
    db = tmp_path / "sessions.db"
    settings = PySettings(workspace=tmp_path, session_db=db, enabled_plugins=())
    entered = asyncio.Event()
    release = asyncio.Event()
    turn_counter = 0

    async def writer_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal turn_counter
        _ = messages, info
        turn_counter += 1
        if turn_counter == 1:
            yield "turn-1-ok"
            return
        entered.set()
        await release.wait()
        yield "turn-2-ok"

    writer_a = LocalRuntime(settings, model=FunctionModel(stream_function=writer_stream))
    writer_b = LocalRuntime(settings, model=FunctionModel(stream_function=writer_stream))
    async with writer_a, writer_b:
        async for _ in writer_a.run_stream(RunRequest(thread_id="shared", prompt="first")):
            pass

        async def run_second() -> None:
            async for _ in writer_a.run_stream(RunRequest(thread_id="shared", prompt="second")):
                pass

        task = asyncio.create_task(run_second())
        await asyncio.wait_for(entered.wait(), timeout=5)

        snapshot = await writer_b.load_messages_snapshot("shared")
        contents = [str(getattr(m, "content", "")) for m in snapshot.messages]
        assert "turn-1-ok" in contents
        assert "second" not in contents
        assert not any("interrupted" in c for c in contents)

        with pytest.raises(ConcurrentRunError):
            async for _ in writer_a.run_stream(RunRequest(thread_id="shared", prompt="same-rt")):
                pass

        release.set()
        await asyncio.wait_for(task, timeout=5)


@pytest.mark.integration
async def test_live_writer_exclusion_and_dead_subprocess_crash_recovery(tmp_path: Path) -> None:
    await _verify_live_writer_exclusion(tmp_path)

    crash_ws = tmp_path / "crash-ws"
    crash_ws.mkdir()
    crash_db = tmp_path / "crash.db"
    env = {**os.environ, "PY_CRASH_WS": str(crash_ws), "PY_CRASH_DB": str(crash_db)}
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _CRASH_CHILD,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=30)
    assert proc.returncode == 42, stderr_bytes.decode()
    assert (crash_ws / "written.txt").read_text(encoding="utf-8") == "persisted before crash"

    store = SqliteStepStore(database=crash_db)
    assert len(await store.list_runs(conversation_id="crash-thread")) == 1

    seen_histories: list[list[ModelMessage]] = []

    async def followup_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = info
        seen_histories.append(list(messages))
        yield "checked state and continued"

    crash_settings = PySettings(workspace=crash_ws, session_db=crash_db, enabled_plugins=())
    async with LocalRuntime(
        crash_settings, model=FunctionModel(stream_function=followup_stream)
    ) as resumed:
        snap1 = await resumed.load_messages_snapshot("crash-thread")
        snap2 = await resumed.load_messages_snapshot("crash-thread")
        norm1 = [{k: v for k, v in m.model_dump().items() if k != "id"} for m in snap1.messages]
        norm2 = [{k: v for k, v in m.model_dump().items() if k != "id"} for m in snap2.messages]
        assert norm1 == norm2
        assert len(await store.list_runs(conversation_id="crash-thread")) == 1

        async for _ in resumed.run_stream(
            RunRequest(thread_id="crash-thread", prompt="what happened?")
        ):
            pass

    assert len(seen_histories) == 1
    assert is_provider_valid(seen_histories[0])
    recovered_returns = [
        part
        for msg in seen_histories[0]
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.tool_call_id == "crash-code-1"
    ]
    assert len(recovered_returns) == 1
    assert recovered_returns[0].metadata == {SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True}
    assert CODE_MODE_CAVEAT in str(recovered_returns[0].content)
    assert "step 1: completed (output unavailable)" in str(recovered_returns[0].content)
    snap_tool = next(m for m in snap1.messages if isinstance(m, ToolMessage))
    assert (snap_tool.metadata or {}).get(RECOVERY_METADATA_KEY) == "unknown"


@pytest.mark.integration
async def test_indeterminate_liveness_fails_closed_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = create_step_store(PySettings(workspace=tmp_path, session_db=tmp_path / "indet.db"))
    now = datetime.now(UTC)

    await store.register_run(RunRecord(run_id="base", conversation_id="t", agent_name="py"))
    await store.append_event(
        StepEvent(run_id="base", kind="run_completed", step_index=0, timestamp=now)
    )
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="base",
            step_index=0,
            state="complete",
            messages=[
                ModelRequest(parts=[UserPromptPart("settled")]),
                ModelResponse(parts=[TextPart("ok")]),
            ],
        )
    )

    unconfirmed_cases = [
        ("bad-pid", {OWNER_PID_KEY: "not-a-pid", OWNER_HOST_KEY: socket.gethostname()}),
        ("zero-pid", {OWNER_PID_KEY: "0", OWNER_HOST_KEY: socket.gethostname()}),
        ("missing-pid", {OWNER_HOST_KEY: socket.gethostname()}),
    ]
    for run_id, meta in unconfirmed_cases:
        rec = RunRecord(run_id=run_id, conversation_id="unconf", agent_name="py", metadata=meta)
        assert await owner_state(rec) == "unconfirmed"

    foreign_rec = RunRecord(
        run_id="foreign-host",
        conversation_id="t",
        agent_name="py",
        metadata={OWNER_PID_KEY: "999999", OWNER_HOST_KEY: "other-host.invalid"},
    )
    await store.register_run(foreign_rec)
    await store.append_event(
        StepEvent(run_id="foreign-host", kind="run_started", step_index=0, timestamp=now)
    )
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="foreign-host",
            step_index=1,
            state="interrupted",
            messages=[
                ModelRequest(parts=[UserPromptPart("uncertain")]),
                ModelResponse(parts=[ToolCallPart("shell", {"command": "id"}, tool_call_id="u1")]),
            ],
        )
    )
    assert await owner_state(foreign_rec) == "active"

    probe_rec = RunRecord(
        run_id="probe-err",
        conversation_id="t",
        agent_name="py",
        metadata={OWNER_PID_KEY: "999999", OWNER_HOST_KEY: socket.gethostname()},
    )

    def boom(pid: int, *, since: datetime) -> bool:
        _ = pid, since
        msg = "procfs unavailable"
        raise OSError(msg)

    monkeypatch.setattr(ownership, "process_running", boom)
    assert await owner_state(probe_rec, probe=boom) == "active"

    history = await load_thread_history(store, "t")
    assert history is not None
    assert len(history) == 2
    assert isinstance(history[-1], ModelResponse)
    assert isinstance(history[-1].parts[0], TextPart)
    assert history[-1].parts[0].content == "ok"

    async def ok_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = messages, info
        yield "unblocked"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / "indet.db", enabled_plugins=())
    async with LocalRuntime(settings, model=FunctionModel(stream_function=ok_stream)) as rt:
        events = [e async for e in rt.run_stream(RunRequest(thread_id="t", prompt="next"))]
        assert len(events) > 0


@pytest.mark.integration
async def test_live_external_process_owner_skips_reconciliation_without_blocking(
    tmp_path: Path,
) -> None:
    proc = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(30)")
    try:
        store = InMemoryStepStore()
        now = datetime.now(UTC)
        await store.register_run(
            RunRecord(run_id="settled", conversation_id="ext", agent_name="py")
        )
        await store.append_event(
            StepEvent(run_id="settled", kind="run_completed", step_index=0, timestamp=now)
        )
        await store.save_snapshot(
            ContinuableSnapshot(
                run_id="settled",
                step_index=0,
                state="complete",
                messages=[
                    ModelRequest(parts=[UserPromptPart("before")]),
                    ModelResponse(parts=[TextPart("settled-reply")]),
                ],
            )
        )
        rec = RunRecord(
            run_id="live-ext",
            conversation_id="ext",
            agent_name="py",
            metadata={OWNER_PID_KEY: str(proc.pid), OWNER_HOST_KEY: socket.gethostname()},
        )
        await store.register_run(rec)
        await store.append_event(
            StepEvent(run_id="live-ext", kind="run_started", step_index=0, timestamp=now)
        )
        await store.save_snapshot(
            ContinuableSnapshot(
                run_id="live-ext",
                step_index=1,
                state="interrupted",
                messages=[
                    ModelRequest(parts=[UserPromptPart("in-flight")]),
                    ModelResponse(
                        parts=[ToolCallPart("shell", {"command": "sleep 30"}, tool_call_id="e1")]
                    ),
                ],
            )
        )
        assert await owner_state(rec) == "active"

        history = await load_thread_history(store, "ext")
        assert history is not None
        assert len(history) == 2
        assert isinstance(history[-1], ModelResponse)
        assert isinstance(history[-1].parts[0], TextPart)
        assert history[-1].parts[0].content == "settled-reply"

        settings = PySettings(workspace=tmp_path, enabled_plugins=())

        async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            _ = messages, info
            yield "allowed"

        async with LocalRuntime(
            settings, model=FunctionModel(stream_function=reply), step_store=store
        ) as rt:
            events = [e async for e in rt.run_stream(RunRequest(thread_id="ext", prompt="next"))]
            assert len(events) > 0
    finally:
        proc.terminate()
        await asyncio.wait_for(proc.wait(), timeout=5)
