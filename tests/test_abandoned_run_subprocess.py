"""Real subprocess crash and live-writer regression tests for abandoned Code Mode runs."""

from __future__ import annotations

import asyncio
import os
import socket
import sys
from contextlib import suppress
from typing import TYPE_CHECKING, Literal

import pytest
from ag_ui.core import AssistantMessage, ToolMessage
from pydantic_ai.messages import (
    SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.step_persistence import SqliteStepStore, is_provider_valid

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session.recovery import RECOVERY_RUN_ID_KEY
from py_agent.core.session.store import load_thread_history
from py_agent.plugins.tool_activity import CODE_GROUP
from py_agent.protocol import RunRequest

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

WriterMode = Literal["legacy_no_frontier", "no_frontier_with_owner", "frontier_with_owner"]

_CHILD_HARNESS = r"""
import asyncio
import json
import os
import sys
from pathlib import Path
from ag_ui.core import ActivitySnapshotEvent
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai_harness.step_persistence import StepPersistence
from py_agent.config import PySettings
from py_agent.core.agent.builder import ParentSteps
from py_agent.core.session import LocalRuntime
from py_agent.protocol import RunRequest

mode, action, workspace, thread_id, port = (
    sys.argv[1],
    sys.argv[2],
    Path(sys.argv[3]),
    sys.argv[4],
    int(sys.argv[5]),
)
if mode != "frontier_with_owner":
    orig_for_run = ParentSteps.for_run
    async def no_frontier_for_run(self, ctx):
        steps = await orig_for_run(self, ctx)
        if isinstance(steps, ParentSteps):
            steps.capture_frontier = False
        return steps
    ParentSteps.for_run = no_frontier_for_run
if mode == "legacy_no_frontier":
    ParentSteps.before_run = StepPersistence.before_run

hold_snippet = (
    "import socket; "
    f"s = socket.create_connection(('127.0.0.1', {port}), timeout=15); "
    "s.recv(1)"
)
hold_cmd = f'{sys.executable} -c "{hold_snippet}"'
code = (
    "await write_file(path='calc.py', content='x=1')\n"
    "await read_file(path='calc.py')\n"
    f"await shell(command={hold_cmd!r})\n"
)

async def stream_fn(messages, info):
    _ = info
    if len(messages) == 1:
        call = DeltaToolCall(
            name="run_code",
            json_args=json.dumps({"code": code}),
            tool_call_id="call_code_1",
        )
        yield {0: call}
    else:
        yield "finished"

async def main():
    settings = PySettings(workspace=workspace, no_plugins=True, reasoning_effort=False)
    model = FunctionModel(stream_function=stream_fn)
    async with LocalRuntime(settings, model=model) as runtime:
        req = RunRequest(thread_id=thread_id, prompt="write calc.py")
        async for event in runtime.run_stream(req):
            if (
                isinstance(event, ActivitySnapshotEvent)
                and event.content.get("toolName") == "shell"
                and event.content.get("status") == "started"
            ):
                if action == "crash":
                    os._exit(17)
                print("READY", flush=True)

asyncio.run(main())
"""


async def _collect_store_counts(
    store: SqliteStepStore, thread_id: str
) -> tuple[int, int, int, int]:
    runs = await store.list_runs(conversation_id=thread_id)
    events = 0
    unresolved = 0
    snapshots = 0
    for record in runs:
        events += len(await store.list_events(run_id=record.run_id))
        unresolved += len(await store.list_unresolved_tool_effects(run_id=record.run_id))
        if await store.latest_snapshot(run_id=record.run_id, include_interrupted=True) is not None:
            snapshots += 1
    return len(runs), snapshots, events, unresolved


def _child_env(py_home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PY_HOME"] = str(py_home)
    return env


def _response_texts(history: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for msg in history
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, TextPart)
    ]


async def _run_crashing_child(
    mode: WriterMode, workspace: Path, py_home: Path, thread_id: str
) -> tuple[int, str]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as gate:
        gate.bind(("127.0.0.1", 0))
        gate.listen(1)
        port = gate.getsockname()[1]
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            _CHILD_HARNESS,
            mode,
            "crash",
            str(workspace),
            thread_id,
            str(port),
            env=_child_env(py_home),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.timeout(20):
                _stdout, stderr = await proc.communicate()
            return proc.returncode or 0, stderr.decode(errors="replace")
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            with suppress(OSError):
                gate.close()


async def _assert_pre_recovery_store(
    store: SqliteStepStore, thread_id: str, mode: WriterMode
) -> str:
    runs = await store.list_runs(conversation_id=thread_id)
    assert len(runs) == 1
    run_id = runs[0].run_id
    unresolved = await store.list_unresolved_tool_effects(run_id=run_id)
    assert [effect.tool_name for effect in unresolved] == ["run_code"]
    events = await store.list_events(run_id=run_id)
    assert not any(event.kind in {"run_completed", "run_failed"} for event in events)
    complete_snap = await store.latest_snapshot(run_id=run_id)
    any_snap = await store.latest_snapshot(run_id=run_id, include_interrupted=True)
    if mode == "frontier_with_owner":
        assert complete_snap is not None
        assert not any(isinstance(msg, ModelResponse) for msg in complete_snap.messages)
        assert any_snap is not None
        assert any_snap.state == "interrupted"
    else:
        assert complete_snap is None
        assert any_snap is None
    return run_id


def _assert_recovered_history(history: list[ModelMessage], run_id: str, mode: WriterMode) -> None:
    assert len(history) > 0
    assert is_provider_valid(history)
    notices = _response_texts(history)
    assert len(notices) == 1
    notice = notices[0]
    assert notice.startswith("[Py recovery] ")
    assert "unknown which nested calls" in notice
    assert "did not re-run" in notice
    if mode == "legacy_no_frontier":
        assert "The earlier writer may still be running or may have been interrupted." in notice
    else:
        assert "was interrupted before a result was saved." in notice
    tagged = [
        msg
        for msg in history
        if isinstance(msg, ModelResponse)
        and (msg.metadata or {}).get(RECOVERY_RUN_ID_KEY) == run_id
    ]
    assert len(tagged) == 1
    if mode == "frontier_with_owner":
        _assert_frontier_parts(history)


def _assert_frontier_parts(history: list[ModelMessage]) -> None:
    calls = [
        part
        for msg in history
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    returns = [
        part
        for msg in history
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert len(calls) == 1
    assert calls[0].tool_name == "run_code"
    assert calls[0].tool_call_id == "call_code_1"
    assert "write_file(path='calc.py'" in calls[0].args_as_json_str()
    assert len(returns) == 1
    assert returns[0].tool_call_id == "call_code_1"
    assert returns[0].outcome == "interrupted"
    assert returns[0].metadata == {SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True}
    assert CODE_GROUP not in returns[0].metadata


@pytest.mark.integration
@pytest.mark.parametrize(
    "mode",
    ["legacy_no_frontier", "no_frontier_with_owner", "frontier_with_owner"],
)
async def test_hard_exit_during_run_code_recovers_honestly_without_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: WriterMode
) -> None:
    workspace, py_home = tmp_path / "workspace", tmp_path / "py_home"
    workspace.mkdir()
    py_home.mkdir()
    monkeypatch.setenv("PY_HOME", str(py_home))
    thread_id = f"crash-{mode}"

    exit_code, stderr_text = await _run_crashing_child(mode, workspace, py_home, thread_id)
    assert exit_code == 17, stderr_text
    assert (workspace / "calc.py").read_text() == "x=1"

    settings = PySettings(workspace=workspace, no_plugins=True, reasoning_effort=False)
    store = SqliteStepStore(database=settings.resolved_session_db)
    run_id = await _assert_pre_recovery_store(store, thread_id, mode)

    before_counts = await _collect_store_counts(store, thread_id)
    history = await load_thread_history(store, thread_id)
    assert history is not None
    _assert_recovered_history(history, run_id, mode)
    assert await load_thread_history(store, thread_id) == history
    assert await _collect_store_counts(store, thread_id) == before_counts

    (workspace / "calc.py").write_text("sentinel=99")
    seen_histories: list[list[ModelMessage]] = []

    async def next_turn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        _ = info
        seen_histories.append(list(messages))
        yield "acknowledged recovery"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=next_turn)) as reopened:
        snapshot = await reopened.load_messages_snapshot(thread_id)
        assistant_texts = [
            msg.content
            for msg in snapshot.messages
            if isinstance(msg, AssistantMessage) and msg.content is not None
        ]
        assert any("[Py recovery]" in text for text in assistant_texts)
        if mode == "frontier_with_owner":
            tool_msgs = [msg for msg in snapshot.messages if isinstance(msg, ToolMessage)]
            assert len(tool_msgs) == 1
            assert (tool_msgs[0].metadata or {}).get("py.tool_outcome") == "interrupted"
            assert CODE_GROUP not in (tool_msgs[0].metadata or {})
        assert await _collect_store_counts(store, thread_id) == before_counts
        assert (workspace / "calc.py").read_text() == "sentinel=99"
        async for _ in reopened.run_stream(
            RunRequest(thread_id=thread_id, prompt="continue safely")
        ):
            pass

    assert (workspace / "calc.py").read_text() == "sentinel=99"
    assert len(seen_histories) == 1
    assert any("[Py recovery]" in text for text in _response_texts(seen_histories[0]))
    assert "continue safely" in str(seen_histories[0][-1])

    all_runs = await store.list_runs(conversation_id=thread_id)
    assert len(all_runs) == 2
    assert await store.list_unresolved_tool_effects(run_id=all_runs[-1].run_id) == []

    reopened_history = await load_thread_history(store, thread_id)
    assert reopened_history is not None
    assert sum("[Py recovery]" in text for text in _response_texts(reopened_history)) == 1


@pytest.mark.integration
async def test_live_subprocess_writer_is_not_flagged_until_it_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, py_home = tmp_path / "workspace", tmp_path / "py_home"
    workspace.mkdir()
    py_home.mkdir()
    monkeypatch.setenv("PY_HOME", str(py_home))
    thread_id = "live-writer"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as gate:
        gate.bind(("127.0.0.1", 0))
        gate.listen(1)
        port = gate.getsockname()[1]
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            _CHILD_HARNESS,
            "frontier_with_owner",
            "hold",
            str(workspace),
            thread_id,
            str(port),
            env=_child_env(py_home),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        conn: socket.socket | None = None
        try:
            assert proc.stdout is not None
            assert proc.stderr is not None
            async with asyncio.timeout(20):
                line = await proc.stdout.readline()
            if line.decode().strip() != "READY":
                stderr_text = (await proc.stderr.read()).decode(errors="replace")
                pytest.fail(f"Child exited before READY (rc={proc.returncode}): {stderr_text}")
            gate.settimeout(5)
            with suppress(TimeoutError):
                conn, _ = await asyncio.to_thread(gate.accept)

            settings = PySettings(workspace=workspace, no_plugins=True, reasoning_effort=False)
            store = SqliteStepStore(database=settings.resolved_session_db)
            assert await load_thread_history(store, thread_id) is None
            model = FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")]))
            async with LocalRuntime(settings, model=model) as reader:
                live_snap = await reader.load_messages_snapshot(thread_id)
                assert live_snap.messages == []
        finally:
            if conn is not None:
                with suppress(OSError):
                    conn.close()
            if proc.returncode is None:
                proc.kill()
            await proc.wait()

    settings = PySettings(workspace=workspace, no_plugins=True, reasoning_effort=False)
    store = SqliteStepStore(database=settings.resolved_session_db)
    recovered = await load_thread_history(store, thread_id)
    assert recovered is not None
    assert is_provider_valid(recovered)
    assert any("[Py recovery]" in text for text in _response_texts(recovered))
