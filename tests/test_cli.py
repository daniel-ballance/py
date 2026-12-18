"""Tests for the headless print and JSON-event CLI adapter."""

import io
import json
from collections.abc import AsyncIterator
from pathlib import Path

from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.cli import run_headless
from py_agent.protocol import RunRequest


async def test_run_headless_text_mode_streams_response(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield "Hello "
        yield "world"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "sessions.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = await run_headless(
        runtime,
        RunRequest(thread_id="cli-test", prompt="Say hello"),
        stdout=stdout,
        stderr=stderr,
    )
    assert code == 0
    assert stdout.getvalue() == "Hello world\n"
    assert stderr.getvalue() == ""


async def test_run_headless_json_mode_emits_ag_ui_jsonl(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield "ok"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "sessions.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    stdout = io.StringIO()

    code = await run_headless(
        runtime,
        RunRequest(thread_id="cli-json", prompt="Ping"),
        json_events=True,
        stdout=stdout,
    )
    assert code == 0
    lines = [json.loads(line) for line in stdout.getvalue().splitlines() if len(line) > 0]
    event_types = [item["type"] for item in lines]
    assert event_types[0] == "RUN_STARTED"
    assert "TEXT_MESSAGE_CONTENT" in event_types
    assert event_types[-1] == "RUN_FINISHED"
