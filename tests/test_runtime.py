"""Integration tests for LocalRuntime, CodeMode, Skills, and SQLite StepPersistence."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import (
    BaseEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
)
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.protocol import RunRequest


async def _collect_events(stream: AsyncIterator[BaseEvent]) -> list[BaseEvent]:
    return [event async for event in stream]


@pytest.mark.integration
async def test_local_runtime_executes_code_mode_and_persists_multi_turn_history(
    tmp_path: Path,
) -> None:
    (tmp_path / "hello.txt").write_text("hello from py workspace\n", encoding="utf-8")
    seen_message_counts: list[int] = []

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        seen_message_counts.append(len(messages))
        if len(messages) == 1:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args='{"code": "await read_file(path=\'hello.txt\')"}',
                )
            }
            return
        if len(messages) == 3:
            yield "Read hello.txt successfully."
            return
        yield f"Follow-up saw {len(messages)} messages."

    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "sessions.db",
        reasoning_effort="low",
    )
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))

    async with runtime:
        thread_id = await runtime.new_session()
        turn1 = await _collect_events(
            runtime.run_stream(RunRequest(thread_id=thread_id, prompt="Read hello.txt"))
        )
        assert any(isinstance(ev, RunStartedEvent) for ev in turn1)
        assert any(
            isinstance(ev, ToolCallStartEvent) and ev.tool_call_name == "run_code" for ev in turn1
        )
        tool_results = [ev for ev in turn1 if isinstance(ev, ToolCallResultEvent)]
        assert len(tool_results) == 1
        assert "hello from py workspace" in tool_results[0].content
        text_chunks = [ev.delta for ev in turn1 if isinstance(ev, TextMessageContentEvent)]
        assert "".join(text_chunks) == "Read hello.txt successfully."
        assert any(isinstance(ev, RunFinishedEvent) for ev in turn1)

        turn2 = await _collect_events(
            runtime.run_stream(RunRequest(thread_id=thread_id, prompt="And what next?"))
        )
        turn2_text = "".join(ev.delta for ev in turn2 if isinstance(ev, TextMessageContentEvent))
        assert turn2_text == "Follow-up saw 5 messages."

        sessions = await runtime.list_sessions()
        assert len(sessions) == 1
        assert sessions[0].thread_id == thread_id
        assert sessions[0].run_count == 2


@pytest.mark.integration
async def test_local_runtime_discovers_workspace_skills(tmp_path: Path) -> None:
    skill_dir = tmp_path / ".py" / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Demo skill for tests.\n---\n\nUse demo steps.\n",
        encoding="utf-8",
    )

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        tool_names = sorted(tool.name for tool in info.function_tools)
        yield ",".join(tool_names)

    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "sessions.db",
    )
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    assert "demo-skill" in runtime.list_skills()

    async with runtime:
        thread_id = await runtime.new_session()
        events = await _collect_events(
            runtime.run_stream(RunRequest(thread_id=thread_id, prompt="List tools"))
        )
        output = "".join(ev.delta for ev in events if isinstance(ev, TextMessageContentEvent))
        assert "run_code" in output
        assert "shell" in output
        assert "load_capability" in output
