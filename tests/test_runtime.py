"""Integration tests for LocalRuntime, CodeMode activity, compaction, Skills, and snapshots."""

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import (
    ActivitySnapshotEvent,
    AssistantMessage,
    BaseEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
    ToolMessage,
    UserMessage,
)
from pydantic_ai import ModelMessage, RunContext
from pydantic_ai.messages import ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, InMemoryStepStore, RunRecord

from py_agent.config import PySettings
from py_agent.core.agent.builder import ParentSteps
from py_agent.core.agent.code_group import edit_pairs
from py_agent.core.session import COMPACTED_TOOL_PLACEHOLDER, LocalRuntime
from py_agent.core.session.agui import _file_activities
from py_agent.core.session.store import summarize_sessions
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, ACTIVITY_CONTEXT_USAGE, RunRequest


async def _collect_events(stream: AsyncIterator[BaseEvent]) -> list[BaseEvent]:
    return [event async for event in stream]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("limit", "expected_tools"), [(None, 51), (2, 1)], ids=["uncapped", "configured"]
)
async def test_per_turn_request_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int | None, expected_tools: int
) -> None:
    if limit is None:
        monkeypatch.delenv("PY_REQUEST_LIMIT", raising=False)
    else:
        monkeypatch.setenv("PY_REQUEST_LIMIT", str(limit))
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    assert settings.request_limit == limit

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        # Honor the harness's final-request wrap-up just as a provider would.
        tool_rounds = len(messages) // 2
        if (info.model_settings or {}).get("tool_choice") == "none" or tool_rounds >= 51:
            yield "Done."
            return
        args = json.dumps({"code": str(tool_rounds)})
        yield {0: DeltaToolCall(name="run_code", json_args=args)}

    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn)) as runtime:
        request = RunRequest(thread_id="long", prompt="Keep working")
        events = await _collect_events(runtime.run_stream(request))
        assert sum(isinstance(ev, ToolCallResultEvent) for ev in events) == expected_tools
        assert any(isinstance(ev, RunFinishedEvent) for ev in events)


@pytest.mark.integration
async def test_local_runtime_executes_code_mode_emits_activities_and_compacts(
    tmp_path: Path,
) -> None:
    (tmp_path / "hello.txt").write_text("hello from py workspace\n" * 32, encoding="utf-8")

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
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

        activities = [ev for ev in turn1 if isinstance(ev, ActivitySnapshotEvent)]
        assert any(ev.activity_type == ACTIVITY_CONTEXT_USAGE for ev in activities)
        assert any(
            ev.activity_type == ACTIVITY_CODE_MODE_TOOL
            and isinstance(ev.content, dict)
            and ev.content.get("toolName") == "read_file"
            for ev in activities
        )

        text_chunks = [ev.delta for ev in turn1 if isinstance(ev, TextMessageContentEvent)]
        assert "".join(text_chunks) == "Read hello.txt successfully."
        assert any(isinstance(ev, RunFinishedEvent) for ev in turn1)

        turn2 = await _collect_events(
            runtime.run_stream(RunRequest(thread_id=thread_id, prompt="And what next?"))
        )
        turn2_text = "".join(ev.delta for ev in turn2 if isinstance(ev, TextMessageContentEvent))
        assert turn2_text == "Follow-up saw 5 messages."

        snapshot = await runtime.load_messages_snapshot(thread_id)
        assert any(isinstance(m, UserMessage) for m in snapshot.messages)
        assert any(isinstance(m, AssistantMessage) for m in snapshot.messages)
        assert any(isinstance(m, ToolMessage) for m in snapshot.messages)

        compacted = await runtime.compact_session(thread_id, keep_recent_messages=2)
        assert compacted.compacted is True
        assert compacted.cleared_tool_returns >= 1

        snapshot_after = await runtime.load_messages_snapshot(thread_id)
        tool_msgs = [m for m in snapshot_after.messages if isinstance(m, ToolMessage)]
        assert any(m.content == COMPACTED_TOOL_PLACEHOLDER for m in tool_msgs)

        second_compact = await runtime.compact_session(thread_id, keep_recent_messages=2)
        assert second_compact.compacted is False

        sessions = await runtime.list_sessions()
        assert len(sessions) == 1
        assert sessions[0].thread_id == thread_id
        assert sessions[0].run_count == 3


@pytest.mark.integration
async def test_local_runtime_discovers_and_renders_workspace_skills(tmp_path: Path) -> None:
    skill_dir = tmp_path / ".py" / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Demo skill for tests.\n---\n\nRun for $ARGUMENTS.\n",
        encoding="utf-8",
    )

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        tool_names = sorted(tool.name for tool in info.function_tools)
        yield ",".join(tool_names)

    settings = PySettings(
        project_trusted=True,
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "sessions.db",
    )
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    assert "demo-skill" in runtime.list_skills()

    summaries = await runtime.list_skill_summaries()
    assert any(item.name == "demo-skill" and item.user_invocable for item in summaries)
    rendered = await runtime.render_skill_prompt("demo-skill", "src/app.py")
    assert "Run for src/app.py." in rendered

    with pytest.raises(LookupError, match="Unknown skill"):
        await runtime.render_skill_prompt("missing-skill")

    async with runtime:
        thread_id = await runtime.new_session()
        events = await _collect_events(
            runtime.run_stream(RunRequest(thread_id=thread_id, prompt="List tools"))
        )
        output = "".join(ev.delta for ev in events if isinstance(ev, TextMessageContentEvent))
        assert "run_code" in output
        assert "shell" not in output
        assert "load_capability" in output


@pytest.mark.integration
async def test_shell_folded_into_code_mode_executes_and_emits_nested_activity(
    tmp_path: Path,
) -> None:
    turn = 0

    async def stream_fn(
        _messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal turn
        turn += 1
        if turn == 1:
            assert sorted(t.name for t in info.function_tools) == ["load_capability", "run_code"]
            assert "async def shell(" in (info.instructions or "")
            code = (
                "import asyncio\n"
                "a, b = await asyncio.gather(\n"
                '    shell(command="echo one"), shell(command="echo two")\n'
                ")\n"
                'print("RESULT:", "one" in a, "two" in b)'
            )
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        else:
            yield "ok"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "fold.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    assert "shell" not in runtime.session_info("s1").tool_names
    assert "run_code" in runtime.session_info("s1").tool_names

    async with runtime:
        events = await _collect_events(
            runtime.run_stream(RunRequest(thread_id="s1", prompt="run parallel shell"))
        )

    nested_events = [
        ev
        for ev in events
        if isinstance(ev, ActivitySnapshotEvent) and ev.activity_type == ACTIVITY_CODE_MODE_TOOL
    ]
    summaries = [str(ev.content.get("summary", "")) for ev in nested_events]
    assert any("shell(echo one)" in s for s in summaries)
    assert any("shell(echo two)" in s for s in summaries)
    results = [ev.content for ev in events if isinstance(ev, ToolCallResultEvent)]
    assert any("RESULT: True True" in str(content) for content in results), events[-1]


@pytest.mark.integration
async def test_shell_can_be_kept_native_via_setting(tmp_path: Path) -> None:
    async def list_stream(
        _messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield ",".join(sorted(t.name for t in info.function_tools))

    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "native.db",
        fold_shell_into_code_mode=False,
    )
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=list_stream))
    assert "shell" in runtime.session_info("s2").tool_names
    async with runtime:
        events = await _collect_events(
            runtime.run_stream(RunRequest(thread_id="s2", prompt="list"))
        )
    output = "".join(ev.delta for ev in events if isinstance(ev, TextMessageContentEvent))
    assert "shell" in output
    assert "run_code" in output


@pytest.mark.integration
async def test_completed_code_mode_edits_are_projected_live_and_on_resume(tmp_path: Path) -> None:
    (tmp_path / "hello.py").write_text("a", encoding="utf-8")
    code = (
        "await read_file(path='hello.py')\n"
        "await edit_file(path='hello.py',old_text='a',new_text='b')\n"
        "await edit_file(path='hello.py',replacements=[{'old_text':'b','new_text':'c'}])\n"
        "await read_file(path='missing.txt')"
    )

    async def stream_fn(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        else:
            yield "done"

    model = FunctionModel(stream_function=stream_fn)
    async with LocalRuntime(PySettings(workspace=tmp_path), model=model) as runtime:
        events = await _collect_events(runtime.run_stream(RunRequest(thread_id="s", prompt="edit")))
        snapshot = await runtime.load_messages_snapshot("s")
    edits = [
        ev.content
        for ev in events
        if isinstance(ev, ActivitySnapshotEvent) and "edits" in ev.content
    ]
    assert [item["edits"] for item in edits] == [
        [{"old_text": "a", "new_text": "b"}],
        [{"old_text": "b", "new_text": "c"}],
    ]
    assert all(item["status"] == "finished" for item in edits)
    result = next(m for m in snapshot.messages if isinstance(m, ToolMessage))
    replay = (result.metadata or {})[ACTIVITY_CODE_MODE_TOOL]
    assert [row["edits"] for row in replay] == [[], *(e["edits"] for e in edits), []]
    assert [row["missing"] for row in replay] == [False] * 3 + [True]
    assert any(
        isinstance(ev, ActivitySnapshotEvent)
        and ev.content.get("status") == "finished"
        and ev.content.get("missing") is True
        and ev.content["summary"] == "read_file(missing.txt)"
        for ev in events
    )


def test_code_mode_annotations_omit_hidden_failed_and_unrelated_arguments() -> None:
    pair = {"old_text": "before", "new_text": "after"}
    args = {"path": "a", **pair, "expected_hash": "omit"}
    call = {"tool_name": "edit_file", "tool_kind": "file_system.edit_file", "args": args}
    assert edit_pairs(None) == []
    assert edit_pairs({"replacements": [args, 1, {}, {"old_text": "a"}]}) == [pair]
    assert _file_activities({}) == []
    assert (
        _file_activities(
            {
                "tool_calls": {
                    "fail": call,
                    "private": {**call, "ui_visibility": "hidden"},
                    "lost": call,
                },
                "tool_returns": {"fail": {"outcome": "failed"}, "private": {"outcome": "success"}},
            }
        )
        == []
    )


@pytest.mark.integration
async def test_session_without_a_checkpoint_has_no_preview() -> None:
    store = InMemoryStepStore()
    await store.register_run(RunRecord(run_id="first", conversation_id="new", agent_name="py"))
    (session,) = await summarize_sessions(store)
    assert session.thread_id == "new"
    assert session.preview is None

    cache: dict[str, str] = {}
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="first",
            step_index=0,
            state="complete",
            messages=[ModelRequest(parts=[UserPromptPart("legacy title")])],
        )
    )
    assert (await summarize_sessions(store, previews=cache))[0].preview == "legacy title"
    assert cache == {"first": "legacy title"}
    assert (await summarize_sessions(store, previews=cache))[0].preview == "legacy title"


@pytest.mark.integration
async def test_run_titles_come_only_from_a_trailing_user_prompt() -> None:
    steps = ParentSteps(store=InMemoryStepStore(), agent_name="py")
    ask, follow_up = ModelRequest(parts=[UserPromptPart("ask")]), UserPromptPart("follow up")
    tool_return = ModelRequest(parts=[ToolReturnPart("read_file", "ok", "call-1")])
    cases: tuple[tuple[list[ModelMessage], dict[str, str]], ...] = (
        ([ask], {"preview": "ask"}),
        ([ask, ModelRequest(parts=[follow_up])], {"latest_prompt": "follow up"}),
        ([ask, tool_return], {}),
    )
    for messages, metadata in cases:
        ctx = RunContext(
            deps=None, model=TestModel(), usage=RunUsage(), messages=messages, run_id="run-1"
        )
        run_steps = await steps.for_run(ctx)
        assert isinstance(run_steps, ParentSteps)
        assert dict(run_steps.metadata) == metadata
