"""Headless Textual Pilot tests for PyApp, hydration, compaction, skills, and palette."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Self

import pytest
from ag_ui.core import (
    ActivitySnapshotEvent,
    BaseEvent,
    MessagesSnapshotEvent,
    ReasoningMessageContentEvent,
    ReasoningMessageEndEvent,
    ReasoningMessageStartEvent,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextPart,
    ToolCallResultEvent,
    ToolCallStartEvent,
)
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp, PyCommandProvider
from py_agent.interfaces.tui.transcript.thinking_view import ThinkingBlock
from py_agent.interfaces.tui.transcript.widgets import (
    AssistantMessageView,
    Composer,
    StatusBar,
    SystemNoticeCard,
    ToolCallCard,
    UserMessageCard,
    format_tool_args_markdown,
    format_tool_result_content,
    truncate_preview,
)
from py_agent.plugins import (
    PluginContext,
    PluginRegistry,
    PyPlugin,
    SlashCommand,
    TuiExtension,
    register_builtin_plugins,
)
from py_agent.protocol import (
    ACTIVITY_CODE_MODE_TOOL,
    ACTIVITY_CONTEXT_USAGE,
    CompactionSummary,
    ForkResult,
    ModelCatalogEntry,
    ReloadSummary,
    RunRequest,
    SessionInfo,
    SessionSummary,
    SkillSummary,
)


class StatusAndCommandPlugin(PyPlugin):
    """Test plugin supplying a custom slash command and status item to the TUI."""

    name = "tui-demo"

    def tui_extension(self, ctx: PluginContext) -> TuiExtension:
        _ = ctx
        return TuiExtension(
            commands=[
                SlashCommand(
                    name="greet",
                    description="Greet the given name.",
                    handler=lambda arg: f"Hello, {arg or 'Py'}!",
                )
            ],
            status_items=[lambda: "plugin:active"],
        )


class _ScriptedRuntime:
    """Deterministic AG-UI runtime for exercising reasoning, error, and activity UI paths."""

    def __init__(self, events: list[BaseEvent]) -> None:
        self._events = events
        self.cancelled_threads: list[str] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb, /) -> None:
        return None

    def session_info(self, thread_id: str) -> SessionInfo:
        return SessionInfo(
            thread_id=thread_id,
            model="scripted:test",
            workspace="scripted-workspace",
            skills_count=0,
            tool_names=["run_code", "shell"],
        )

    async def run_stream(self, _request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        for event in self._events:
            yield event

    async def steer(self, thread_id: str, request: object) -> bool:
        _ = thread_id, request
        return False

    def cancel(self, thread_id: str) -> bool:
        self.cancelled_threads.append(thread_id)
        return True

    async def list_sessions(self) -> list[SessionSummary]:
        return [SessionSummary(thread_id="custom-thread-42", run_count=1)]

    async def new_session(self) -> str:
        return "scripted-session"

    async def load_messages_snapshot(self, thread_id: str) -> MessagesSnapshotEvent:
        _ = thread_id
        return MessagesSnapshotEvent(messages=[])

    async def compact_session(
        self,
        thread_id: str,
        *,
        keep_recent_messages: int | None = None,
        focus: str | None = None,
        model_override: str | None = None,
        fast_mode: bool | None = None,
    ) -> CompactionSummary:
        _ = keep_recent_messages, focus, model_override, fast_mode
        return CompactionSummary(
            thread_id=thread_id,
            messages_before=0,
            messages_after=0,
            cleared_tool_returns=0,
            compacted=False,
        )

    async def fork_session(
        self,
        thread_id: str,
        *,
        run_id: str | None = None,
        label: str | None = None,
    ) -> ForkResult:
        _ = (run_id, label)
        msg = f"No checkpoint found for '{thread_id}'."
        raise LookupError(msg)

    def list_skills(self) -> list[str]:
        return []

    async def list_skill_summaries(self) -> list[SkillSummary]:
        return []

    async def render_skill_prompt(self, skill_name: str, arguments: str = "") -> str:
        _ = arguments
        msg = f"Unknown skill: {skill_name}"
        raise LookupError(msg)

    @property
    def catalog(self) -> Self:
        return self

    async def list_models(self) -> list[ModelCatalogEntry]:
        return []

    async def rename_session(self, thread_id: str, label: str) -> SessionSummary:
        return SessionSummary(thread_id=thread_id, run_count=0, label=label)

    async def delete_session(self, thread_id: str) -> bool:
        _ = thread_id
        return True

    async def reload(self) -> ReloadSummary:
        return ReloadSummary(skills_count=0, agents_count=0, models_count=0, model="scripted:test")


async def _wait_until_idle(app: PyApp) -> None:
    async with asyncio.timeout(5.0):
        if app._active_task is not None:
            await app._active_task


def test_format_tool_args_result_and_truncate_preview() -> None:
    code_md = format_tool_args_markdown("run_code", '{"code": "x = 1 + 1\\nx"}')
    assert code_md.startswith("```python\n")
    assert "x = 1 + 1" in code_md

    shell_md = format_tool_args_markdown("shell", '{"command": "echo hi"}')
    assert shell_md.startswith("```bash\n")

    assert format_tool_result_content("plain") == "plain"
    assert format_tool_result_content([TextPart(text="line1"), TextPart(text="line2")]) == (
        "line1\nline2"
    )

    assert truncate_preview("short", limit=10) == "short"
    truncated = truncate_preview("a" * 20, limit=5)
    assert "15 chars omitted" in truncated


@pytest.mark.tui
async def test_tui_streams_code_mode_nested_activity_and_context_gauge(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("textual pilot ok\n", encoding="utf-8")

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args='{"code": "await read_file(path=\'note.txt\')"}',
                )
            }
            return
        yield "Found note: "
        yield "textual pilot ok."

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "sessions.db")
    plugins = PluginRegistry([StatusAndCommandPlugin()])
    runtime = LocalRuntime(
        settings,
        plugins=plugins,
        model=FunctionModel(stream_function=stream_fn),
    )
    app = PyApp(runtime, settings, plugins=plugins)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("Read note.txt")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()

        user_cards = list(app.query(UserMessageCard))
        tool_cards = list(app.query(ToolCallCard))
        assistant_views = list(app.query(AssistantMessageView))
        status_text = str(app.query_one("#status-bar", StatusBar).render())

        assert len(user_cards) == 1
        assert [card.tool_name for card in tool_cards] == ["run_code", "read_file"]
        assert "(done)" in str(tool_cards[0].title)
        assert "✓ read note.txt" in str(tool_cards[1]._header_view.render())
        assert len(assistant_views) == 1
        assert assistant_views[0].full_text == "Found note: textual pilot ok."
        assert "plugin:active" in status_text
        assert "(auto)" in status_text


@pytest.mark.tui
async def test_tui_hydrates_resumed_session_compacts_and_invokes_skill(tmp_path: Path) -> None:
    skill_dir = tmp_path / ".py" / "skills" / "check-repo"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        (
            "---\n"
            "name: check-repo\n"
            "description: Inspect repository health.\n"
            "---\n\n"
            "Check $ARGUMENTS.\n"
        ),
        encoding="utf-8",
    )
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    seen_prompts: list[str] = []

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        last_part = messages[-1].parts[0]
        if hasattr(last_part, "content") and isinstance(last_part.content, str):
            seen_prompts.append(last_part.content)
        if len(messages) == 1:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args='{"code": "await read_file(path=\'a.txt\')"}',
                )
            }
            return
        yield "Turn complete."

    settings = PySettings(
        project_trusted=True, workspace=tmp_path, session_db=tmp_path / ".py" / "hydrate.db"
    )
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)

    async with app.run_test(size=(110, 34)) as pilot:
        first_session = app._turn_state.session_id
        composer = app.query_one("#composer", Composer)

        composer.load_text("Read a.txt")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()

        composer.load_text("/skill:check-repo tests/")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()
        assert any("Check tests/." in prompt for prompt in seen_prompts)

        composer.load_text("/compact")
        await pilot.press("enter")
        await pilot.pause()

        composer.load_text("/new")
        await pilot.press("enter")
        await pilot.pause()
        assert app._turn_state.session_id != first_session
        assert len(list(app.query(UserMessageCard))) == 0

        composer.load_text(f"/resume {first_session}")
        await pilot.press("enter")
        await pilot.pause()
        assert app._turn_state.session_id == first_session
        assert len(list(app.query(UserMessageCard))) >= 2
        assert len(list(app.query(ToolCallCard))) >= 1
        assert len(list(app.query(AssistantMessageView))) >= 2

        await _check_palette(app, first_session)


async def _check_palette(app: PyApp, first_session: str) -> None:
    provider = PyCommandProvider(app.screen)
    commands = [hit.text async for hit in provider.discover()]
    assert "Switch model" in commands
    assert "Resume session picker" in commands
    assert all(not cmd.discover for cmd in app.get_system_commands(app.screen))
    prompts = [hit async for hit in provider.search("Read a.txt")]
    assert any("Read a.txt" in str(hit.text) for hit in prompts)
    skill_hits = [hit async for hit in provider.search("check-repo")]
    session_hits = [hit async for hit in provider.search(first_session)]
    assert len(skill_hits) >= 1
    assert len(session_hits) >= 1


@pytest.mark.tui
async def test_tui_slash_commands_and_plugin_commands(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield "unused"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "sessions.db")
    plugins = PluginRegistry([StatusAndCommandPlugin()])
    register_builtin_plugins(plugins, ("skills",))
    runtime = LocalRuntime(
        settings,
        plugins=plugins,
        model=FunctionModel(stream_function=stream_fn),
    )
    app = PyApp(runtime, settings, plugins=plugins)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("/greet Dan")
        await pilot.press("enter")
        await pilot.pause()

        composer.load_text("/model openai-codex:gpt-6.3-astra")
        await pilot.press("enter")
        await pilot.pause()

        composer.load_text("/help")
        await pilot.press("enter")
        await pilot.pause()

        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert any("Hello, Dan!" in text for text in notices)
        assert any("Switched model to: openai-codex:gpt-6.3-astra" in text for text in notices)
        assert any("/greet" in text for text in notices)
        assert any("/compact" in text for text in notices)
        assert any("/skill:" in text for text in notices)


@pytest.mark.tui
async def test_tui_exports_valid_svg_across_compact_and_wide_viewports(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield "Rendered cleanly."

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "svg.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))

    for size in ((80, 24), (120, 40)):
        app = PyApp(runtime, settings)
        async with app.run_test(size=size) as pilot:
            composer = app.query_one("#composer", Composer)
            composer.load_text("Hi")
            await pilot.press("enter")
            await pilot.pause()
            await _wait_until_idle(app)
            await pilot.pause()
            svg = app.export_screenshot(title=f"py-{size[0]}x{size[1]}")
            assert "<svg" in svg
            assert "Rendered" in svg


@pytest.mark.tui
async def test_tui_renders_reasoning_drawer_error_card_and_context_activity(tmp_path: Path) -> None:
    events: list[BaseEvent] = [
        RunStartedEvent(thread_id="s1", run_id="r1"),
        ActivitySnapshotEvent(
            message_id="act-ctx",
            activity_type=ACTIVITY_CONTEXT_USAGE,
            content={"usedTokens": 42_000, "windowTokens": 100_000, "fraction": 0.42},
        ),
        ReasoningMessageStartEvent(message_id="rm1", role="reasoning"),
        ReasoningMessageContentEvent(message_id="rm1", delta="Inspecting [bracket] tokens"),
        ReasoningMessageEndEvent(message_id="rm1"),
        RunErrorEvent(message="Synthetic failure [code]"),
        RunFinishedEvent(thread_id="s1", run_id="r1"),
    ]
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "err.db")
    app = PyApp(_ScriptedRuntime(events), settings)

    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("Fix list[int] bug")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()

        thinking_blocks = list(app.query(ThinkingBlock))
        assert len(thinking_blocks) == 1
        assert "Inspecting [bracket] tokens" in str(thinking_blocks[0].render())
        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert any("Synthetic failure [code]" in text for text in notices)
        assert "42.0%/100k (auto)" in str(app.query_one("#status-bar", StatusBar).render())

        composer.load_text("/resume custom-thread-42")
        await pilot.press("enter")
        await pilot.pause()
        assert app._turn_state.session_id == "custom-thread-42"

        composer.load_text("/clear")
        await pilot.press("enter")
        await pilot.pause()
        assert len(list(app.query(SystemNoticeCard))) == 0


@pytest.mark.tui
async def test_early_nested_activity_preserves_edit_details_until_card_mounts(
    tmp_path: Path,
) -> None:
    events: list[BaseEvent] = [
        RunStartedEvent(thread_id="s", run_id="r"),
        ActivitySnapshotEvent(
            message_id="edit",
            activity_type=ACTIVITY_CODE_MODE_TOOL,
            content={
                "summary": "edit_file(f.py)",
                "status": "finished",
                "edits": [{"old_text": "x", "new_text": "y"}],
            },
        ),
        ToolCallStartEvent(tool_call_id="c", tool_call_name="run_code"),
        ToolCallResultEvent(message_id="result", tool_call_id="c", content="Edited f.py."),
        RunFinishedEvent(thread_id="s", run_id="r"),
    ]
    app = PyApp(_ScriptedRuntime(events), PySettings(workspace=tmp_path))
    async with app.run_test() as pilot:
        app.query_one(Composer).load_text("Change x to y")
        await pilot.press("enter")
        await _wait_until_idle(app)
        card = app.query_one(ToolCallCard)
        assert "edit f.py\n-x\n+y" in str(card._activity_view.render())


@pytest.mark.tui
async def test_same_length_compaction_confirms_context_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _ScriptedRuntime([])
    result = CompactionSummary(
        thread_id="s", messages_before=16, messages_after=16, cleared_tool_returns=0, compacted=True
    )

    async def compact(_thread_id: str, **_options: object) -> CompactionSummary:
        return result

    monkeypatch.setattr(runtime, "compact_session", compact)
    app = PyApp(runtime, PySettings(workspace=tmp_path))
    async with app.run_test() as pilot:
        app.query_one(Composer).load_text("/compact")
        await pilot.press("enter")
        await pilot.pause()
        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert "Context compacted. Kept 16 messages." in notices


@pytest.mark.tui
async def test_palette_matches_older_threads_before_limiting_results(tmp_path: Path) -> None:
    class History(_ScriptedRuntime):
        async def list_sessions(self) -> list[SessionSummary]:
            recent = [SessionSummary(thread_id=f"thread-{i}", run_count=1) for i in range(12)]
            older = SessionSummary(
                thread_id="thread-older", preview="Division by zero", run_count=2
            )
            return [*recent, older]

    app = PyApp(History([]), PySettings(workspace=tmp_path))
    async with app.run_test():
        provider = PyCommandProvider(app.screen)
        for query in ("division by zero", "thread-older"):
            hits = [hit.text async for hit in provider.search(query)]
            assert any("Division by zero" in str(hit) for hit in hits)
        common = [hit.text async for hit in provider.search("thread-")]
        assert len(common) == 10
