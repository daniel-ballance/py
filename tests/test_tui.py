"""Headless Textual Pilot tests for PyApp and plugin TUI contributions."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Self

import pytest
from ag_ui.core import (
    BaseEvent,
    ReasoningMessageContentEvent,
    ReasoningMessageEndEvent,
    ReasoningMessageStartEvent,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextPart,
)
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.widgets import (
    AssistantMessageView,
    Composer,
    ReasoningCard,
    StatusBar,
    SystemNoticeCard,
    ToolCallCard,
    UserMessageCard,
    format_tool_args_markdown,
    format_tool_result_content,
    truncate_preview,
)
from py_agent.plugins import (
    CoreCapability,
    PluginContext,
    PluginRegistry,
    SlashCommand,
    TuiContribution,
)
from py_agent.protocol import RunRequest, SessionInfo, SessionSummary


class StatusAndCommandPlugin:
    """Test plugin supplying a custom slash command and status item to the TUI."""

    @property
    def name(self) -> str:
        return "tui-demo"

    def core_capabilities(self, _ctx: PluginContext) -> Sequence[CoreCapability]:
        return []

    def interface_contribution(self, interface: str, _ctx: PluginContext) -> object | None:
        if interface != "tui":
            return None
        return TuiContribution(
            commands=(
                SlashCommand(
                    name="greet",
                    description="Greet the given name.",
                    handler=lambda arg: f"Hello, {arg or 'Py'}!",
                ),
            ),
            status_items=(lambda: "plugin:active",),
        )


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
async def test_tui_streams_code_mode_tool_call_and_assistant_response(tmp_path: Path) -> None:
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
        status_bar = app.query_one("#status-bar", StatusBar)

        assert len(user_cards) == 1
        assert len(tool_cards) == 1
        assert tool_cards[0].tool_name == "run_code"
        assert "(done)" in str(tool_cards[0].title)
        assert len(assistant_views) == 1
        assert assistant_views[0].full_text == "Found note: textual pilot ok."
        assert "plugin:active" in str(status_bar.render())


@pytest.mark.tui
async def test_tui_slash_commands_and_plugin_commands(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield "unused"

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
async def test_tui_new_session_and_sessions_listing(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield "Persisted reply."

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "sessions.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)

    async with app.run_test(size=(100, 30)) as pilot:
        first_session = app._turn_state.session_id
        composer = app.query_one("#composer", Composer)
        composer.load_text("Hello")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()

        composer.load_text("/new")
        await pilot.press("enter")
        await pilot.pause()
        assert app._turn_state.session_id != first_session
        assert app._turn_state.completed_turns == 0

        composer.load_text("/sessions")
        await pilot.press("enter")
        await pilot.pause()
        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert any(first_session in text for text in notices)


class _ScriptedRuntime:
    """Deterministic AG-UI runtime for exercising reasoning, error, and cancel UI paths."""

    def __init__(self, events: list[BaseEvent]) -> None:
        self._events = events
        self.cancelled_threads: list[str] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        return None

    def session_info(self, thread_id: str) -> SessionInfo:
        return SessionInfo(
            thread_id=thread_id,
            model="scripted:test",
            workspace="scripted-workspace",
            skills_count=0,
            tool_names=["run_code", "shell"],
        )

    async def run_stream(self, _request: RunRequest) -> AsyncIterator[BaseEvent]:
        for event in self._events:
            yield event

    def cancel(self, thread_id: str) -> bool:
        self.cancelled_threads.append(thread_id)
        return True

    async def list_sessions(self) -> list[SessionSummary]:
        return []

    async def new_session(self) -> str:
        return "scripted-session"

    def list_skills(self) -> list[str]:
        return []


@pytest.mark.tui
async def test_tui_renders_reasoning_drawer_error_card_and_markup_safely(tmp_path: Path) -> None:
    events: list[BaseEvent] = [
        RunStartedEvent(thread_id="s1", run_id="r1"),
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

        reasoning_cards = list(app.query(ReasoningCard))
        assert len(reasoning_cards) == 1
        assert "Reasoning (" in str(reasoning_cards[0].title)
        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert any("Synthetic failure [code]" in text for text in notices)

        composer.load_text("/resume custom-thread-42")
        await pilot.press("enter")
        await pilot.pause()
        assert app._turn_state.session_id == "custom-thread-42"

        composer.load_text("/clear")
        await pilot.press("enter")
        await pilot.pause()
        assert len(list(app.query(SystemNoticeCard))) == 0
