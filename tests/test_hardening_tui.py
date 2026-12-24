"""Regression tests for battle-tested TUI markup safety, error handling, guards, and layout."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Self

import pytest
from ag_ui.core import (
    ActivitySnapshotEvent,
    BaseEvent,
    MessagesSnapshotEvent,
    RunFinishedEvent,
    RunStartedEvent,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
)
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from textual import events

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp, SessionTreeModal
from py_agent.interfaces.tui.transcript.widgets import (
    Composer,
    StatusBar,
    SystemNoticeCard,
    ToolCallCard,
    UserMessageCard,
)
from py_agent.protocol import (
    ACTIVITY_CODE_MODE_TOOL,
    CompactionSummary,
    ForkResult,
    ModelCatalogEntry,
    ReloadSummary,
    RunRequest,
    SessionInfo,
    SessionSummary,
    SkillSummary,
)
from tests.pilot_helpers import wait_for_screen


async def _wait_until_idle(app: PyApp) -> None:
    if app._active_task is not None:
        await app._active_task


class _FaultyRuntime:
    """Runtime stub supporting controlled failures, slow turns, and cancel() return toggles."""

    def __init__(
        self,
        *,
        events: list[BaseEvent] | None = None,
        raise_on_stream: Exception | None = None,
        cancel_succeeds: bool = True,
        gate: asyncio.Event | None = None,
    ) -> None:
        self._events = events if events is not None else []
        self._raise_on_stream = raise_on_stream
        self._cancel_succeeds = cancel_succeeds
        self._gate = gate
        self._model = "remote:gpt-6.3-astra"
        self._workspace = "/remote/workspace"
        self.started = asyncio.Event()
        self.new_session_calls = 0
        self.received_prompts: list[str] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb, /) -> None:
        return None

    def session_info(self, thread_id: str) -> SessionInfo:
        return SessionInfo(
            thread_id=thread_id,
            model=self._model,
            workspace=self._workspace,
            skills_count=2,
            tool_names=["run_code"],
        )

    async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        self.received_prompts.append(request.prompt)
        if self._raise_on_stream is not None:
            self.started.set()
            if self._gate is not None:
                await self._gate.wait()
            raise self._raise_on_stream
        if len(self._events) > 0:
            yield self._events[0]
        self.started.set()
        if self._gate is not None:
            await self._gate.wait()
        for ev in self._events[1:]:
            yield ev

    async def steer(self, thread_id: str, request: object) -> bool:
        _ = thread_id, request
        return False

    def cancel(self, thread_id: str) -> bool:
        _ = thread_id
        return self._cancel_succeeds

    async def list_sessions(self) -> list[SessionSummary]:
        return [SessionSummary(thread_id="s-existing", run_count=1)]

    async def new_session(self) -> str:
        self.new_session_calls += 1
        return f"s-new-{self.new_session_calls}"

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
        msg = f"No checkpoint for {thread_id}"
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
        return ReloadSummary(skills_count=0, agents_count=0, models_count=0, model="faulty:test")


@pytest.mark.tui
async def test_tui_escapes_markup_in_tool_activity_and_session_tree(tmp_path: Path) -> None:
    events: list[BaseEvent] = [
        RunStartedEvent(thread_id="s1", run_id="r1"),
        ToolCallStartEvent(tool_call_id="tc1", tool_call_name="run_code"),
        ToolCallArgsEvent(tool_call_id="tc1", delta='{"code": "read_file(\'[/]evil.txt\')"}'),
        ToolCallEndEvent(tool_call_id="tc1"),
        ActivitySnapshotEvent(
            message_id="act-1",
            activity_type=ACTIVITY_CODE_MODE_TOOL,
            content={
                "tool": "read_file",
                "summary": "read_file([/]evil.txt)",
                "status": "started",
            },
        ),
        ActivitySnapshotEvent(
            message_id="act-1",
            activity_type=ACTIVITY_CODE_MODE_TOOL,
            content={
                "tool": "read_file",
                "summary": "read_file([/]evil.txt)",
                "status": "finished",
            },
        ),
        ToolCallResultEvent(message_id="tr1", tool_call_id="tc1", content="ok [/]"),
        RunFinishedEvent(thread_id="s1", run_id="r1"),
    ]
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "markup.db")
    app = PyApp(_FaultyRuntime(events=events), settings)

    async with app.run_test(size=(120, 36)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("Read evil file")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()

        cards = list(app.query(ToolCallCard))
        assert len(cards) == 1
        assert "(done)" in str(cards[0].title)
        assert not any("Run failed:" in str(n.render()) for n in app.query(SystemNoticeCard))

    async def ok_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "saved"

    local_runtime = LocalRuntime(settings, model=FunctionModel(stream_function=ok_stream))
    local_app = PyApp(local_runtime, settings)
    async with local_app.run_test(size=(120, 36)) as pilot:
        composer = local_app.query_one("#composer", Composer)
        composer.load_text("Seed")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(local_app)
        await pilot.pause()

        composer.load_text("/fork [/red] demo-branch")
        await pilot.press("enter")
        await pilot.pause()

        composer.load_text("/tree")
        await pilot.press("enter")
        await wait_for_screen(local_app, pilot, SessionTreeModal)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.tui
async def test_tui_surfaces_runtime_errors_and_halts_queue_drain(tmp_path: Path) -> None:
    runtime = _FaultyRuntime(raise_on_stream=RuntimeError("Remote server unreachable"))
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "err.db")
    app = PyApp(runtime, settings)

    async with app.run_test(size=(120, 36)) as pilot:
        banner = str(app.query_one("#welcome-banner").render())
        assert "/remote/workspace" in banner
        status = str(app.query_one("#status-bar", StatusBar).render())
        assert "(remote) gpt-6.3-astra" in status

        app._state.enqueue_prompt("Queued follow-up", "Queued follow-up")
        composer = app.query_one("#composer", Composer)
        composer.load_text("Trigger failure")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()

        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert any("Run failed: Remote server unreachable" in text for text in notices)
        assert not app._turn_state.is_active
        assert len(app._queued_prompts) == 1


@pytest.mark.tui
async def test_tui_guards_active_turn_commands_cancel_failure_and_resume_validation(
    tmp_path: Path,
) -> None:
    gate = asyncio.Event()
    runtime = _FaultyRuntime(
        events=[
            RunStartedEvent(thread_id="s-new-1", run_id="r1"),
            RunFinishedEvent(thread_id="s-new-1", run_id="r1"),
        ],
        cancel_succeeds=False,
        gate=gate,
    )
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "guard.db")
    app = PyApp(runtime, settings)

    async with app.run_test(size=(60, 18)) as pilot:
        composer = app.query_one("#composer", Composer)

        composer.load_text("   \n  ")
        await pilot.press("enter")
        await pilot.pause()
        assert composer.text == ""
        assert len(list(app.query(UserMessageCard))) == 0

        composer.load_text("/resume does-not-exist")
        await pilot.press("enter")
        await pilot.pause()
        assert app._turn_state.session_id == "s-new-1"
        assert any("Unknown session:" in str(n.render()) for n in app.query(SystemNoticeCard))

        composer.load_text("Long turn")
        await pilot.press("enter")
        await pilot.pause()
        await runtime.started.wait()

        composer.load_text("Queued item")
        await pilot.press("enter")
        await pilot.pause()
        assert len(app._queued_prompts) == 1

        app.action_cancel_run()
        await pilot.pause()
        assert len(app._queued_prompts) == 1

        initial_new_calls = runtime.new_session_calls
        for blocked_cmd in ("/new", "/fork test", "/resume s-existing", "/tree", "/clear"):
            composer.load_text(blocked_cmd)
            await pilot.press("enter")
            await pilot.pause()
        assert runtime.new_session_calls == initial_new_calls
        assert len(list(app.query(UserMessageCard))) == 1

        gate.set()
        await _wait_until_idle(app)
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()
        assert len(list(app.query(UserMessageCard))) == 2


@pytest.mark.tui
async def test_composer_expands_on_shift_enter_without_overlapping_status_bar(
    tmp_path: Path,
) -> None:
    runtime = _FaultyRuntime(
        events=[
            RunStartedEvent(thread_id="s-new-1", run_id="r1"),
            RunFinishedEvent(thread_id="s-new-1", run_id="r1"),
        ]
    )
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "composer.db")
    app = PyApp(runtime, settings)

    async with app.run_test(size=(100, 30)) as pilot:
        transcript = app.query_one("#transcript")
        composer = app.query_one("#composer", Composer)
        status_bar = app.query_one("#status-bar", StatusBar)

        initial_height = composer.region.height
        assert composer.content_region.x == composer.region.x
        assert not composer.region.overlaps(status_bar.region)
        assert not transcript.region.overlaps(composer.region)

        composer.insert("line 1")
        for idx in range(2, 7):
            await pilot.press("shift+enter")
            composer.insert(f"line {idx}")
            await pilot.pause()

        expanded_height = composer.region.height
        assert expanded_height > initial_height
        assert not composer.region.overlaps(status_bar.region)
        assert not transcript.region.overlaps(composer.region)

        for idx in range(7, 14):
            await pilot.press("shift+enter")
            composer.insert(f"line {idx}")
            await pilot.pause()

        assert composer.region.height == 10
        assert composer.scroll_y > 0
        assert not composer.region.overlaps(status_bar.region)

        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()
        assert composer.region.height == initial_height
        assert not composer.region.overlaps(status_bar.region)


@pytest.mark.tui
async def test_double_ctrl_c_exits_tui_while_single_ctrl_c_stays_open(tmp_path: Path) -> None:
    runtime = _FaultyRuntime()
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "ctrlc.db")
    app = PyApp(runtime, settings)

    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.focus()
        composer.load_text("selected text")
        composer.select_all()
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.is_running
        assert app.clipboard == "selected text"

        composer.load_text("draft to clear")
        composer.move_cursor((0, len("draft to clear")))
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.is_running
        assert composer.text == ""

        await pilot.press("ctrl+c")
        await pilot.pause()
        assert not app.is_running


@pytest.mark.tui
async def test_composer_collapses_large_paste_and_expands_on_double_ctrl_v(
    tmp_path: Path,
) -> None:
    runtime = _FaultyRuntime(
        events=[
            RunStartedEvent(thread_id="s-new-1", run_id="r1"),
            RunFinishedEvent(thread_id="s-new-1", run_id="r1"),
        ]
    )
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "paste.db")
    app = PyApp(runtime, settings)
    multi_line = "\n".join(f"log line {idx}" for idx in range(1, 7))

    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#composer", Composer)
        status_bar = app.query_one("#status-bar", StatusBar)
        composer.focus()

        app.copy_to_clipboard(multi_line)
        await pilot.press("ctrl+v")
        await pilot.pause()
        assert composer.text == "[paste #1 +6 lines]"

        await pilot.press("ctrl+v")
        await pilot.pause()
        assert composer.text == multi_line
        assert composer.region.height > 3
        assert not composer.region.overlaps(status_bar.region)

        composer.load_text("Analyze: ")
        composer.move_cursor((0, len("Analyze: ")))
        composer.post_message(events.Paste(multi_line))
        await pilot.pause()
        assert composer.text == "Analyze: [paste #2 +6 lines]"

        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()

        assert runtime.received_prompts == [f"Analyze: {multi_line}"]
        user_cards = list(app.query(UserMessageCard))
        assert any("[paste #2 +6 lines]" in card.prompt for card in user_cards)

        markdown_prompt = "Test:\n\n```\ncode\n```\n\n*Italics* **Bold** `mono` [/]"
        composer.load_text(markdown_prompt)
        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()

        latest_card = list(app.query(UserMessageCard))[-1]
        child_types = {type(child).__name__ for child in latest_card.children}
        assert "PyMarkdownFence" in child_types
        assert "MarkdownParagraph" in child_types
