"""Tests for tight tool cards, shell headers, fence labels, scrolling, JumpToEnd, and Thinking."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Self

import pytest
from ag_ui.core import (
    BaseEvent,
    MessagesSnapshotEvent,
    ReasoningMessageContentEvent,
    ReasoningMessageEndEvent,
    ReasoningMessageStartEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
)
from textual.widgets import Static
from textual.widgets.markdown import MarkdownBlock

from py_agent.config import PySettings, load_settings
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.indicators import (
    JumpToEndBar,
    clip_preview_lines,
    unwrap_code_mode_output,
)
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.input.slash_menu import SlashCommandMenu
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.interfaces.tui.transcript.lifecycle import TranscriptScroll
from py_agent.interfaces.tui.transcript.markdown_view import (
    PyMarkdown,
    PyMarkdownFence,
    parse_fence_language,
)
from py_agent.interfaces.tui.transcript.thinking_view import ThinkingBlock
from py_agent.interfaces.tui.transcript.widgets import UserMessageCard
from py_agent.protocol import (
    CompactionSummary,
    ForkResult,
    ModelCatalogEntry,
    ReloadSummary,
    RunRequest,
    SessionInfo,
    SessionSummary,
    SkillSummary,
)


class _StubCatalog:
    async def list_models(self) -> list[ModelCatalogEntry]:
        return [
            ModelCatalogEntry(
                spec="openai-codex:gpt-6.3-astra",
                provider="openai-codex",
                model_id="gpt-6.3-astra",
                available=True,
                reasoning_levels=["off", "low", "medium", "high"],
            )
        ]

    async def rename_session(self, thread_id: str, label: str) -> SessionSummary:
        return SessionSummary(thread_id=thread_id, run_count=0, label=label)

    async def delete_session(self, thread_id: str) -> bool:
        _ = thread_id
        return True

    async def reload(self) -> ReloadSummary:
        return ReloadSummary(
            skills_count=0,
            agents_count=0,
            models_count=1,
            model="openai-codex:gpt-6.3-astra",
        )


class _ScriptedRuntime:
    def __init__(self, turns: list[list[BaseEvent]]) -> None:
        self._turns = list(turns)
        self._catalog = _StubCatalog()

    @property
    def catalog(self) -> _StubCatalog:
        return self._catalog

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    def session_info(self, thread_id: str) -> SessionInfo:
        return SessionInfo(
            thread_id=thread_id,
            model="openai-codex:gpt-6.3-astra",
            workspace=".",
            skills_count=0,
            reasoning_effort="high",
            reasoning_levels=["off", "low", "medium", "high"],
        )

    async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        _ = request
        events = self._turns.pop(0) if len(self._turns) > 0 else []
        for event in events:
            yield event

    async def steer(self, thread_id: str, request: object) -> bool:
        _ = thread_id, request
        return False

    def cancel(self, thread_id: str) -> bool:
        _ = thread_id
        return False

    async def list_sessions(self) -> list[SessionSummary]:
        return []

    async def new_session(self) -> str:
        return "py-test-session"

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
        self, thread_id: str, *, run_id: str | None = None, label: str | None = None
    ) -> ForkResult:
        return ForkResult(
            thread_id="fork-1",
            parent_thread_id=thread_id,
            parent_run_id=run_id or "r0",
            message_count=0,
            label=label,
        )

    def list_skills(self) -> list[str]:
        return []

    async def list_skill_summaries(self) -> list[SkillSummary]:
        return []

    async def render_skill_prompt(self, skill_name: str, arguments: str = "") -> str:
        _ = arguments
        return skill_name


async def _wait_idle(app: PyApp) -> None:
    for _ in range(500):
        task = app._active_task
        if (
            not app._submission.is_busy_locally
            and not app._queued_prompts
            and (task is None or task.done())
        ):
            return
        await asyncio.sleep(0.01)
    msg = "PyApp did not return to idle"
    raise AssertionError(msg)


def test_unwrap_code_mode_output_and_clip_preview_lines() -> None:
    wrapped = json.dumps({"output": "line 1\nline 2\nline 3\nline 4\nline 5"})
    assert unwrap_code_mode_output(wrapped) == "line 1\nline 2\nline 3\nline 4\nline 5"
    assert unwrap_code_mode_output(json.dumps({"result": {"ok": True}})) == '{\n  "ok": true\n}'
    assert unwrap_code_mode_output(json.dumps({"error": "boom"})) == "Error: boom"
    assert unwrap_code_mode_output("plain text") == "plain text"

    clipped, omitted, wide = clip_preview_lines(["a" * 150, "b", "c", "d", "e"], 3, max_chars=20)
    assert omitted == 2
    assert wide is True
    assert clipped.splitlines()[0] == "a" * 19 + "…"
    assert len(clipped.splitlines()) == 3

    tail_text, tail_omitted, _ = clip_preview_lines(["l1", "l2", "l3", "l4", "l5"], 2, tail=True)
    assert tail_omitted == 3
    assert tail_text == "l4\nl5"


async def test_run_code_and_shell_collapsed_vs_expanded_formatting() -> None:
    card = ToolCallCard("run_code", "tc-cm-1", collapsed=True)
    code_lines = "\n".join(f"x_{idx} = {idx}" for idx in range(1, 8))
    card.append_args(json.dumps({"code": code_lines}))
    await card.finalize_args()

    header_collapsed = str(card._header_view.render())
    assert header_collapsed.startswith("codemode\n")
    assert "x_3 = 3" in header_collapsed
    assert "x_4 = 4" not in header_collapsed
    assert "+4 lines" in header_collapsed

    for idx in range(1, 7):
        card.record_nested_activity(f"read_file(src/f{idx}.py)", "finished")
    activities_collapsed = str(card._activity_view.render())
    assert "+2 earlier calls" in activities_collapsed

    payload = json.dumps({"output": "\n".join(f"out {idx}" for idx in range(1, 10))})
    card.set_result(payload)
    body_collapsed = str(card._result_view.render())
    assert '{"output"' not in body_collapsed
    assert "out 3" in body_collapsed
    assert "out 4" not in body_collapsed
    assert "6 more lines · ctrl+o to expand" in body_collapsed

    card.set_expanded(expanded=True)
    assert "x_7 = 7" in str(card._header_view.render())
    assert "f6.py" in str(card._activity_view.render())
    assert "out 9" in str(card._result_view.render())

    sh = ToolCallCard("shell", "tc-sh-2", collapsed=True)
    sh.append_args(json.dumps({"command": "echo 1\necho 2\necho 3\necho 4\necho 5"}))
    await sh.finalize_args()
    sh_hdr = str(sh._header_view.render())
    assert sh_hdr.startswith("shell\n$ echo 1")
    assert "echo 4" not in sh_hdr
    sh.set_expanded(expanded=True)
    assert "echo 5" in str(sh._header_view.render())


@pytest.mark.tui
async def test_markdown_fence_displays_language_header_only_when_specified(tmp_path: Path) -> None:
    assert parse_fence_language("python title='demo'") == "python"
    assert parse_fence_language("   ") == ""

    md = (
        "Intro:\n\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n"
        "```\n\n```\nplain\n```"
    )
    events: list[BaseEvent] = [
        RunStartedEvent(thread_id="s1", run_id="r1"),
        TextMessageStartEvent(message_id="m1", role="assistant"),
        TextMessageContentEvent(message_id="m1", delta=md),
        TextMessageEndEvent(message_id="m1"),
        RunFinishedEvent(thread_id="s1", run_id="r1"),
    ]
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "md.db")
    app = PyApp(_ScriptedRuntime([events]), settings)

    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("show code")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_idle(app)
        await pilot.pause()

        fences = list(app.query(PyMarkdownFence))
        assert len(fences) == 2
        py_hdr = fences[0].query_one("#code-lang", Static)
        plain_hdr = fences[1].query_one("#code-lang", Static)
        assert py_hdr.display is True
        assert str(py_hdr.render()) == "python"
        assert plain_hdr.display is False

        markdowns = list(app.query(PyMarkdown))
        assert len(markdowns) >= 1

        user_card = app.query_one(UserMessageCard)
        assert user_card.styles.border_top[0] == "block"
        assert user_card.styles.border_bottom[0] == "block"
        assert fences[0].styles.border_top[0] == "block"
        assert fences[0].styles.border_bottom[0] == "block"
        assert user_card.region.x == 0
        assert user_card.region.right == composer.region.right == app.screen.region.width
        assert fences[0].region.x == user_card.region.x
        assert fences[0].region.right == composer.region.right
        intro_para = app.query_one(".assistant-view MarkdownParagraph", MarkdownBlock)
        assert intro_para.styles.padding == (0, 1, 0, 1)


@pytest.mark.tui
async def test_pageup_pagedown_jump_to_end_and_slash_menu_paging(tmp_path: Path) -> None:
    long_reply = "\n\n".join(f"Paragraph {idx}: " + ("word " * 12) for idx in range(1, 35))
    events: list[BaseEvent] = [
        RunStartedEvent(thread_id="s1", run_id="r1"),
        TextMessageStartEvent(message_id="m1", role="assistant"),
        TextMessageContentEvent(message_id="m1", delta=long_reply),
        TextMessageEndEvent(message_id="m1"),
        RunFinishedEvent(thread_id="s1", run_id="r1"),
    ]
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "scroll.db")
    app = PyApp(_ScriptedRuntime([events]), settings)

    async with app.run_test(size=(90, 24)) as pilot:
        composer = app.query_one("#composer", Composer)
        transcript = app.query_one("#transcript", TranscriptScroll)
        jump = app.query_one("#jump-to-end", JumpToEndBar)
        menu = app.query_one("#slash-menu", SlashCommandMenu)
        assert jump.display is False

        composer.load_text("write a lot")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_idle(app)
        await pilot.pause()
        assert transcript.max_scroll_y > 10

        composer.focus()
        start_y = transcript.scroll_y
        await pilot.press("pageup")
        await pilot.pause()
        assert transcript.scroll_y < start_y
        assert jump.display is True

        await pilot.click("#jump-to-end")
        await pilot.pause()
        assert transcript.scroll_y >= transcript.max_scroll_y - 0.5
        assert jump.display is False
        assert app.focused is composer

        await pilot.press("ctrl+home")
        await pilot.pause()
        assert transcript.scroll_y == 0
        assert jump.display is True

        await pilot.press("ctrl+end")
        await pilot.pause()
        assert transcript.scroll_y >= transcript.max_scroll_y - 0.5
        assert jump.display is False

        composer.load_text("/")
        await pilot.pause()
        assert menu.is_open is True
        first_spec = menu.selected_spec
        await pilot.press("pagedown")
        await pilot.pause()
        assert menu.selected_spec != first_spec


@pytest.mark.tui
async def test_thinking_block_inline_hide_persist_and_zero_char_removal(tmp_path: Path) -> None:
    events: list[BaseEvent] = [
        RunStartedEvent(thread_id="s1", run_id="r1"),
        ReasoningMessageStartEvent(message_id="rm-empty", role="reasoning"),
        ReasoningMessageEndEvent(message_id="rm-empty"),
        ReasoningMessageStartEvent(message_id="rm-real", role="reasoning"),
        ReasoningMessageContentEvent(message_id="rm-real", delta="**Checking catalog entries.**"),
        ReasoningMessageEndEvent(message_id="rm-real"),
        TextMessageStartEvent(message_id="m1", role="assistant"),
        TextMessageContentEvent(message_id="m1", delta="All checked."),
        TextMessageEndEvent(message_id="m1"),
        RunFinishedEvent(thread_id="s1", run_id="r1"),
    ]
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "think-tui.db")
    app = PyApp(_ScriptedRuntime([events]), settings)

    async with app.run_test(size=(100, 28)) as pilot:
        composer = app.query_one("#composer", Composer)
        await pilot.press("ctrl+t", "ctrl+t")
        assert not app._state.thinking_collapsed
        composer.load_text("check catalog")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_idle(app)
        await pilot.pause()

        blocks = list(app.query(ThinkingBlock))
        assert len(blocks) == 1
        assert blocks[0].hidden is False
        assert str(blocks[0].render()) == "Checking catalog entries."
        assert blocks[0].full_text == "**Checking catalog entries.**"

        await pilot.press("ctrl+t")
        await pilot.pause()
        assert blocks[0].hidden is True
        assert "Thought (ctrl+t to show)" in str(blocks[0].render())
        assert load_settings(workspace=tmp_path).hide_thinking is True

        composer.load_text("/thinking show")
        await pilot.press("enter")
        await pilot.pause()
        assert blocks[0].hidden is False
        assert "Checking catalog entries." in str(blocks[0].render())
        assert load_settings(workspace=tmp_path).hide_thinking is False

        composer.load_text("/thinking hide")
        await pilot.press("enter")
        await pilot.pause()
        assert blocks[0].hidden is True
        assert load_settings(workspace=tmp_path).hide_thinking is True

        await pilot.click(ThinkingBlock)
        await pilot.pause()
        assert blocks[0].hidden is False
