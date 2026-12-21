"""Regression tests for click-to-focus, slash popup menu, OSC 8 SSH links, and Pi tool cards."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from textual.containers import VerticalScroll
from textual.content import Content
from textual.style import Style
from textual.widgets import Markdown
from textual.widgets.markdown import MarkdownBlock

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.transcript.widgets import (
    Composer,
    SlashCommandMenu,
    SystemNoticeCard,
    ToolCallCard,
    UserMessageCard,
    clean_shell_output,
    highlight_python_code,
)
from py_agent.plugins import GitPlugin, PluginRegistry
from py_agent.plugins.builtin.skills import SkillsPlugin


async def _wait_until_idle(app: PyApp) -> None:
    if app._active_task is not None:
        await app._active_task


def test_clean_shell_output_strips_harness_supervisor_boilerplate() -> None:
    raw = (
        "/home/danballance/Code/py\n"
        "PID: 3319130 (supervisor; use `kill -- -3319130` to stop the whole process tree)\n"
        "Output: /home/danballance/Code/py/.pydantic-ai-harness/shell/abc/output.log\n"
        "Status: /home/danballance/Code/py/.pydantic-ai-harness/shell/abc/status.json\n"
        '{"pid": 3319130, "exit_code": 0}\n'
    )
    cleaned, exit_code = clean_shell_output(raw)
    assert cleaned == "/home/danballance/Code/py"
    assert exit_code == 0

    err_raw = 'boom\n{"pid": 99, "exit_code": 2}\n'
    err_cleaned, err_code = clean_shell_output(err_raw)
    assert err_cleaned == "boom"
    assert err_code == 2
    assert clean_shell_output("\n    first\n    second\n") == ("    first\n    second", None)


def test_highlight_python_code_returns_styled_spans_without_errors() -> None:
    highlighted = highlight_python_code("files = await list_files(glob='*.py')\nlen(files)")
    assert highlighted.plain == "files = await list_files(glob='*.py')\nlen(files)"
    assert len(highlighted.spans) >= 4


@pytest.mark.tui
async def test_slash_popup_filters_navigates_and_completes_commands(tmp_path: Path) -> None:
    skill_dir = tmp_path / ".py" / "skills" / "audit-code"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: audit-code\ndescription: Audit Python files.\n---\nRun audit.\n",
        encoding="utf-8",
    )
    settings = PySettings(
        project_trusted=True, workspace=tmp_path, session_db=tmp_path / ".py" / "slash.db"
    )
    plugins = PluginRegistry([GitPlugin(), SkillsPlugin()])

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "ok"

    runtime = LocalRuntime(
        settings,
        plugins=plugins,
        model=FunctionModel(stream_function=stream_fn),
    )
    app = PyApp(runtime, settings, plugins=plugins)

    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#composer", Composer)
        menu = app.query_one("#slash-menu", SlashCommandMenu)
        assert not menu.is_open

        composer.load_text("/")
        await pilot.pause()
        assert menu.is_open
        first = menu.selected_spec
        assert first is not None

        await pilot.press("down")
        await pilot.pause()
        assert menu.selected_spec != first

        composer.load_text("/skill:aud")
        await pilot.pause()
        assert menu.is_open
        assert menu.selected_spec is not None
        assert menu.selected_spec.command == "/skill:audit-code"

        await pilot.press("tab")
        await pilot.pause()
        assert composer.text == "/skill:audit-code "
        assert not menu.is_open

        composer.load_text("/hel")
        await pilot.pause()
        assert menu.is_open
        await pilot.press("enter")
        await pilot.pause()
        assert not menu.is_open
        assert composer.text == ""
        assert any("Commands:" in str(card.render()) for card in app.query(SystemNoticeCard))


@pytest.mark.tui
async def test_clicking_transcript_keeps_composer_focused_and_osc8_links_respect_ssh(
    monkeypatch,
    tmp_path: Path,
) -> None:
    opened_urls: list[str] = []
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "links.db")

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "Visit [Google](https://google.com) now."

    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)
    monkeypatch.setattr(app, "open_url", opened_urls.append)

    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#composer", Composer)
        await pilot.click("#transcript")
        await pilot.pause()
        assert app.focused is composer

        composer.load_text("Check [Google](https://google.com)")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()

        user_card = next(iter(app.query(UserMessageCard)))
        user_links = [
            span.style.link
            for blk in user_card.query(MarkdownBlock)
            if isinstance(blk.content, Content)
            for span in blk.content.spans
            if isinstance(span.style, Style) and span.style.link is not None
        ]
        assert "https://google.com" in user_links

        monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 1234 10.0.0.2 22")
        user_card.post_message(Markdown.LinkClicked(user_card, "https://google.com"))
        await pilot.pause()
        assert opened_urls == []
        assert app.clipboard == "https://google.com"

        monkeypatch.delenv("SSH_CONNECTION", raising=False)
        monkeypatch.delenv("SSH_CLIENT", raising=False)
        monkeypatch.delenv("SSH_TTY", raising=False)
        user_card.post_message(Markdown.LinkClicked(user_card, "https://google.com"))
        await pilot.pause()
        assert opened_urls == ["https://google.com"]


@pytest.mark.tui
async def test_pi_style_flat_tool_card_renders_codemode_without_inner_fence(
    tmp_path: Path,
) -> None:
    (tmp_path / "demo.py").write_text("x = 1\n", encoding="utf-8")
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "tool.db")

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args='{"code": "await read_file(path=\'demo.py\')"}',
                )
            }
            return
        yield "Done."

    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)

    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("Read demo.py")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()

        cards = list(app.query(ToolCallCard))
        assert [card.tool_name for card in cards] == ["run_code", "read_file"]
        assert cards[0].has_class("tool-done")
        assert cards[0]._header_view.display is True
        assert "✓ read demo.py" in str(cards[1]._header_view.render())
        assert "codemode · 1 call" in str(cards[0]._header_view.render())
        assert cards[0]._footer_view.display is False
        assert len(list(cards[0].query(Markdown))) == 0


@pytest.mark.tui
async def test_streaming_scroll_does_not_hijack_and_resyncs_at_bottom(tmp_path: Path) -> None:
    """Scrolling up mid-stream pins the user's line; scrolling back to bottom re-syncs."""
    phase1_done = asyncio.Event()
    proceed_phase2 = asyncio.Event()
    phase2_done = asyncio.Event()
    proceed_phase3 = asyncio.Event()

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        _ = (messages, info)
        yield "\n\n".join(f"Line batch-1 #{idx}" for idx in range(25)) + "\n\n"
        phase1_done.set()
        await proceed_phase2.wait()
        yield "\n\n".join(f"Line batch-2 #{idx}" for idx in range(25)) + "\n\n"
        phase2_done.set()
        await proceed_phase3.wait()
        yield "\n\n".join(f"Line batch-3 #{idx}" for idx in range(25)) + "\n\n"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "scroll.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)

    async with app.run_test(size=(100, 24)) as pilot:
        transcript = app.query_one("#transcript", VerticalScroll)
        banner = app.query_one("#welcome-banner")
        composer = app.query_one("#composer", Composer)
        await pilot.pause()
        assert transcript.scroll_y == 0
        assert banner.region.y <= 1

        composer.load_text("Stream a long answer")
        await pilot.press("enter")

        await asyncio.wait_for(phase1_done.wait(), timeout=5.0)
        await pilot.pause()
        await pilot.pause()
        assert transcript.max_scroll_y > 10
        assert transcript.is_vertical_scroll_end

        pinned_y = 4
        transcript.scroll_to(y=pinned_y, animate=False)
        await pilot.pause()
        assert round(transcript.scroll_y) == pinned_y

        proceed_phase2.set()
        await asyncio.wait_for(phase2_done.wait(), timeout=5.0)
        await pilot.pause()
        await pilot.pause()
        assert round(transcript.scroll_y) == pinned_y
        assert not transcript.is_vertical_scroll_end

        transcript.scroll_to(y=transcript.max_scroll_y, animate=False)
        await pilot.pause()
        assert transcript.is_vertical_scroll_end

        proceed_phase3.set()
        await _wait_until_idle(app)
        await pilot.pause()
        await pilot.pause()
        assert transcript.is_vertical_scroll_end
        assert transcript.scroll_y >= transcript.max_scroll_y - 1


@pytest.mark.tui
async def test_highlighting_text_in_transcript_or_composer_auto_copies_to_clipboard(
    tmp_path: Path,
) -> None:
    """Dragging to select text in transcript or composer auto-copies it on mouse release."""
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "copy.db")

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        _ = (messages, info)
        yield "Highlightable assistant reply text."

    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)

    async with app.run_test(size=(100, 28)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("Say something")
        await pilot.press("enter")
        await pilot.pause()
        await _wait_until_idle(app)
        await pilot.pause()

        notice = SystemNoticeCard("Copyable notice snippet")
        await app.query_one("#transcript", VerticalScroll).mount(notice)
        await pilot.pause()

        await pilot.mouse_down(notice, offset=(0, 0))
        await pilot.hover(notice, offset=(15, 0))
        await pilot.mouse_up(notice, offset=(15, 0))
        await pilot.pause()
        assert "Copyable notice" in app.clipboard

        prior_clipboard = app.clipboard
        await pilot.click(notice, offset=(0, 0))
        await pilot.pause()
        assert app.clipboard == prior_clipboard

        composer.load_text("Selected composer phrase")
        await pilot.pause()
        await pilot.mouse_down(composer, offset=(0, 0))
        await pilot.hover(composer, offset=(17, 0))
        await pilot.mouse_up(composer, offset=(17, 0))
        await pilot.pause()
        assert "Selected composer" in app.clipboard


@pytest.mark.tui
async def test_double_ctrl_c_returns_active_session_id_for_resume_hint(tmp_path: Path) -> None:
    """Exiting via quick double Ctrl+C returns the active session ID for the CLI resume hint."""
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "exit_resume.db")

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = (messages, info)
        yield "ok"

    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings, thread_id="py-resume-me-99")

    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.press("ctrl+c")
        await pilot.press("ctrl+c")
        await pilot.pause()

    assert app.return_value == "py-resume-me-99"
