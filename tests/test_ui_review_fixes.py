"""Regressions from the Cua-driven UX review of Py on a real Hyprland desktop."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from ag_ui.core import AssistantMessage, UserMessage
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.banner import (
    LOGO_WIDTH,
    build_welcome_content,
    render_logo_rows,
)
from py_agent.interfaces.tui.chrome.chrome import FooterRenderData, build_footer_content
from py_agent.interfaces.tui.input.slash_menu import BUILTIN_SLASH_SPECS, filter_slash_commands
from py_agent.interfaces.tui.input.slash_render import render_menu, visible_window
from py_agent.interfaces.tui.keys.hotkeys import format_hotkeys_reference
from py_agent.interfaces.tui.modals.session_modal import format_local_time
from py_agent.interfaces.tui.tools.display import clean_tool_result, tool_phase_label
from py_agent.interfaces.tui.transcript.widgets import (
    AssistantMessageView,
    Composer,
    SystemNoticeCard,
    ToolCallCard,
)
from py_agent.protocol import RunRequest


@pytest.mark.parametrize("width", [140, 80, 50, 34, 24])
def test_banner_never_wraps_and_keeps_the_emblem_whole(width: int) -> None:
    lines = build_welcome_content(
        workspace="/home/someone/Code/a/rather/long/project/path",
        skills=(),
        plugins=(),
        width=width,
    ).plain.splitlines()
    assert all(len(line) <= width for line in lines)
    logo = [row.plain for row in render_logo_rows()]
    assert [line[:LOGO_WIDTH] for line in lines[:3]] == logo
    hints = "\n".join(lines)
    for hint in ("esc interrupt", "ctrl+c twice quit", "ctrl+p cycle models", "/ commands"):
        assert hint in hints


def test_compact_welcome_keeps_shortcuts_and_resources_in_view() -> None:
    content = build_welcome_content(
        workspace="/w",
        skills=("demo",),
        plugins=("git", "py" * 80),
        files=("README.md",),
        width=56,
    )
    lines = content.plain.splitlines()
    assert len(lines) <= 8
    assert all(len(line) <= 56 for line in lines)
    assert "f1 palette" in content.plain
    assert "[Plugins] git" in content.plain


def test_tool_results_hide_framework_plumbing_and_humanise_answers() -> None:
    raw = (
        "Plan updated.\n<plan_reminder>\n1. [in_progress] Do it\n</plan_reminder>\n"
        "hello\nPID: 12 (supervisor; use `kill -- -12` to stop the whole process tree)\n"
        "Output: /w/.pydantic-ai-harness/shell/abc/output.log\n"
        "Status: /w/.pydantic-ai-harness/shell/abc/status.json\n"
        '{"pid": 12, "exit_code": 0}\n'
    )
    assert clean_tool_result("run_code", raw) == "Plan updated.\nhello"
    answers = clean_tool_result("ask_user_question", '{"CLI library": ["argparse", "click"]}')
    assert answers == "CLI library → argparse, click"
    assert tool_phase_label("run_code") == "Running code"
    assert tool_phase_label("grep") == "Running grep"


def test_slash_filter_matches_names_before_descriptions_and_scrolls() -> None:
    names = [spec.command for spec in filter_slash_commands(BUILTIN_SLASH_SPECS, "/th")]
    assert names == ["/thinking", "/theme"]
    by_description = filter_slash_commands(BUILTIN_SLASH_SPECS, "/keyboard")
    assert [spec.command for spec in by_description] == ["/hotkeys"]
    everything = filter_slash_commands(BUILTIN_SLASH_SPECS, "/")
    assert len(everything) == len(BUILTIN_SLASH_SPECS)
    assert visible_window(20, 0) == (0, 8)
    assert visible_window(20, 19) == (12, 20)
    entries = [(spec.display_name, spec.description) for spec in everything]
    narrow = render_menu(entries, selected=10, width=40).plain.splitlines()
    assert all(len(line) <= 40 for line in narrow)
    assert narrow[-1].strip() == f"(11/{len(entries)})"
    tiny = render_menu(entries, selected=0, width=22).plain.splitlines()
    assert all(len(line) <= 22 for line in tiny)


def test_hotkeys_match_bindings_and_session_times_are_local() -> None:
    hotkeys = format_hotkeys_reference()
    assert "Ctrl+P / Alt+P" in hotkeys
    assert "clear transcript" not in hotkeys
    now = datetime(2026, 12, 19, 22, 19, tzinfo=UTC).astimezone()
    assert format_local_time(now - timedelta(minutes=5), now=now).startswith("today ")
    assert format_local_time(now - timedelta(days=1), now=now).startswith("yesterday ")


def test_footer_hides_token_counts_until_there_are_any() -> None:
    data = FooterRenderData(
        workspace="/w",
        model="openai-codex:gpt-6",
        reasoning="high",
        thread_id="t",
        running=True,
        input_tokens=0,
        output_tokens=0,
        cached_input_tokens=0,
        context_fraction=None,
        context_window_tokens=None,
        queued_count=0,
    )
    assert "↑0" not in build_footer_content(data, width=100).plain


async def _active(app: PyApp) -> None:
    task = app._active_task
    assert task is not None
    await task


async def _slow_reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    _ = info
    if "long please" in str(messages[-1]):
        yield "Partial answer. "
        await asyncio.sleep(30)
    yield "short ok"


async def test_cancelled_turn_keeps_its_partial_reply_for_resume_and_the_model(
    tmp_path: Path,
) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    seen: list[str] = []
    streaming = asyncio.Event()

    async def reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(str(messages))
        async for chunk in _slow_reply(messages, info):
            yield chunk
            streaming.set()

    async with LocalRuntime(settings, model=FunctionModel(stream_function=reply)) as runtime:

        async def consume() -> None:
            async for _ in runtime.run_stream(RunRequest(thread_id="t", prompt="long please")):
                pass

        task = asyncio.create_task(consume())
        async with asyncio.timeout(5):
            await streaming.wait()
            await asyncio.sleep(0.2)
            assert runtime.cancel("t")
            await task
        snapshot = await runtime.load_messages_snapshot("t")
        texts = [
            message.content
            for message in snapshot.messages
            if isinstance(message, (UserMessage, AssistantMessage))
        ]
        assert texts == ["long please", "Partial answer. "]
        async for _ in runtime.run_stream(RunRequest(thread_id="t", prompt="go on")):
            pass
        assert "Partial answer. " in seen[-1]


async def test_tui_marks_failed_tools_live_and_interrupts_cleanly(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        _ = info
        last = str(messages[-1])
        if "long please" in last:
            yield "Streaming a long answer"
            await asyncio.sleep(30)
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="run_code", json_args='{"code": "1 / 0"}')}
            return
        yield "Handled it."

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "sessions.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)
    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("divide")
        await pilot.press("enter")
        async with asyncio.timeout(5):
            await _active(app)
        await pilot.pause()
        card = app.query_one(ToolCallCard)
        assert card.has_class("tool-error")
        assert "Error" in str(card._footer_view.render())

        composer.load_text("long please")
        await pilot.press("enter")
        async with asyncio.timeout(5):
            while not any("Streaming" in v.full_text for v in app.query(AssistantMessageView)):
                await pilot.pause(0.05)
        await pilot.press("escape")
        async with asyncio.timeout(5):
            await _active(app)
        await pilot.pause()
        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert notices[-1] == "Interrupted"
        assert not any("Cancelling" in notice for notice in notices)
