"""Headless Textual Pilot tests for QueueModal browsing, editing, removal, and keymaps."""

import asyncio
from collections.abc import AsyncIterator, Mapping
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from textual.widgets import OptionList, Static, TextArea

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.input.steering import handoff_steers
from py_agent.interfaces.tui.modals.queue_modal import QueueModal
from py_agent.interfaces.tui.transcript.widgets import SystemNoticeCard


def _gated_app(
    tmp_path: Path,
    *,
    follow_up_mode: str = "one-at-a-time",
    keybindings: Mapping[str, object] | None = None,
) -> tuple[PyApp, asyncio.Event, asyncio.Event, list[list[str]]]:
    started, release = asyncio.Event(), asyncio.Event()
    requests: list[list[str]] = []

    async def stream(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        parts = [str(p.content) for p in messages[-1].parts if isinstance(p, UserPromptPart)]
        requests.append(parts)
        if len(requests) == 1:
            started.set()
            await release.wait()
        yield f"reply-{len(requests)}"

    raw: dict[str, object] = {
        "workspace": tmp_path,
        "enabled_plugins": (),
        "follow_up_mode": follow_up_mode,
        "project_trusted": True,
    }
    if keybindings is not None:
        raw["keybindings"] = keybindings
    settings = PySettings.model_validate(raw)
    return (
        PyApp(LocalRuntime(settings, model=FunctionModel(stream_function=stream)), settings),
        started,
        release,
        requests,
    )


def _option_texts(modal: QueueModal) -> list[str]:
    opt_list = modal.query_one("#queue-list", OptionList)
    return [str(opt_list.get_option_at_index(i).prompt) for i in range(opt_list.option_count)]


def _displays(app: PyApp) -> list[str]:
    return [item.display for item in app._state.editable_followups()]


async def _start_and_queue(app: PyApp, pilot, started: asyncio.Event, items: list[str]) -> Composer:
    composer = app.query_one("#composer", Composer)
    composer.load_text("start")
    await pilot.press("enter")
    await asyncio.wait_for(started.wait(), 3)
    for item in items:
        composer.load_text(item)
        await pilot.press("alt+enter")
        await pilot.pause()
    return composer


async def _open_queue(
    app: PyApp, pilot, composer: Composer, submit_key: str = "enter"
) -> QueueModal:
    composer.load_text("/queue")
    await pilot.press(submit_key)
    await pilot.pause()
    assert isinstance(app.screen, QueueModal)
    return app.screen


async def _drain_all(app: PyApp, pilot) -> None:
    async with asyncio.timeout(5):
        while app._turn_state.is_active or len(app._queued_prompts) > 0:
            await pilot.pause()


@pytest.mark.tui
@pytest.mark.parametrize("mode", ["one-at-a-time", "all"])
async def test_queue_modal_edit_middle_of_three_in_both_modes(tmp_path: Path, mode: str) -> None:
    app, started, release, requests = _gated_app(tmp_path, follow_up_mode=mode)
    async with app.run_test(size=(110, 34)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("/queue")
        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, QueueModal)
        assert any(
            "Follow-up queue is empty." in str(c.render()) for c in app.query(SystemNoticeCard)
        )

        await _start_and_queue(app, pilot, started, ["first", "second", "third"])
        modal = await _open_queue(app, pilot, composer)
        assert _option_texts(modal) == ["1. first", "2. second", "3. third"]

        await pilot.press("down", "enter")
        await pilot.pause()
        assert modal.editing is True
        editor = modal.query_one("#queue-editor", TextArea)
        assert editor.text == "second"
        editor.load_text("/literal middle")
        await pilot.press("enter")
        await pilot.pause()

        assert modal.editing is False
        assert _option_texts(modal) == ["1. first", "2. /literal middle", "3. third"]
        await pilot.press("escape")
        await pilot.pause()
        release.set()
        await _drain_all(app, pilot)
        expected = (
            [["start"], ["first"], ["/literal middle"], ["third"]]
            if mode == "one-at-a-time"
            else [["start"], ["first\n\n/literal middle\n\nthird"]]
        )
        assert requests == expected


@pytest.mark.tui
async def test_queue_modal_identical_prompts_cancel_and_remove_to_empty(tmp_path: Path) -> None:
    app, started, release, requests = _gated_app(tmp_path)
    async with app.run_test(size=(110, 34)) as pilot:
        composer = await _start_and_queue(app, pilot, started, ["repeat", "repeat", "repeat"])
        modal = await _open_queue(app, pilot, composer)

        await pilot.press("down", "enter")
        modal.query_one("#queue-editor", TextArea).load_text("repeat-2")
        await pilot.press("enter")
        assert _displays(app) == ["repeat", "repeat-2", "repeat"]

        await pilot.press("down", "enter")
        modal.query_one("#queue-editor", TextArea).load_text("discarded")
        await pilot.press("escape")
        assert modal.editing is False
        assert _displays(app) == ["repeat", "repeat-2", "repeat"]

        await pilot.press("delete")
        assert _displays(app) == ["repeat", "repeat-2"]
        await pilot.press("d")
        assert _displays(app) == ["repeat"]
        await pilot.press("delete")

        assert app._state.editable_followups() == []
        assert _option_texts(modal) == ["No queued follow-ups."]
        assert modal.query_one("#queue-list", OptionList).highlighted is None
        await pilot.press("enter", "delete", "escape")
        await pilot.pause()
        release.set()
        await _drain_all(app, pilot)
        assert requests == [["start"]]


@pytest.mark.tui
async def test_queue_modal_multiline_brackets_blank_validation_and_f1_paste(tmp_path: Path) -> None:
    app, started, release, requests = _gated_app(tmp_path)
    async with app.run_test(size=(110, 34)) as pilot:
        composer = await _start_and_queue(app, pilot, started, ["[bold][brackets][/bold]"])
        composer.load_text("Draft: ")
        composer.move_cursor(composer.document.end)
        composer._handle_paste_text("a\nb\nc\nd")
        saved_draft, saved_pastes = composer.text, dict(composer._pastes)
        assert "[paste #1 +4 lines]" in saved_draft

        await pilot.press("f1")
        await pilot.pause()
        for ch in "Manage queued follow-ups":
            await pilot.press(ch)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, QueueModal)
        modal = app.screen
        assert (composer.text, composer._pastes) == (saved_draft, saved_pastes)
        assert _option_texts(modal) == ["1. [bold][brackets][/bold]"]

        app.run_palette_command("/queue")
        await pilot.pause()
        assert len([s for s in app.screen_stack if isinstance(s, QueueModal)]) == 1

        modal.query_one("#queue-list", OptionList).action_select()
        await pilot.pause()
        assert modal.editing is True
        editor = modal.query_one("#queue-editor", TextArea)
        editor.load_text("   ")
        await pilot.press("enter")
        await pilot.pause()
        assert modal.editing is True
        assert "cannot be empty" in str(modal.query_one("#queue-status", Static).content)

        editor.load_text("line1")
        editor.move_cursor(editor.document.end)
        await pilot.press("shift+enter")
        editor.insert("line2")
        await pilot.press("ctrl+j")
        editor.insert("line3")
        await pilot.press("enter")
        await pilot.pause()

        assert modal.editing is False
        assert app._state.editable_followups()[0].display == "line1\nline2\nline3"
        assert _option_texts(modal) == ["1. line1 line2 line3"]
        assert (composer.text, composer._pastes) == (saved_draft, saved_pastes)
        await pilot.press("escape")
        await pilot.pause()
        release.set()
        await _drain_all(app, pilot)
        assert requests == [["start"], ["line1\nline2\nline3"]]


async def _assert_steering_only_queue_notice(
    app: PyApp, pilot, composer: Composer, text: str
) -> None:
    composer.load_text("/queue")
    await pilot.press("enter")
    await pilot.pause()
    assert not isinstance(app.screen, QueueModal)
    assert any(f"Steering · {text}" in str(card.render()) for card in app.query(SystemNoticeCard))


async def _assert_snapshot_and_resume(
    app: PyApp, pilot, modal: QueueModal, opt_list: OptionList
) -> None:
    rebuilds = 0
    orig_clear = opt_list.clear_options

    def tracked_clear():
        nonlocal rebuilds
        rebuilds += 1
        return orig_clear()

    opt_list.clear_options = tracked_clear
    modal.sync_queue()
    assert rebuilds == 0
    opt_list.clear_options = orig_clear
    overlay = QueueModal(
        app._state, refresh_status=app._refresh_status, append_notice=app._append_notice
    )
    app.push_screen(overlay)
    await pilot.pause()
    app._state.enqueue_prompt("three", "three")
    app.pop_screen()
    await pilot.pause()
    assert _option_texts(modal) == ["1. one", "2. two", "3. three"]


@pytest.mark.tui
async def test_queue_modal_steers_readonly_handoff_and_zero_steer_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, started, release, _requests = _gated_app(tmp_path)
    steer_calls = 0
    original_steer = app.runtime.steer

    async def tracked_steer(thread_id, request):
        nonlocal steer_calls
        steer_calls += 1
        return await original_steer(thread_id, request)

    monkeypatch.setattr(app.runtime, "steer", tracked_steer)

    async with app.run_test(size=(110, 34)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("start")
        await pilot.press("enter")
        await asyncio.wait_for(started.wait(), 3)
        composer.load_text("live-s")
        await pilot.press("enter")
        await pilot.pause()
        await _assert_steering_only_queue_notice(app, pilot, composer, "live-s")
        for item in ("f1", "f2"):
            composer.load_text(item)
            await pilot.press("alt+enter")
            await pilot.pause()

        baseline_steers = steer_calls
        f2_id = app._state.editable_followups()[1].id
        modal = await _open_queue(app, pilot, composer)
        opt_list = modal.query_one("#queue-list", OptionList)
        assert _option_texts(modal) == ["Steering · live-s (read-only)", "1. f1", "2. f2"]
        assert opt_list.get_option_at_index(0).disabled is True
        assert opt_list.highlighted == 1

        await pilot.press("down")
        await pilot.pause()
        assert opt_list.get_option_at_index(opt_list.highlighted).id == f2_id

        handoff_steers(app._state)
        app._refresh_status()
        await pilot.pause()
        assert _option_texts(modal) == ["Late steer · live-s (read-only)", "1. f1", "2. f2"]
        assert opt_list.get_option_at_index(0).disabled is True
        assert opt_list.get_option_at_index(opt_list.highlighted).id == f2_id

        await pilot.press("enter")
        await pilot.pause()
        modal.query_one("#queue-editor", TextArea).load_text("f2-edited")
        await pilot.press("enter")
        await pilot.pause()
        await pilot.press("up", "delete")
        await pilot.pause()

        assert steer_calls == baseline_steers
        assert [item.display for item in app._state.editable_followups()] == ["f2-edited"]
        await pilot.press("escape")
        await pilot.pause()
        release.set()
        await _drain_all(app, pilot)


@pytest.mark.tui
async def test_queue_modal_narrow_layout_remapped_keys_and_esc_keeps_run_active(
    tmp_path: Path,
) -> None:
    keys = {
        "tui.select.up": "f9",
        "tui.select.down": "f8",
        "tui.select.confirm": "f11",
        "tui.select.cancel": "f10",
    }
    app, started, release, _requests = _gated_app(tmp_path, keybindings=keys)
    async with app.run_test(size=(60, 18)) as pilot:
        composer = await _start_and_queue(app, pilot, started, ["one", "two"])
        composer.load_text("/queue")
        await pilot.press("f10", "enter")
        await pilot.pause()
        assert isinstance(app.screen, QueueModal)
        modal = app.screen

        browse_hint = str(modal.query_one("#queue-hint", Static).content)
        assert "F11 edit" in browse_hint
        assert "F10 close" in browse_hint

        opt_list = modal.query_one("#queue-list", OptionList)
        await pilot.press("f8")
        await pilot.pause()
        assert opt_list.highlighted == 1
        await pilot.press("f9")
        await pilot.pause()
        assert opt_list.highlighted == 0

        await pilot.press("f11")
        await pilot.pause()
        assert modal.editing is True
        edit_hint = str(modal.query_one("#queue-hint", Static).content)
        assert "F11 save" in edit_hint
        assert "F10 cancel" in edit_hint
        assert "leading / or ! stays literal text" in edit_hint

        editor = modal.query_one("#queue-editor", TextArea)
        await pilot.press("shift+enter")
        editor.insert("line2")
        assert editor.cursor_location[0] == 1
        await pilot.press("up")
        await pilot.pause()
        assert editor.cursor_location[0] == 0

        await pilot.press("f10")
        await pilot.pause()
        assert modal.editing is False
        assert app._turn_state.is_active is True
        await _assert_snapshot_and_resume(app, pilot, modal, opt_list)

        await pilot.press("f10")
        await pilot.pause()
        assert not isinstance(app.screen, QueueModal)
        assert app._turn_state.is_active is True

        release.set()
        await _drain_all(app, pilot)
