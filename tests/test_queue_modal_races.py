"""Headless Textual Pilot tests for QueueModal delivery races and edge cases."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

import pytest
from pydantic_ai.messages import ModelMessage, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from textual.widgets import OptionList, Static, TextArea

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.input.pending import PendingPrompt
from py_agent.interfaces.tui.input.steering import queue_notice
from py_agent.interfaces.tui.modals.queue_modal import QueueModal
from py_agent.interfaces.tui.transcript.widgets import SystemNoticeCard
from tests.pilot_helpers import wait_for_screen, wait_until, wait_until_idle


def _gated_app(
    tmp_path: Path, *, follow_up_mode: Literal["one-at-a-time", "all"] = "one-at-a-time"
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

    settings = PySettings(
        workspace=tmp_path, enabled_plugins=(), follow_up_mode=follow_up_mode, project_trusted=True
    )
    return (
        PyApp(LocalRuntime(settings, model=FunctionModel(stream_function=stream)), settings),
        started,
        release,
        requests,
    )


async def _start_queue_open(
    app: PyApp, pilot, started: asyncio.Event, items: list[str]
) -> tuple[Composer, QueueModal]:
    composer = app.query_one("#composer", Composer)
    composer.load_text("start")
    await pilot.press("enter")
    await asyncio.wait_for(started.wait(), 3)
    for item in items:
        composer.load_text(item)
        await pilot.press("alt+enter")
        await pilot.pause()
    composer.load_text("/queue")
    await pilot.press("enter")
    modal = await wait_for_screen(app, pilot, QueueModal)
    return composer, modal


async def _drain_all(app: PyApp, pilot) -> None:
    await wait_until_idle(app, pilot, max_wait=5.0)


@pytest.mark.tui
@pytest.mark.parametrize("mode", ["one-at-a-time", "all"])
async def test_delivery_race_saves_revision_to_composer_with_no_duplicate(
    tmp_path: Path, mode: Literal["one-at-a-time", "all"]
) -> None:
    app, started, release, requests = _gated_app(tmp_path, follow_up_mode=mode)
    async with app.run_test(size=(110, 34)) as pilot:
        composer, modal = await _start_queue_open(app, pilot, started, ["orig-1", "orig-2"])
        first_record = app._state.editable_followups()[0]

        composer.load_text("Keep draft ")
        composer.move_cursor(composer.document.end)
        composer._handle_paste_text("p1\np2\np3\np4")
        saved_pastes = dict(composer._pastes)

        await pilot.press("enter")
        await pilot.pause()
        assert modal.editing is True
        modal.query_one("#queue-editor", TextArea).load_text("revised-1")

        release.set()
        async with asyncio.timeout(5):
            while not first_record.claimed:
                await pilot.pause()
        await pilot.pause()

        assert "already sent" in str(modal.query_one("#queue-status", Static).content)
        assert modal.editing is True

        await pilot.press("enter")
        await pilot.pause()
        assert modal.editing is False
        assert not isinstance(app.screen, QueueModal)
        assert app.focused is composer
        assert "Keep draft " in composer.text
        assert "[paste #1 +4 lines]" in composer.text
        assert "revised-1" in composer.text
        assert composer._pastes == saved_pastes
        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert any("already sent" in text and "composer" in text for text in notices)

        await _drain_all(app, pilot)
        expected = (
            [["start"], ["orig-1"], ["orig-2"]]
            if mode == "one-at-a-time"
            else [["start"], ["orig-1\n\norig-2"]]
        )
        assert requests == expected


@pytest.mark.tui
async def test_stale_unchanged_save_and_esc_discard_leave_composer_untouched(
    tmp_path: Path,
) -> None:
    app, started, release, requests = _gated_app(tmp_path)
    async with app.run_test(size=(110, 34)) as pilot:
        composer, modal = await _start_queue_open(app, pilot, started, ["orig-1"])
        first_record = app._state.editable_followups()[0]
        composer.load_text("Untouched draft")

        await pilot.press("enter")
        await pilot.pause()
        release.set()
        async with asyncio.timeout(5):
            while not first_record.claimed:
                await pilot.pause()
        await pilot.pause()

        await pilot.press("enter")
        await pilot.pause()
        assert modal.editing is False
        assert composer.text == "Untouched draft"
        assert "no changes were saved" in str(modal.query_one("#queue-status", Static).content)

        await _drain_all(app, pilot)
        second_record = app._state.enqueue_prompt("orig-2", "orig-2")
        app._refresh_status()
        await pilot.pause()
        await pilot.press("down", "enter")
        await pilot.pause()
        assert modal.editing is True
        modal.query_one("#queue-editor", TextArea).load_text("discard-me")

        app._state.queued_prompts.popleft()
        second_record.claimed = True
        app._refresh_status()
        await pilot.pause()
        assert "already sent" in str(modal.query_one("#queue-status", Static).content)

        await pilot.press("escape")
        await pilot.pause()
        assert modal.editing is False
        assert isinstance(app.screen, QueueModal)
        assert composer.text == "Untouched draft"

        await pilot.press("escape")
        await pilot.pause()
        await _drain_all(app, pilot)
        assert requests == [["start"], ["orig-1"]]


@pytest.mark.tui
async def test_non_claimed_disappearance_via_queue_clear(tmp_path: Path) -> None:
    app, started, release, _requests = _gated_app(tmp_path)
    async with app.run_test(size=(110, 34)) as pilot:
        composer, modal = await _start_queue_open(app, pilot, started, ["will-clear"])

        await pilot.press("enter")
        await pilot.pause()
        modal.query_one("#queue-editor", TextArea).load_text("recovered-after-clear")

        await queue_notice(app.runtime, app._state, clear=True)
        app._refresh_status()
        await pilot.pause()
        assert "no longer queued" in str(modal.query_one("#queue-status", Static).content)

        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, QueueModal)
        assert app.focused is composer
        assert composer.text == "recovered-after-clear"
        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert any("no longer queued" in text and "composer" in text for text in notices)

        app._state.enqueue_prompt("will-clear-2", "will-clear-2")
        app._refresh_status()
        app.run_palette_command("/queue")
        modal = await wait_for_screen(app, pilot, QueueModal)
        await pilot.pause()
        composer.load_text("Keep me")
        await pilot.press("enter")
        await pilot.pause()
        assert modal.editing is True
        await queue_notice(app.runtime, app._state, clear=True)
        app._refresh_status()
        await pilot.pause()

        await pilot.press("enter")
        await wait_until(pilot, lambda: not modal.editing, description="queue edit to close")
        assert isinstance(app.screen, QueueModal)
        assert composer.text == "Keep me"
        assert "no longer queued; no changes were saved." in str(
            modal.query_one("#queue-status", Static).content
        )

        await pilot.press("escape")
        await pilot.pause()
        release.set()
        await _drain_all(app, pilot)


@pytest.mark.tui
async def test_pre_sync_stale_selection_before_enter_and_delete(tmp_path: Path) -> None:
    app, started, release, _requests = _gated_app(tmp_path)
    async with app.run_test(size=(110, 34)) as pilot:
        _composer, modal = await _start_queue_open(app, pilot, started, ["first", "second"])

        app._state.queued_prompts.popleft()
        await pilot.press("enter")
        await pilot.pause()
        assert modal.editing is False
        assert modal.query_one("#queue-list", OptionList).highlighted is None
        assert str(modal.query_one("#queue-status", Static).content) == (
            "That follow-up is no longer queued."
        )

        await pilot.press("down")
        await pilot.pause()
        assert modal.query_one("#queue-list", OptionList).highlighted == 0
        modal.query_one("#queue-status", Static).update("")
        app._state.queued_prompts.popleft()
        await pilot.press("delete")
        await pilot.pause()
        assert str(modal.query_one("#queue-status", Static).content) == (
            "That follow-up is no longer queued."
        )
        assert modal.query_one("#queue-list", OptionList).highlighted is None

        await pilot.press("escape")
        await pilot.pause()
        release.set()
        await _drain_all(app, pilot)


@pytest.mark.tui
async def test_non_editable_generated_prompt_and_defensive_noops(tmp_path: Path) -> None:
    app, started, release, _requests = _gated_app(tmp_path)
    async with app.run_test(size=(110, 34)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("start")
        await pilot.press("enter")
        await asyncio.wait_for(started.wait(), 3)

        composer.load_text("live-s")
        await pilot.press("enter")
        await pilot.pause()
        app._state.queued_prompts.append(PendingPrompt("Generated body", "/skill:audit"))
        app._state.enqueue_prompt("editable", "editable")
        app._refresh_status()

        composer.load_text("/queue")
        await pilot.press("enter")
        modal = await wait_for_screen(app, pilot, QueueModal)
        await pilot.pause()

        await pilot.press("shift+enter", "enter")
        await pilot.pause()
        assert modal.editing is False
        assert str(modal.query_one("#queue-status", Static).content) == (
            "Generated prompts cannot be edited in place; press Del to remove."
        )

        await pilot.press("delete")
        await pilot.pause()
        assert [item.display for item in app._state.editable_followups()] == ["editable"]

        await pilot.press("enter")
        await pilot.pause()
        assert modal.editing is True
        modal.action_remove_selected()
        await pilot.press("escape")
        await pilot.pause()

        await pilot.press("delete")
        await pilot.pause()
        assert app._state.editable_followups() == []
        assert modal.query_one("#queue-list", OptionList).highlighted is None
        await pilot.press("enter", "delete", "escape")
        await pilot.pause()

        release.set()
        await _drain_all(app, pilot)
