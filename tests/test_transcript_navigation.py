"""Transcript navigation in live and restored sessions."""

from pathlib import Path

import pytest
from ag_ui.core import AssistantMessage, MessagesSnapshotEvent, UserMessage
from pydantic import ValidationError
from pydantic_ai.models.test import TestModel as LocalModel
from textual.widgets import Static

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp, SessionTreeModal
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.keys.hotkeys import format_hotkeys_reference, label, shortcut
from py_agent.interfaces.tui.modals.model_modal import ModelPickerModal
from py_agent.interfaces.tui.transcript.lifecycle import TranscriptScroll
from py_agent.interfaces.tui.transcript.replay import hydrate_snapshot_messages
from py_agent.interfaces.tui.transcript.search import SearchInput
from py_agent.interfaces.tui.transcript.widgets import UserMessageCard
from py_agent.protocol import SessionSummary
from tests.pilot_helpers import wait_for_screen


@pytest.mark.tui
@pytest.mark.parametrize("replay", [False, True])
async def test_prompt_jumps_and_half_pages(tmp_path: Path, *, replay: bool):
    keys = {
        "tui.altScreen.previousPrompt": "f6",
        "tui.altScreen.nextPrompt": "f7",
        "tui.altScreen.halfPageUp": "f8",
        "tui.altScreen.halfPageDown": "f9",
    }
    settings = PySettings.model_validate(
        {"workspace": tmp_path, "enabled_plugins": (), "keybindings": keys if replay else {}}
    )
    app = PyApp(LocalRuntime(settings, model=LocalModel()), settings)
    async with app.run_test() as pilot:
        transcript = app.query_one(TranscriptScroll)
        reply = "answer\n\n" * 32
        if replay:
            snapshot = MessagesSnapshotEvent(
                messages=[
                    UserMessage(id="u1", content="first"),
                    AssistantMessage(id="a1", content=reply),
                    UserMessage(id="u2", content="second"),
                    AssistantMessage(id="a2", content=reply),
                ]
            )
            await hydrate_snapshot_messages(transcript, snapshot)
        else:
            for prompt in ("first", "second"):
                await transcript.mount(UserMessageCard(prompt), Static(reply))
        await pilot.pause()
        first, second = transcript.query(UserMessageCard)
        composer = app.query_one(Composer)
        composer.load_text("keep this draft")
        previous, following = "ctrl+shift+up", "ctrl+shift+down"
        if replay:
            await pilot.press(previous)
            assert transcript.scroll_y == transcript.max_scroll_y
            previous, following = "f6", "f7"
        else:
            assert not settings.keybindings["tui.altScreen.halfPageUp"]
            assert not settings.keybindings["tui.altScreen.halfPageDown"]
        await pilot.press(previous)
        assert transcript.scroll_y == second.virtual_region.y
        await pilot.press(previous, previous)
        assert transcript.scroll_y == first.virtual_region.y
        await pilot.press(following, following)
        assert transcript.scroll_y == second.virtual_region.y
        if replay:
            half = transcript.scrollable_content_region.height // 2
            await pilot.press("f8")
            assert transcript.scroll_y == second.virtual_region.y - half
            await pilot.press("f9")
            assert transcript.scroll_y == second.virtual_region.y
        assert composer.text == "keep this draft"


@pytest.mark.tui
async def test_terminal_fallbacks(tmp_path: Path):
    settings = PySettings.model_validate(
        {"workspace": tmp_path, "enabled_plugins": (), "keybindings": {}}
    )
    app = PyApp(LocalRuntime(settings, model=LocalModel()), settings)
    async with app.run_test(size=(60, 18)) as pilot:
        hotkeys = format_hotkeys_reference(settings.keybindings)
        for action, fallback, pi in (
            ("tui.altScreen.search", "Alt+G", "Ctrl+Shift+F"),
            ("tui.altScreen.previousPrompt", "Alt+K", "Ctrl+Shift+Up"),
            ("tui.altScreen.nextPrompt", "Alt+J", "Ctrl+Shift+Down"),
            ("app.tree.filter.cycleBackward", "Alt+I", "Ctrl+Shift+O"),
        ):
            assert shortcut(action) == fallback
            assert f"{fallback} / {pi}" in hotkeys
        transcript = app.query_one(TranscriptScroll)
        first, second = UserMessageCard("first"), UserMessageCard("second")
        await transcript.mount(first, Static("reply\n" * 30), second, Static("end\n" * 30))
        await pilot.pause()
        await pilot.press("alt+k", "alt+k")
        assert transcript.scroll_y == first.virtual_region.y
        await pilot.press("alt+j")
        assert transcript.scroll_y == second.virtual_region.y
        await pilot.press("alt+g")
        assert isinstance(app.focused, SearchInput)
        await pilot.press("escape")
        modal = SessionTreeModal([SessionSummary(thread_id="root", run_count=1)], "root")
        app.push_screen(modal)
        await pilot.pause()
        await pilot.press("alt+i")
        status = str(modal.query_one("#tree-filter", Static).content)
        assert "Filter: userOnly" in status  # backward cycling skips views identical to default
        assert "Alt+I prev" in status


@pytest.mark.parametrize(
    ("custom", "action", "kept"),
    [
        ({"app.model.select": "alt+g"}, "tui.altScreen.search", ("ctrl+shift+f",)),
        ({"tui.editor.cursorDown": "alt+j"}, "tui.altScreen.nextPrompt", ("ctrl+shift+down",)),
        ({"tui.editor.cursorUp": "alt+k"}, "tui.altScreen.previousPrompt", ("ctrl+shift+up",)),
        ({"tui.select.up": "alt+i"}, "app.tree.filter.cycleBackward", ("ctrl+shift+o",)),
        ({"app.tree.editLabel": "alt+i"}, "app.tree.filter.cycleBackward", ("ctrl+shift+o",)),
    ],
)
def test_explicit_bindings_take_fallback_chords(custom, action, kept):
    keys = PySettings.model_validate({"keybindings": custom}).keybindings
    assert keys[action] == kept
    assert next(iter(custom.values())) in keys[next(iter(custom))]
    assert "Alt" not in label(keys, action)


def test_fallbacks_stay_outside_conflicting_scope_and_duplicates_still_fail():
    keys = PySettings.model_validate({"keybindings": {"app.session.rename": "alt+g"}}).keybindings
    assert keys["tui.altScreen.search"] == ("alt+g", "ctrl+shift+f")
    explicit = {"app.model.select": "alt+g", "tui.altScreen.search": "alt+g"}
    with pytest.raises(ValidationError, match="already assigned"):
        PySettings.model_validate({"keybindings": explicit})


@pytest.mark.tui
async def test_custom_alt_g_opens_model_picker(tmp_path: Path):
    settings = PySettings.model_validate(
        {"workspace": tmp_path, "enabled_plugins": (), "keybindings": {"app.model.select": "alt+g"}}
    )
    app = PyApp(LocalRuntime(settings, model=LocalModel()), settings)
    async with app.run_test(size=(60, 18)) as pilot:
        assert shortcut("tui.altScreen.search") == "Ctrl+Shift+F"
        await pilot.press("alt+g")
        await wait_for_screen(app, pilot, ModelPickerModal)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        await pilot.press("ctrl+shift+f")
        assert isinstance(app.focused, SearchInput)
