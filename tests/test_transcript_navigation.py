"""Transcript navigation in live and restored sessions."""

from pathlib import Path

import pytest
from ag_ui.core import AssistantMessage, MessagesSnapshotEvent, UserMessage
from pydantic_ai.models.test import TestModel as LocalModel
from textual.widgets import Static

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.composer import Composer
from py_agent.interfaces.tui.lifecycle import TranscriptScroll
from py_agent.interfaces.tui.session_ops import hydrate_snapshot_messages
from py_agent.interfaces.tui.widgets import UserMessageCard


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
