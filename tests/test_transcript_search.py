"""Search actual Markdown and tool output at the small terminal size."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_ai.models.test import TestModel as LocalModel

from py_agent.config import PySettings
from py_agent.config.keybindings import CLOSE_SEARCH, NEXT_MATCH, PREVIOUS_MATCH, SEARCH
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.composer import Composer
from py_agent.interfaces.tui.tool_card import ToolCallCard
from py_agent.interfaces.tui.transcript_search import SearchInput
from py_agent.interfaces.tui.widgets import AssistantMessageView, UserMessageCard


def test_search_validation():
    for keys in ({CLOSE_SEARCH: []}, {NEXT_MATCH: "escape"}, {SEARCH: "enter"}):
        with pytest.raises(ValidationError):
            PySettings.model_validate({"keybindings": keys})


@pytest.mark.tui
@pytest.mark.parametrize("remap", [False, True])
async def test_transcript_search(tmp_path: Path, remap):
    keys = (
        {SEARCH: "f5", NEXT_MATCH: "f6", PREVIOUS_MATCH: "f7", CLOSE_SEARCH: "f8"} if remap else {}
    )
    settings = PySettings.model_validate(
        {"workspace": tmp_path, "enabled_plugins": (), "keybindings": keys}
    )
    app = PyApp(LocalRuntime(settings, model=LocalModel()), settings)
    async with app.run_test(size=(60, 18)) as pilot:
        transcript = app.query_one("#transcript")
        composer = app.query_one(Composer)
        card = ToolCallCard("shell", "tool", collapsed=True)
        await transcript.mount(
            UserMessageCard("**PIN**"), AssistantMessageView("word " * 300 + "Pin"), card
        )
        card.set_result("linea\n" * 40 + "pin")
        await pilot.press("d", keys.get(SEARCH, "ctrl+shift+f"))
        bar = app.query_one(SearchInput)
        assert app.focused is bar
        assert ("F8 close" if remap else "Esc close") in str(bar.border_subtitle)
        await pilot.press("z")
        assert str(bar.border_title) == "Search 0/0"
        await pilot.press("backspace", "p", "i", "n")

        def check(index, expected):
            assert str(bar.border_title) == f"Search {index}/3"
            ((widget, selection),) = app.screen.selections.items()
            assert selection.extract(str(widget.render())) == expected
            assert widget.region.overlaps(transcript.region)

        check(1, "PIN")
        top = transcript.scroll_y
        await pilot.press(keys.get(NEXT_MATCH, "enter"))
        check(2, "Pin")
        assert transcript.scroll_y > top
        await pilot.press(keys.get(NEXT_MATCH, "ctrl+g"))
        check(3, "pin")
        await pilot.press(keys.get(NEXT_MATCH, "enter"))
        check(1, "PIN")
        await pilot.press(keys.get(PREVIOUS_MATCH, "shift+enter"))
        check(3, "pin")
        await pilot.press(keys.get(PREVIOUS_MATCH, "ctrl+shift+g"))
        check(2, "Pin")
        await pilot.press(keys.get(CLOSE_SEARCH, "escape"))
        assert app.focused is composer
        assert composer.text == "d"
        assert not app.screen.selections
        assert not card._expanded
