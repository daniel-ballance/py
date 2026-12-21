"""Search actual Markdown and tool output at the small terminal size."""

import json
from pathlib import Path

import pytest
from ag_ui.core import (
    AssistantMessage,
    FunctionCall,
    MessagesSnapshotEvent,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from pydantic import ValidationError
from pydantic_ai.models.test import TestModel as LocalModel
from textual import events

from py_agent.config import PySettings
from py_agent.config.keybindings import CLOSE_SEARCH, NEXT_MATCH, PREVIOUS_MATCH, SEARCH
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.interfaces.tui.transcript import replay
from py_agent.interfaces.tui.transcript.lifecycle import TranscriptScroll
from py_agent.interfaces.tui.transcript.search import SearchInput
from py_agent.interfaces.tui.transcript.widgets import AssistantMessageView, UserMessageCard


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


def _app(tmp_path: Path) -> PyApp:
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    return PyApp(LocalRuntime(settings, model=LocalModel()), settings)


@pytest.mark.tui
async def test_search_window_focus(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        await app.query_one("#transcript").mount(UserMessageCard("needle"))
        await pilot.press(*"before", "ctrl+shift+f", *"need")
        bar = app.query_one(SearchInput)
        assert str(bar.border_title) == "Search 1/1"
        app.post_message(events.AppBlur())
        await pilot.pause()
        assert app.focused is None
        app.post_message(events.AppFocus())
        await pilot.pause()
        assert app.focused is bar
        await pilot.press("l", "e")
        assert bar.value == "needle"
        assert str(bar.border_title) == "Search 1/1"
        await pilot.press("escape", *"AFTER")
        assert app.query_one(Composer).text == "beforeAFTER"


@pytest.mark.tui
async def test_search_stream_refresh(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        transcript = app.query_one("#transcript")
        reply = AssistantMessageView()
        await transcript.mount(reply)
        await pilot.press("ctrl+shift+f", *"quartz")
        bar = app.query_one(SearchInput)
        assert str(bar.border_title) == "Search 0/0"
        await reply.append_delta("Quartz and ")
        await reply.append_delta("quartz")
        await reply.finish()
        await pilot.pause(0.4)
        assert str(bar.border_title) == "Search 1/2"
        await pilot.press("enter")
        selected = app.screen.selections.copy()
        await transcript.mount(UserMessageCard("Quartz"), before=reply)
        await transcript.mount(AssistantMessageView("words " * 350 + "quartz"))
        await pilot.pause(0.4)
        assert str(bar.border_title) == "Search 3/4"
        assert app.screen.selections == selected
        await reply.remove()
        await pilot.pause(0.4)
        assert str(bar.border_title) == "Search 1/2"
        assert app.screen.selections != selected
        await pilot.press("escape")


async def _searched_history(app: PyApp, pilot) -> TranscriptScroll:
    transcript = app.query_one("#transcript", TranscriptScroll)
    await transcript.mount_all([UserMessageCard(f"entry {index}\n\nfiller") for index in range(40)])
    await pilot.pause()
    transcript.snap_to_bottom()
    await pilot.press("ctrl+shift+f", *"entry 39")
    await pilot.pause(0.3)
    return transcript


@pytest.mark.tui
async def test_open_search_does_not_pull_the_reader_back_to_its_match(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        transcript = await _searched_history(app, pilot)
        bar = app.query_one(SearchInput)
        app.screen.clear_selection()
        transcript.scroll_page_up(animate=False)
        await pilot.pause(0.4)
        assert transcript.scroll_y < transcript.max_scroll_y - 1
        assert app._jump_to_end.display
        assert str(bar.border_title) == "Search 1/1"
        assert app.screen.selections


@pytest.mark.tui
async def test_search_closes_when_focus_moves_on_while_the_app_is_blurred(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        transcript = await _searched_history(app, pilot)
        app.post_message(events.AppBlur())
        await pilot.pause()
        assert app.focused is None
        app.query_one(Composer).focus()
        await pilot.pause()
        assert not app.query(SearchInput)
        assert not app.screen.selections
        await pilot.press("pageup")
        await pilot.pause(0.4)
        assert transcript.scroll_y < transcript.max_scroll_y - 1


@pytest.mark.tui
async def test_a_query_typed_in_one_burst_reveals_its_first_match(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        transcript = app.query_one("#transcript", TranscriptScroll)
        fence = "\n\n```python\nx = 1\n```"
        replies = []
        for index in range(30):
            tail = " zebracorn here" if index in {12, 13} else " zeb"
            card = ToolCallCard("shell", f"t{index}", collapsed=True)
            replies += [
                UserMessageCard(f"prompt {index}"),
                AssistantMessageView("words " * 50 + tail + fence),
                card,
            ]
        await transcript.mount_all(replies)
        for card in transcript.query(ToolCallCard):
            card.set_result("line\n" * 30)
        await pilot.pause()
        transcript.snap_to_bottom()
        await pilot.press("ctrl+shift+f")
        bar = app.query_one(SearchInput)
        for length in range(1, len("zebracorn") + 1):
            bar.value = "zebracorn"[:length]
        await pilot.pause(0.3)
        assert str(bar.border_title) == "Search 1/2"
        ((widget, _),) = app.screen.selections.items()
        assert widget.region.overlaps(transcript.region)


@pytest.mark.tui
async def test_closing_search_before_it_reveals_a_match_leaves_the_view_alone(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        transcript = await _searched_history(app, pilot)
        transcript.scroll_home(animate=False)
        await pilot.pause()
        bar = app.query_one(SearchInput)
        bar.value = "entry 3"
        app.query_one(Composer).focus()
        await pilot.pause(0.3)
        assert not app.query(SearchInput)
        assert transcript.scroll_y == 0


TABLE = "| A | B | C |\n|---|---|---|\n" + "".join(f"| a{i} | b{i} | c{i} |\n" for i in range(150))
PROSE = "\n\n".join(["The cartography of the old kingdom was mapped by hand. " * 6] * 12)


def _session_with_long_tool_output() -> MessagesSnapshotEvent:
    messages: list[UserMessage | AssistantMessage | ToolMessage] = []
    for turn in range(40):
        call = ToolCall(
            id=f"c{turn}",
            function=FunctionCall(name="shell", arguments=json.dumps({"command": f"seq {turn}"})),
        )
        body = {15: TABLE, 16: PROSE}.get(turn, f"answer {turn} " * 40)
        prompt = "text-adventure prompt" if turn == 17 else f"prompt {turn}"
        output = "\n".join(f"out {turn}.{line}" for line in range(60))
        messages += [
            UserMessage(id=f"u{turn}", content=prompt),
            AssistantMessage(id=f"a{turn}", content=body, tool_calls=[call]),
            ToolMessage(id=f"t{turn}", tool_call_id=call.id, content=output),
        ]
    return MessagesSnapshotEvent(messages=messages)


@pytest.mark.tui
async def test_first_match_stays_revealed_while_expanded_tool_output_above_it_grows(
    tmp_path: Path,
):
    app = _app(tmp_path)
    async with app.run_test(size=(158, 50)) as pilot:
        transcript = app.query_one("#transcript", TranscriptScroll)
        await replay.hydrate_snapshot_messages(transcript, _session_with_long_tool_output())
        await pilot.pause(0.5)
        for query in ("prompt 16", "text-adventure"):
            transcript.snap_to_bottom()
            await pilot.pause()
            await pilot.press("ctrl+shift+f")
            await pilot.pause()
            bar = app.query_one(SearchInput)
            for length in range(1, len(query) + 1):
                bar.value = query[:length]
            await pilot.pause(0.5)
            assert str(bar.border_title) == "Search 1/1"
            ((widget, _),) = app.screen.selections.items()
            assert widget.region.overlaps(transcript.region), query
            await pilot.press("escape")
            await pilot.pause()
