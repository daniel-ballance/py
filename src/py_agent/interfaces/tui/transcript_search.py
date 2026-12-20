"""Transient search over rendered transcript content, using Textual's selection highlight."""

import re
from collections.abc import Iterator
from typing import ClassVar

from textual.content import Content
from textual.geometry import Offset
from textual.selection import Selection
from textual.widgets import Input, Static

from py_agent.config.keybindings import CLOSE_SEARCH, NEXT_MATCH, PREVIOUS_MATCH, Keybindings
from py_agent.interfaces.tui.hotkeys import shortcut
from py_agent.interfaces.tui.tool_card import ToolCallCard


def _matches(widget: Static, pattern: re.Pattern[str]) -> Iterator[tuple[Static, Selection]]:
    visual = widget.render()
    if isinstance(visual, Content) and widget.display:
        for y, line in enumerate(visual.plain.split("\n")):
            for hit in pattern.finditer(line):
                yield widget, Selection(Offset(hit.start(), y), Offset(hit.end(), y))


class SearchInput(Input):
    """Keep search keys and temporary tool expansion local to the search session."""

    DEFAULT_CSS: ClassVar[str] = "SearchInput { height: 3; width: 100%; }"

    def on_mount(self) -> None:
        self.placeholder = "Search transcript"
        self.border_title = "Search 0/0"
        self.border_subtitle = (
            f"{shortcut(NEXT_MATCH)} next · {shortcut(PREVIOUS_MATCH)} prev · "
            f"{shortcut(CLOSE_SEARCH)} close"
        )
        self.position = 0
        self.cards = [
            (card, card.set_expanded(expanded=True))
            for card in reversed(list(self.screen.query(ToolCallCard)))
        ]
        self.focus()

    def on_blur(self) -> None:
        self.screen.selections = {}
        for card, expanded in reversed(self.cards):
            card.set_expanded(expanded=expanded)
        self.remove()

    def route_search(self, keys: Keybindings, key: str) -> bool:
        if key in keys[CLOSE_SEARCH]:
            self.screen.query_one("#composer").focus()
        elif key in keys[NEXT_MATCH]:
            self._find(1)
        elif key in keys[PREVIOUS_MATCH]:
            self._find(-1)
        else:
            return key in {"escape", "tab", "shift+tab"}
        return True

    def on_input_changed(self) -> None:
        self.position = 0
        self._find(0)

    def _find(self, step: int) -> None:
        transcript = self.screen.query_one("#transcript")
        pattern = re.compile(re.escape(self.value), re.IGNORECASE)
        hits = (
            [hit for widget in transcript.query(Static) for hit in _matches(widget, pattern)]
            if self.value
            else []
        )
        if not hits:
            self.border_title = "Search 0/0"
            self.screen.selections = {}
            return
        self.position = (self.position + step) % len(hits)
        self.border_title = f"Search {self.position + 1}/{len(hits)}"
        widget, selection = hits[self.position]
        self.screen.selections = {widget: selection}
        start = selection.start or Offset()
        text = str(widget.render()).split("\n")
        prefix = "\n".join([*text[: start.y], text[start.y][: start.x + 1]])
        row = len(Content(prefix).wrap(max(1, widget.content_size.width))) - 1
        delta = widget.content_region.y + row - transcript.content_region.center[1]
        transcript.scroll_relative(y=delta, animate=False, immediate=True)
