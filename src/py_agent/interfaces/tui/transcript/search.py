"""Transient search over rendered transcript content, using Textual's selection highlight."""

import re
from collections.abc import Iterator
from typing import ClassVar

from textual.content import Content
from textual.geometry import Offset
from textual.screen import Screen
from textual.selection import Selection
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Input, Static

from py_agent.config.keybindings import CLOSE_SEARCH, NEXT_MATCH, PREVIOUS_MATCH, Keybindings
from py_agent.interfaces.tui.keys.hotkeys import shortcut
from py_agent.interfaces.tui.tools.card import ToolCallCard


def _matches(widget: Static, pattern: re.Pattern[str]) -> Iterator[tuple[Widget, Selection]]:
    visual = widget.render()
    if isinstance(visual, Content) and widget.display:
        for y, line in enumerate(visual.plain.split("\n")):
            for hit in pattern.finditer(line):
                yield widget, Selection(Offset(hit.start(), y), Offset(hit.end(), y))


REVEAL_PASSES = 4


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
        self._pending: Timer | None = None
        self._closed = False
        self._target: tuple[Widget, Selection] | None = None
        self.screen.screen_layout_refresh_signal.subscribe(self, self._schedule_refresh)
        self.watch(self.screen, "focused", self._focus_moved, init=False)
        self.focus()

    def _schedule_refresh(self, _screen: Screen) -> None:
        """Coalesce bursts of Markdown and tool updates, even at unchanged height."""
        if not self.value or self._pending is not None:
            return
        self._pending = self.set_timer(0.15, self._refresh_matches)

    def _refresh_matches(self) -> None:
        """Recount and keep a match highlighted as content changes, leaving the view alone."""
        self._pending = None
        hits = self._hits()
        current = next(iter(self.screen.selections.items()), None)
        if current in hits:
            self.position = hits.index(current)
        elif hits:
            self.position %= len(hits)
            self.screen.selections = dict([hits[self.position]])
        else:
            self.screen.selections = {}
        self._count(len(hits))

    def on_blur(self) -> None:
        """Leave search mounted so Textual can restore focus after app blur."""
        self._focus_moved(self.screen.focused)

    def _focus_moved(self, focused: Widget | None) -> None:
        if self._closed or focused in (None, self):
            return
        self._closed = True
        self.screen.screen_layout_refresh_signal.unsubscribe(self)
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

    def _count(self, total: int) -> None:
        title = f"Search {self.position + 1 if total else 0}/{total}"
        if self.border_title != title:
            self.border_title = title

    def _hits(self) -> list[tuple[Widget, Selection]]:
        if not self.value:
            return []
        transcript = self.screen.query_one("#transcript")
        pattern = re.compile(re.escape(self.value), re.IGNORECASE)
        return [hit for widget in transcript.query(Static) for hit in _matches(widget, pattern)]

    def _find(self, step: int) -> None:
        hits = self._hits()
        if not hits:
            self._count(0)
            self.screen.selections = {}
            return
        self.position = (self.position + step) % len(hits)
        self._count(len(hits))
        widget, selection = hits[self.position]
        self.screen.selections = {widget: selection}
        if self._target is None:
            self.call_after_refresh(self._reveal, REVEAL_PASSES)
        self._target = (widget, selection)

    def _reveal(self, passes: int) -> None:
        """Centre the match after layout settles, again while expanded cards above still grow."""
        target = self._target
        if target is None or self._closed or not target[0].is_mounted:
            self._target = None
            return
        widget, selection = target
        transcript = self.screen.query_one("#transcript")
        start = selection.start or Offset()
        text = str(widget.render()).split("\n")
        prefix = "\n".join([*text[: start.y], text[start.y][: start.x + 1]])
        row = len(Content(prefix).wrap(max(1, widget.content_size.width))) - 1
        delta = widget.content_region.y + row - transcript.content_region.center[1]
        before = transcript.scroll_y
        transcript.scroll_relative(y=delta, animate=False, immediate=True)
        if passes > 1 and transcript.scroll_y != before:
            self.call_after_refresh(self._reveal, passes - 1)
        else:
            self._target = None
