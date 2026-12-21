"""Character search and a composer-local, bounded kill ring."""

from collections import deque

from textual import events
from textual.widgets import TextArea

from py_agent.interfaces.tui.input.file_index import location_to_offset, offset_to_location

RING_ENTRIES = 32
RING_BYTES = 1024 * 1024
_MODIFIERS = {
    side + name
    for side in ("", "left_", "right_")
    for name in ("alt", "shift", "control", "ctrl", "meta", "super", "hyper")
}
_JUMPS = {"ctrl+]", "alt+ctrl+]"}
_KILLS = {"ctrl+w", "alt+d", "ctrl+u", "ctrl+k"}


class KillRing(deque[str]):
    """Keep the newest kill intact even when it exceeds the UTF-8 budget."""

    def __init__(self) -> None:
        super().__init__(maxlen=RING_ENTRIES)

    def push(self, text: str) -> None:
        self.append(text)
        size = sum(len(entry.encode()) for entry in self)
        while size > RING_BYTES and len(self) > 1:
            size -= len(self.popleft().encode())


class EditorArea(TextArea):
    """Preserve TextArea's deletion boundaries and undo history."""

    _jump: str | None = None
    _last_kill = False
    _yanked: tuple[str, tuple[int, int]] | None = None

    def on_mount(self) -> None:
        self._ring = KillRing()

    async def handle_edit(self, event: events.Key) -> bool:
        key = event.key
        if key.rsplit("+", 1)[-1] in _MODIFIERS:
            return True
        pending, self._jump = self._jump, None
        accumulate, self._last_kill = self._last_kill, False
        previous, self._yanked = self._yanked, None
        if key in _JUMPS:
            self._jump = key if pending is None else None
            return True
        if pending is not None and event.is_printable and event.character is not None:
            self._find_character(event.character, forward=pending == "ctrl+]")
            return True
        if not self.read_only and key in _KILLS:
            await self._kill(key, accumulate=accumulate)
            return True
        if not self.read_only and key in {"tui.editor.yank", "alt+y"}:
            if self._ring:
                self._yank(previous, rotate=key == "alt+y")
            return True
        return False

    def _find_character(self, char: str, *, forward: bool) -> None:
        text = self.text
        pos = location_to_offset(text, self.cursor_location)
        match = text.find(char, pos + 1) if forward else text.rfind(char, 0, pos)
        if match >= 0:
            self.move_cursor(offset_to_location(text, match))

    async def _kill(self, key: str, *, accumulate: bool) -> None:
        text = self.text
        if key == "ctrl+k":
            await self.action_delete_to_end_of_line_or_delete_line()
        elif key == "ctrl+u":
            self.action_delete_to_start_of_line()
        elif key == "ctrl+w":
            self.action_delete_word_left()
        else:
            self.action_delete_word_right()
        remaining = self.text
        start = location_to_offset(remaining, self.cursor_location)
        deleted = text[start : start + len(text) - len(remaining)]
        if deleted:
            if accumulate:
                last = self._ring.pop()
                deleted = deleted + last if key in {"ctrl+w", "ctrl+u"} else last + deleted
            self._ring.push(deleted)
            self._last_kill = True

    def _yank(self, previous: tuple[str, tuple[int, int]] | None, *, rotate: bool) -> None:
        start, end = self.selection
        if rotate:
            if len(self._ring) <= 1 or previous != (self.text, end) or start != end:
                return
            offset = location_to_offset(self.text, end) - len(self._ring[-1])
            start = offset_to_location(self.text, offset)
            self._ring.rotate()
        self.history.checkpoint()
        result = self.replace(self._ring[-1], start, end, maintain_selection_offset=False)
        self._yanked = self.text, result.end_location
