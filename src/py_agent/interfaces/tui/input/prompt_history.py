"""Prompt history storage and boundary-aware navigation for the TUI composer."""

from py_agent.interfaces.tui.input.file_index import offset_to_location


class PromptHistory:
    """Remember submitted prompts and preserve the active draft while browsing."""

    def __init__(self) -> None:
        self._entries: list[str] = []
        self._index: int | None = None
        self._draft = ""

    def record(self, entry: str) -> None:
        """Record a non-empty submitted prompt and reset browsing state."""
        if len(entry) > 0 and (len(self._entries) == 0 or self._entries[-1] != entry):
            self._entries.append(entry)
        self._index, self._draft = None, ""

    def reset_browse(self) -> None:
        """Exit history browsing without discarding stored prompt history."""
        self._index, self._draft = None, ""

    def browse(
        self,
        direction: int,
        current_text: str,
        cursor_row: int,
        line_count: int,
        *,
        at_boundary: bool = False,
    ) -> tuple[str, tuple[int, int]] | None:
        """Step backward or forward through history, returning (text, cursor) or None."""
        if direction < 0:
            if (at_boundary and cursor_row != 0) or not self._entries:
                return None
            if self._index is None:
                self._draft, self._index = current_text, len(self._entries) - 1
            elif self._index > 0:
                self._index -= 1
            text = self._entries[self._index]
            return text, (0, len(text.split("\n", maxsplit=1)[0]))
        at_end = cursor_row == line_count - 1
        if self._index is None or (at_boundary and not at_end):
            return None
        if self._index < len(self._entries) - 1:
            self._index += 1
            text = self._entries[self._index]
        else:
            self._index, text = None, self._draft
        return text, offset_to_location(text, len(text))


def format_review_addition(existing: str, block: str) -> str:
    """Return block with blank-line separation when appending after an existing draft."""
    if not existing or existing.endswith("\n\n"):
        return block
    return f"\n{block}" if existing.endswith("\n") else f"\n\n{block}"
