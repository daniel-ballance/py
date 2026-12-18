"""Multi-line prompt composer with Pi-style collapsed pastes and double-tap Ctrl+V expansion."""

import asyncio
import shutil
import time
from dataclasses import dataclass

from textual import events
from textual.message import Message
from textual.widgets import TextArea

from py_agent.interfaces.tui.slash_menu import SlashCommandMenu, SlashCommandSpec

PASTE_COLLAPSE_MIN_LINES = 3
PASTE_COLLAPSE_MIN_CHARS = 500
DOUBLE_TAP_WINDOW_SECONDS = 1.0
CLIPBOARD_TIMEOUT_SECONDS = 1.0

_CLIPBOARD_READ_COMMANDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("wl-paste", ("--no-newline",)),
    ("xclip", ("-o", "-selection", "clipboard")),
    ("xsel", ("--clipboard", "--output")),
    ("pbpaste", ()),
)
_CLIPBOARD_WRITE_COMMANDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("wl-copy", ()),
    ("xclip", ("-i", "-selection", "clipboard")),
    ("xsel", ("--clipboard", "--input")),
    ("pbcopy", ()),
)


@dataclass(slots=True, frozen=True)
class _RecentPaste:
    marker: str
    text: str
    timestamp: float


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def format_paste_marker(paste_id: int, text: str) -> str | None:
    """Return a Pi-style compact paste marker for large pastes, or None for short text."""
    normalized = _normalize_newlines(text)
    lines = normalized.split("\n")
    if len(lines) > PASTE_COLLAPSE_MIN_LINES:
        return f"[paste #{paste_id} +{len(lines)} lines]"
    if len(normalized) > PASTE_COLLAPSE_MIN_CHARS:
        return f"[paste #{paste_id} {len(normalized)} chars]"
    return None


async def _read_system_clipboard() -> str:
    for binary, args in _CLIPBOARD_READ_COMMANDS:
        exe = shutil.which(binary)
        if exe is None:
            continue
        try:
            proc = await asyncio.create_subprocess_exec(
                exe,
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await asyncio.wait_for(
                proc.communicate(),
                timeout=CLIPBOARD_TIMEOUT_SECONDS,
            )
        except OSError, TimeoutError:
            continue
        if proc.returncode == 0:
            return stdout.decode("utf-8", errors="replace")
    return ""


async def write_system_clipboard(text: str) -> bool:
    """Write text to the local OS clipboard using wl-copy, xclip, xsel, or pbcopy."""
    payload = text.encode("utf-8")
    for binary, args in _CLIPBOARD_WRITE_COMMANDS:
        exe = shutil.which(binary)
        if exe is None:
            continue
        try:
            proc = await asyncio.create_subprocess_exec(
                exe,
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(
                proc.communicate(payload),
                timeout=CLIPBOARD_TIMEOUT_SECONDS,
            )
        except OSError, TimeoutError:
            continue
        if proc.returncode == 0:
            return True
    return False


def _offset_to_location(text: str, offset: int) -> tuple[int, int]:
    prefix = text[:offset]
    lines = prefix.split("\n")
    return len(lines) - 1, len(lines[-1])


class Composer(TextArea):
    """Multi-line composer with Enter submit, Shift+Enter newline, and collapsible pastes."""

    class Submitted(Message):
        """Posted when the user submits a non-empty prompt."""

        def __init__(self, value: str, *, display: str | None = None) -> None:
            super().__init__()
            self.value = value
            self.display = display if display is not None else value

    def __init__(self, *, slash_menu: SlashCommandMenu | None = None) -> None:
        super().__init__(
            "",
            id="composer",
            placeholder="Ask Py… (Shift+Enter newline, Ctrl+Vx2 expand paste, /help)",
            show_line_numbers=False,
            highlight_cursor_line=False,
        )
        self._slash_menu = slash_menu
        self._pastes: dict[str, str] = {}
        self._paste_counter = 0
        self._last_paste: _RecentPaste | None = None
        self._history: list[str] = []
        self._history_index: int | None = None
        self._draft_text = ""

    def on_text_area_changed(self, _event: TextArea.Changed) -> None:
        """Keep the inline slash-command popup filtered as the user types."""
        if self._slash_menu is not None:
            self._slash_menu.update_filter(self.text)

    def clear_input(self) -> bool:
        """Clear composer text, stored paste payloads, and slash menu; return True if non-empty."""
        had_text = len(self.text) > 0
        self.load_text("")
        self._pastes.clear()
        self._last_paste = None
        if self._slash_menu is not None:
            self._slash_menu.close()
        return had_text

    def expand_text(self, text: str) -> str:
        """Expand all collapsed paste markers in text back to their original pasted payloads."""
        expanded = text
        for marker, payload in self._pastes.items():
            expanded = expanded.replace(marker, payload)
        return expanded

    async def _on_paste(self, event: events.Paste) -> None:
        event.prevent_default()
        event.stop()
        self._handle_paste_text(event.text)

    def action_paste(self) -> None:
        """Collapse large pastes on first Ctrl+V and expand in-place on quick double-tap Ctrl+V."""
        if self.read_only:
            return
        if self._try_expand_recent_paste():
            return
        clipboard = self.app.clipboard
        if len(clipboard) > 0:
            self._handle_paste_text(clipboard)
            return
        self.call_later(self._paste_from_system_clipboard)

    async def _paste_from_system_clipboard(self) -> None:
        text = await _read_system_clipboard()
        if len(text) > 0:
            self._handle_paste_text(text)

    def _handle_paste_text(self, raw_text: str) -> None:
        if self.read_only or len(raw_text) == 0:
            return
        normalized = _normalize_newlines(raw_text)
        now = time.monotonic()
        if (
            self._last_paste is not None
            and (now - self._last_paste.timestamp) <= DOUBLE_TAP_WINDOW_SECONDS
            and self._last_paste.text == normalized
            and self._last_paste.marker in self.text
        ):
            self._expand_marker(self._last_paste.marker, normalized)
            return

        marker = format_paste_marker(self._paste_counter + 1, normalized)
        if marker is None:
            self._last_paste = None
            self._insert_at_selection(normalized)
            return

        self._paste_counter += 1
        self._pastes[marker] = normalized
        self._last_paste = _RecentPaste(marker=marker, text=normalized, timestamp=now)
        self._insert_at_selection(marker)

    def _insert_at_selection(self, text: str) -> None:
        result = self._replace_via_keyboard(text, *self.selection)
        if result is not None:
            self.move_cursor(result.end_location)
            self.focus()

    def _try_expand_recent_paste(self) -> bool:
        recent = self._last_paste
        if recent is None:
            return False
        if (time.monotonic() - recent.timestamp) > DOUBLE_TAP_WINDOW_SECONDS:
            self._last_paste = None
            return False
        if recent.marker not in self.text:
            self._last_paste = None
            return False
        self._expand_marker(recent.marker, recent.text)
        return True

    def _expand_marker(self, marker: str, full_text: str) -> None:
        current = self.text
        idx = current.find(marker)
        if idx < 0:
            self._last_paste = None
            return
        updated = f"{current[:idx]}{full_text}{current[idx + len(marker) :]}"
        self._pastes.pop(marker, None)
        self._last_paste = None
        self.load_text(updated)
        self.move_cursor(_offset_to_location(updated, idx + len(full_text)))
        self.focus()

    def _apply_slash_completion(self, spec: SlashCommandSpec, *, submit_if_ready: bool) -> None:
        if self._slash_menu is not None:
            self._slash_menu.close()
        if submit_if_ready and not spec.takes_arg:
            self.load_text("")
            self._pastes.clear()
            self._last_paste = None
            self.post_message(self.Submitted(spec.command))
            return
        filled = f"{spec.command} " if spec.takes_arg else spec.command
        self.load_text(filled)
        self.move_cursor((0, len(filled)))

    def _handle_slash_menu_key(self, event: events.Key) -> bool:
        menu = self._slash_menu
        if menu is None or not menu.is_open:
            return False
        handled = True
        match event.key:
            case "down":
                menu.move_selection(1)
            case "up":
                menu.move_selection(-1)
            case "escape":
                menu.close()
            case "tab" if menu.selected_spec is not None:
                self._apply_slash_completion(menu.selected_spec, submit_if_ready=False)
            case "enter" if (
                menu.selected_spec is not None and self.text.strip() != menu.selected_spec.command
            ):
                self._apply_slash_completion(menu.selected_spec, submit_if_ready=True)
            case _:
                handled = False
        return handled

    def _record_history(self, entry: str) -> None:
        if len(entry) > 0 and (len(self._history) == 0 or self._history[-1] != entry):
            self._history.append(entry)
        self._history_index = None
        self._draft_text = ""

    def _navigate_history(self, direction: int) -> bool:
        if direction < 0:
            if self.cursor_location[0] != 0 or len(self._history) == 0:
                return False
            if self._history_index is None:
                self._draft_text = self.text
                self._history_index = len(self._history) - 1
            elif self._history_index > 0:
                self._history_index -= 1
            entry = self._history[self._history_index]
            self.load_text(entry)
            self.move_cursor((0, len(entry.split("\n", maxsplit=1)[0])))
            return True

        if self._history_index is None or self.cursor_location[0] != self.document.line_count - 1:
            return False
        if self._history_index < len(self._history) - 1:
            self._history_index += 1
            text = self._history[self._history_index]
        else:
            self._history_index = None
            text = self._draft_text
        self.load_text(text)
        self.move_cursor(_offset_to_location(text, len(text)))
        return True

    async def _on_key(self, event: events.Key) -> None:
        if self._handle_slash_menu_key(event):
            event.prevent_default()
            event.stop()
            return
        if event.key == "up" and self._navigate_history(-1):
            event.prevent_default()
            event.stop()
            return
        if event.key == "down" and self._navigate_history(1):
            event.prevent_default()
            event.stop()
            return
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            if self._slash_menu is not None:
                self._slash_menu.close()
            raw = self.text.strip()
            expanded = self.expand_text(raw)
            self.load_text("")
            self._pastes.clear()
            self._last_paste = None
            if len(expanded) > 0:
                self._record_history(raw)
                self.post_message(self.Submitted(expanded, display=raw))
            return
        if event.key in {"shift+enter", "ctrl+j"}:
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return
        await super()._on_key(event)
