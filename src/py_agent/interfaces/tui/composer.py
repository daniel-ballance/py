"""Multi-line prompt composer with Readline bindings, completions, and Pi-style collapsed pastes."""

import asyncio
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

from textual import events, work
from textual.message import Message
from textual.widgets import TextArea

from py_agent.interfaces.tui.file_index import (
    complete_path_in_text,
    location_to_offset,
    offset_to_location,
)
from py_agent.interfaces.tui.slash_menu import SlashCommandMenu
from py_agent.protocol import RuntimeCatalog

PASTE_COLLAPSE_MIN_LINES = 3
PASTE_COLLAPSE_MIN_CHARS = 500
DOUBLE_TAP_WINDOW_SECONDS = 1.0
CLIPBOARD_TIMEOUT_SECONDS = 1.0
_UNDO_KEYS = frozenset(("ctrl+minus", "ctrl+underscore", "ctrl+_", "ctrl+-"))
_ClipboardCmds = tuple[tuple[str, tuple[str, ...]], ...]
_CLIPBOARD_READ: _ClipboardCmds = (
    ("wl-paste", ("--no-newline",)),
    ("xclip", ("-o", "-selection", "clipboard")),
    ("xsel", ("--clipboard", "--output")),
    ("pbpaste", ()),
)
_CLIPBOARD_WRITE: _ClipboardCmds = (
    ("wl-copy", ("--type", "text/plain")),
    ("xclip", ("-i", "-selection", "clipboard")),
    ("xsel", ("--clipboard", "--input")),
    ("pbcopy", ()),
)


@runtime_checkable
class _CtrlCHost(Protocol):
    def action_ctrl_c(self) -> None: ...


def format_paste_marker(paste_id: int, text: str) -> str | None:
    """Return a Pi-style compact paste marker for large pastes, or None for short text."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if (line_count := normalized.count("\n") + 1) > PASTE_COLLAPSE_MIN_LINES:
        return f"[paste #{paste_id} +{line_count} lines]"
    if len(normalized) > PASTE_COLLAPSE_MIN_CHARS:
        return f"[paste #{paste_id} {len(normalized)} chars]"
    return None


async def _run_clipboard(commands: _ClipboardCmds, payload: bytes | None) -> bytes | None:
    stdin = asyncio.subprocess.PIPE if payload is not None else None
    stdout = asyncio.subprocess.DEVNULL if payload is not None else asyncio.subprocess.PIPE
    for binary, args in commands:
        if (exe := shutil.which(binary)) is None:
            continue
        try:
            proc = await asyncio.create_subprocess_exec(
                exe, *args, stdin=stdin, stdout=stdout, stderr=asyncio.subprocess.DEVNULL
            )
            out, _ = await asyncio.wait_for(proc.communicate(payload), CLIPBOARD_TIMEOUT_SECONDS)
        except OSError, TimeoutError:
            continue
        if proc.returncode == 0:
            return out if out is not None else b""
    return None


async def write_system_clipboard(text: str) -> bool:
    """Write text to the local OS clipboard using wl-copy, xclip, xsel, or pbcopy."""
    return await _run_clipboard(_CLIPBOARD_WRITE, text.encode("utf-8")) is not None


class Composer(TextArea):
    """Multi-line composer with Readline shortcuts, path/slash/@ completions, and pastes."""

    class Submitted(Message):
        """Posted when the user submits a non-empty prompt."""

        def __init__(
            self, value: str, display: str | None = None, *, followup: bool = False
        ) -> None:
            super().__init__()
            self.value = value
            self.display = display if display is not None else value
            self.followup = followup

    class ExitRequested(Message):
        """Posted when Ctrl+D is pressed on an empty composer."""

    class DequeueRequested(Message):
        """Posted when Alt+Up is pressed to recall queued follow-up messages."""

    class ExternalEditorRequested(Message):
        """Posted when Ctrl+G is pressed to edit the draft in $EDITOR."""

    class CopyLastRequested(Message):
        """Posted when Ctrl+X is pressed with no active text selection."""

    class ScrollRequested(Message):
        """Posted when PageUp/PageDown/Ctrl+Home/Ctrl+End scroll the transcript."""

        def __init__(self, direction: str) -> None:
            super().__init__()
            self.direction = direction

    def __init__(
        self, *, slash_menu: SlashCommandMenu | None = None, workspace: Path | None = None
    ) -> None:
        super().__init__(
            "",
            id="composer",
            placeholder="Ask Py… (Shift+Enter newline, / commands, @ files, ! shell)",
            show_line_numbers=False,
            highlight_cursor_line=False,
        )
        self.cursor_blink = False
        self._catalog: Path | RuntimeCatalog | None = workspace
        self._slash_menu, self._workspace = slash_menu, workspace
        self._pastes: dict[str, str] = {}
        self._paste_counter = 0
        self._last_paste: tuple[str, str, float] | None = None
        self._history: list[str] = []
        self._history_index: int | None = None
        self._draft_text, self._suppress_next_filter = "", False

    def set_workspace(self, workspace: Path | None, catalog: RuntimeCatalog | None = None) -> None:
        self._workspace, self._catalog = workspace, workspace if catalog is None else catalog

    def on_text_area_changed(self, _event: TextArea.Changed) -> None:
        """Toggle bash-mode styling and keep the inline completion popup filtered."""
        self.set_class(self.text.lstrip().startswith("!"), "bash-mode")
        if self._suppress_next_filter:
            self._suppress_next_filter = False
            return
        if self._slash_menu is not None:
            self._slash_menu.update_filter(self.text, cursor_offset=self._completion_offset())

    def clear_input(self) -> bool:
        """Clear composer text, stored paste payloads, and slash menu; return True if non-empty."""
        had_text = len(self.text) > 0
        self.load_text("")
        self._pastes.clear()
        self._last_paste = None
        self.remove_class("bash-mode")
        if self._slash_menu is not None:
            self._slash_menu.close()
        return had_text

    def replace_text(self, text: str) -> None:
        """Replace the draft and park the cursor at its end, ready to keep typing."""
        self.load_text(text)
        self.move_cursor(self.document.end)

    def expand_text(self, text: str) -> str:
        """Expand all collapsed paste markers in text back to their original pasted payloads."""
        for marker, payload in self._pastes.items():
            text = text.replace(marker, payload)
        return text

    async def _on_paste(self, event: events.Paste) -> None:
        event.prevent_default()
        event.stop()
        self._handle_paste_text(event.text)

    def action_paste(self) -> None:
        """Collapse large pastes on first Ctrl+V and expand in-place on quick double-tap Ctrl+V."""
        if self.read_only or self._try_expand_recent_paste():
            return
        if len(self.app.clipboard) > 0:
            self._handle_paste_text(self.app.clipboard)
        else:
            self.call_later(self._paste_from_system_clipboard)

    async def _paste_from_system_clipboard(self) -> None:
        raw = await _run_clipboard(_CLIPBOARD_READ, None)
        if raw is not None and len(raw) > 0:
            self._handle_paste_text(raw.decode("utf-8", errors="replace"))

    def _try_expand_recent_paste(self, expected_text: str | None = None) -> bool:
        if self._last_paste is None:
            return False
        marker, full_text, ts = self._last_paste
        if (time.monotonic() - ts) > DOUBLE_TAP_WINDOW_SECONDS or marker not in self.text:
            self._last_paste = None
            return False
        if expected_text is not None and full_text != expected_text:
            return False
        idx = self.text.find(marker)
        updated = f"{self.text[:idx]}{full_text}{self.text[idx + len(marker) :]}"
        self._pastes.pop(marker, None)
        self._last_paste = None
        self.load_text(updated)
        self.move_cursor(offset_to_location(updated, idx + len(full_text)))
        self.focus()
        return True

    def _handle_paste_text(self, raw_text: str) -> None:
        if self.read_only or len(raw_text) == 0:
            return
        normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
        if self._try_expand_recent_paste(normalized):
            return
        if (marker := format_paste_marker(self._paste_counter + 1, normalized)) is not None:
            self._paste_counter += 1
            self._pastes[marker] = normalized
            self._last_paste, inserted = (marker, normalized, time.monotonic()), marker
        else:
            self._last_paste, inserted = None, normalized
        if (result := self._replace_via_keyboard(inserted, *self.selection)) is not None:
            self.move_cursor(result.end_location)
            self.focus()

    def _completion_offset(self) -> int:
        offset = location_to_offset(self.text, self.cursor_location)
        return len(self.text) if not offset and not self.text.startswith("@") else offset

    def _apply_menu_selection(self, menu: SlashCommandMenu, *, allow_submit: bool) -> None:
        old_text, offset = self.text, self._completion_offset()
        selection = menu.apply_selection(old_text, cursor_offset=offset)
        menu.close()
        if selection is None:
            return
        new_text, should_submit = selection
        if allow_submit and should_submit:
            self.clear_input()
            self._record_history(new_text)
            self.post_message(self.Submitted(new_text))
            return
        self._suppress_next_filter = True
        self.load_text(new_text)
        pos = len(new_text) if new_text.startswith("/") else offset + len(new_text) - len(old_text)
        self.move_cursor(offset_to_location(new_text, max(0, min(len(new_text), pos))))

    def _handle_slash_menu_key(self, event: events.Key) -> bool:
        menu = self._slash_menu
        if menu is None or not menu.is_open:
            return False
        if event.key in {"down", "up", "pageup", "pagedown"}:
            step = {"down": 1, "up": -1, "pagedown": 5, "pageup": -5}[event.key]
            menu.move_selection(step)
        elif event.key == "escape":
            menu.close()
        elif event.key in {"enter", "tab"}:
            if not menu.update_filter(self.text, cursor_offset=self._completion_offset()):
                return False
            submit = event.key == "enter"
            spec = menu.selected_spec
            if submit and spec is not None and self.text.strip() == spec.command:
                return False
            self._apply_menu_selection(menu, allow_submit=submit)
        else:
            return False
        return True

    @work(exclusive=True, group="completion")
    async def _complete_workspace_path(self) -> None:
        text, cursor = self.text, self.cursor_location
        root = self._workspace if text.lstrip().startswith("!") else self._catalog
        done = await complete_path_in_text(root, text, location_to_offset(text, cursor))
        if done is not None and (text, cursor) == (self.text, self.cursor_location):
            self.load_text(done[0])
            self.move_cursor(offset_to_location(done[0], done[1]))

    def _record_history(self, entry: str) -> None:
        if len(entry) > 0 and (len(self._history) == 0 or self._history[-1] != entry):
            self._history.append(entry)
        self._history_index, self._draft_text = None, ""

    def _navigate_history(self, direction: int) -> bool:
        if direction < 0:
            if self.cursor_location[0] != 0 or len(self._history) == 0:
                return False
            if self._history_index is None:
                self._draft_text, self._history_index = self.text, len(self._history) - 1
            elif self._history_index > 0:
                self._history_index -= 1
            text = self._history[self._history_index]
            cursor = (0, len(text.split("\n", maxsplit=1)[0]))
        else:
            at_end = self.cursor_location[0] == self.document.line_count - 1
            if self._history_index is None or not at_end:
                return False
            if self._history_index < len(self._history) - 1:
                self._history_index += 1
                text = self._history[self._history_index]
            else:
                self._history_index, text = None, self._draft_text
            cursor = offset_to_location(text, len(text))
        self.load_text(text)
        self.move_cursor(cursor)
        return True

    def _submit(self, *, followup: bool) -> None:
        raw = self.text.strip()
        expanded = self.expand_text(raw)
        self.clear_input()
        if len(expanded) > 0:
            self._record_history(expanded)
            self.post_message(self.Submitted(expanded, display=raw, followup=followup))

    def _handle_ctrl_c(self) -> None:
        if len(self.selected_text) > 0:
            self.action_copy()
        elif isinstance(self.app, _CtrlCHost):
            self.app.action_ctrl_c()

    def _dispatch_editor_key(self, key: str) -> bool:
        if key in _UNDO_KEYS:
            self.action_undo()
            return True
        norm = {"alt+left": "alt+b", "alt+right": "alt+f", "ctrl+j": "shift+enter"}.get(key, key)
        post, has_sel = self.post_message, len(self.selected_text) > 0
        actions: dict[str, Callable[[], object]] = {
            "pageup": lambda: post(self.ScrollRequested("page_up")),
            "pagedown": lambda: post(self.ScrollRequested("page_down")),
            "ctrl+home": lambda: post(self.ScrollRequested("scroll_home")),
            "ctrl+end": lambda: post(self.ScrollRequested("scroll_end")),
            "ctrl+b": self.action_cursor_left,
            "ctrl+f": self.action_cursor_right,
            "alt+b": self.action_cursor_word_left,
            "alt+f": self.action_cursor_word_right,
            "alt+d": self.action_delete_word_right,
            "ctrl+c": self._handle_ctrl_c,
            "ctrl+d": self.action_delete_right if self.text else lambda: post(self.ExitRequested()),
            "ctrl+x": self.action_cut if has_sel else lambda: post(self.CopyLastRequested()),
            "alt+up": lambda: post(self.DequeueRequested()),
            "ctrl+g": lambda: post(self.ExternalEditorRequested()),
            "alt+enter": lambda: self._submit(followup=True),
            "enter": lambda: self._submit(followup=False),
            "shift+enter": lambda: self.insert("\n"),
            "tab": self._complete_workspace_path,
        }
        if (handler := actions.get(norm)) is None:
            return False
        handler()
        return True

    async def _on_key(self, event: events.Key) -> None:
        key = event.key
        if (
            self._handle_slash_menu_key(event)
            or (key in {"up", "down"} and self._navigate_history(-1 if key == "up" else 1))
            or self._dispatch_editor_key(key)
        ):
            event.prevent_default()
            event.stop()
            return
        await super()._on_key(event)
