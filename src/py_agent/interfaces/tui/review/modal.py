"""Interactive Textual ModalScreen for reviewing a unified diff and composing notes."""

from collections.abc import Awaitable, Callable
from typing import ClassVar, Literal

from textual import events, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from py_agent.interfaces.tui.keys.hotkeys import picker_hint
from py_agent.interfaces.tui.review.format import (
    MAX_COMMENT_CHARS,
    format_review_block,
    sanitize_visible,
)
from py_agent.interfaces.tui.review.notes import Anchor, ReviewNotes
from py_agent.interfaces.tui.review.patch import Patch
from py_agent.interfaces.tui.review.rows import (
    RowEntry,
    build_note_rows,
    build_patch_rows,
    format_refresh_summary,
)


class DiffReview(ModalScreen[str | None]):
    """Review a unified diff snapshot and return formatted review notes to the composer."""

    DEFAULT_CSS = """
    DiffReview {
        align: center middle;
    }
    #review-dialog {
        width: 96%;
        max-width: 120;
        height: 92%;
        max-height: 95%;
        background: $surface;
        border: round $accent;
        padding: 0 1;
    }
    #review-title {
        height: 1;
        text-style: bold;
    }
    #review-list {
        height: 1fr;
        min-height: 4;
        margin: 0;
    }
    #review-preview {
        height: auto;
        max-height: 2;
        color: $text-muted;
    }
    #review-input {
        height: 1;
        border: none;
        padding: 0 1;
        background: $boost;
    }
    #review-status {
        height: 1;
        color: $warning;
    }
    #review-hint {
        height: 1;
        color: $text-muted;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel_or_insert", "Done"),
        Binding("tab", "toggle_view", "View"),
    ]

    def __init__(
        self,
        patch: Patch,
        *,
        refresh_patch: Callable[[], Awaitable[Patch]] | None = None,
        can_append: Callable[[], str | None] | None = None,
    ) -> None:
        super().__init__()
        self._patch = patch
        self._refresh_patch = refresh_patch
        self._can_append = can_append
        self._notes = ReviewNotes()
        self._view: Literal["patch", "notes"] = "patch"
        self._entries: list[RowEntry] = []
        self._editing_anchor: Anchor | None = None
        self._discard_confirm = False
        self._refresh_gen = 0

    @property
    def editing(self) -> bool:
        """Return whether the inline review note input is currently active."""
        return self._editing_anchor is not None

    def compose(self) -> ComposeResult:
        with Vertical(id="review-dialog"):
            yield Static("", id="review-title", markup=False)
            yield OptionList(id="review-list")
            yield Static("", id="review-preview", markup=False)
            editor = Input(
                id="review-input",
                max_length=MAX_COMMENT_CHARS,
                placeholder=picker_hint("Write review note · Enter save · Esc cancel"),
            )
            editor.display = False
            yield editor
            yield Static("", id="review-status", markup=False)
            yield Static("", id="review-hint", markup=False)

    def on_mount(self) -> None:
        self._rebuild_rows(highlight=0)
        self.query_one("#review-list", OptionList).focus()

    def on_screen_resume(self) -> None:
        target = "#review-input" if self.editing else "#review-list"
        self.query_one(target).focus()

    def _set_status(self, text: str) -> None:
        self.query_one("#review-status", Static).update(text)

    def _update_chrome(self) -> None:
        scope = "Staged" if self._patch.staged else "Unstaged"
        view_name = "Patch" if self._view == "patch" else "Saved Notes"
        trunc = " · truncated" if self._patch.truncated else ""
        title = f"Diff Review ({scope}) · {view_name} · {len(self._notes)} notes{trunc}"
        self.query_one("#review-title", Static).update(title)
        if self.editing:
            hint = picker_hint("Editing note · Enter save · Esc cancel")
        elif self._discard_confirm:
            hint = picker_hint("Confirm discard · Enter discard all · Esc keep")
        else:
            hint = picker_hint(
                "Enter note · x del · f/b file · n/p hunk · Tab view"
                " · r refresh · d discard · Esc done"
            )
        self.query_one("#review-hint", Static).update(hint)

    def _update_preview(self, index: int) -> None:
        preview = self.query_one("#review-preview", Static)
        entry = self._entries[index]
        if entry.anchor is not None and (saved := self._notes.get(entry.anchor)) is not None:
            preview.update(f"Note ({saved.status}): {sanitize_visible(saved.text)}")
        else:
            preview.update(entry.preview)

    def _rebuild_rows(self, *, highlight: int | None = None) -> None:
        opt_list = self.query_one("#review-list", OptionList)
        prev = opt_list.highlighted if highlight is None else highlight
        self._entries = (
            build_patch_rows(self._patch, self._notes)
            if self._view == "patch"
            else build_note_rows(self._notes)
        )
        opt_list.clear_options()
        opt_list.add_options([Option(entry.label) for entry in self._entries])
        clamped = max(0, min(prev or 0, len(self._entries) - 1))
        opt_list.highlighted = clamped
        self._update_chrome()
        self._update_preview(clamped)

    def _current_entry(self) -> RowEntry:
        idx = self.query_one("#review-list", OptionList).highlighted or 0
        return self._entries[max(0, min(idx, len(self._entries) - 1))]

    def _open_editor(self, entry: RowEntry) -> None:
        if not entry.annotatable or entry.anchor is None:
            self._set_status(entry.message or "This row cannot be annotated.")
            return
        self._editing_anchor = entry.anchor
        editor = self.query_one("#review-input", Input)
        existing = self._notes.get(entry.anchor)
        editor.value = existing.text if existing is not None else ""
        editor.cursor_position = len(editor.value)
        editor.display = True
        self._set_status("")
        self._update_chrome()
        editor.focus()

    def _close_editor(self, status: str) -> None:
        self._editing_anchor = None
        editor = self.query_one("#review-input", Input)
        editor.display = False
        self._set_status(status)
        self._update_chrome()
        self.query_one("#review-list", OptionList).focus()

    def _jump(self, kind: Literal["file", "hunk"], *, forward: bool) -> None:
        if self._view != "patch":
            return
        opt_list = self.query_one("#review-list", OptionList)
        current = opt_list.highlighted or 0
        step = range(current + 1, len(self._entries)) if forward else range(current - 1, -1, -1)
        target = next((idx for idx in step if self._entries[idx].kind == kind), None)
        if target is not None:
            opt_list.highlighted = target
            opt_list.scroll_to_highlight()

    def _delete_highlighted(self) -> None:
        entry = self._current_entry()
        if entry.anchor is not None and self._notes.remove(entry.anchor):
            self._rebuild_rows()
            self._set_status("Removed review note.")
        else:
            self._set_status("No review note on this target.")

    @work(exclusive=True, group="diff-refresh")
    async def _run_refresh(self, generation: int, fetcher: Callable[[], Awaitable[Patch]]) -> None:
        try:
            fresh = await fetcher()
        except (OSError, RuntimeError, ValueError, LookupError) as exc:
            if generation == self._refresh_gen and self.is_mounted:
                self._set_status(f"Refresh failed: {exc}")
            return
        if generation != self._refresh_gen or not self.is_mounted:
            return
        self._patch = fresh
        counts = self._notes.reconcile(fresh)
        self._rebuild_rows()
        self._set_status(format_refresh_summary(counts))

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        self._update_preview(event.option_index)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if not self.editing and not self._discard_confirm:
            self._open_editor(self._entries[event.option_index])

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text:
            self._set_status("Enter a note to save, or press Esc to cancel.")
            return
        if (anchor := self._editing_anchor) is not None:
            try:
                self._notes.upsert(anchor, text)
            except ValueError as exc:
                self._close_editor(str(exc))
                return
            self._close_editor("Saved review note.")
            self._rebuild_rows()

    def action_toggle_view(self) -> None:
        if self.editing or self._discard_confirm:
            return
        self._view = "notes" if self._view == "patch" else "patch"
        self._rebuild_rows(highlight=0)
        self._set_status("")

    def action_cancel_or_insert(self) -> None:
        if self.editing:
            self._close_editor("Edit cancelled.")
            return
        if self._discard_confirm:
            self._discard_confirm = False
            self._update_chrome()
            self._set_status("Discard cancelled.")
            return
        if not self._notes:
            self.dismiss(None)
            return
        if self._can_append is not None and (reason := self._can_append()) is not None:
            self._set_status(reason)
            return
        self.dismiss(format_review_block(self._notes.ordered()))

    def on_key(self, event: events.Key) -> None:
        if self.editing:
            return
        if self._discard_confirm:
            event.prevent_default()
            event.stop()
            if event.key == "enter":
                self.dismiss(None)
            elif event.key == "escape":
                self.action_cancel_or_insert()
            return
        handlers: dict[str, Callable[[], None]] = {
            "f": lambda: self._jump("file", forward=True),
            "b": lambda: self._jump("file", forward=False),
            "n": lambda: self._jump("hunk", forward=True),
            "p": lambda: self._jump("hunk", forward=False),
            "x": self._delete_highlighted,
            "r": self._request_refresh,
            "d": self._request_discard,
        }
        if (handler := handlers.get(event.key)) is not None:
            event.prevent_default()
            event.stop()
            handler()

    def _request_refresh(self) -> None:
        if self._refresh_patch is None:
            self._set_status("Refresh is unavailable for this diff.")
            return
        self._refresh_gen += 1
        self._set_status("Refreshing diff...")
        self._run_refresh(self._refresh_gen, self._refresh_patch)

    def _request_discard(self) -> None:
        if not self._notes:
            self.dismiss(None)
            return
        self._discard_confirm = True
        self._update_chrome()
        self._set_status(picker_hint("Discard all notes? Press Enter to discard or Esc to keep."))
