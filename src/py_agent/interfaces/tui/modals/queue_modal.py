"""Interactive modal for inspecting, editing in place, and removing queued follow-ups."""

from collections.abc import Callable
from typing import ClassVar

from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static, TextArea
from textual.widgets.option_list import Option

from py_agent.config.keybindings import NEWLINE
from py_agent.interfaces.tui.input.clipboard import selected_images
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.input.file_index import prompt_images
from py_agent.interfaces.tui.input.pending import PendingPrompt
from py_agent.interfaces.tui.keys.hotkeys import picker_hint, shortcut
from py_agent.interfaces.tui.session.selection import TuiSessionState


def _preview(item: PendingPrompt) -> str:
    raw = item.display if len(item.display.strip()) > 0 else str(item.prompt)
    return " ".join(raw.split())


def _browse_hint() -> str:
    return picker_hint("Enter edit · Del/d remove · Esc close")


def _edit_hint() -> str:
    confirm = shortcut("tui.select.confirm")
    newline = shortcut(NEWLINE)
    cancel = shortcut("tui.select.cancel")
    return (
        f"{confirm} save · {newline} newline · {cancel} cancel · leading / or ! stays literal text"
    )


def _stale_warning(record: PendingPrompt) -> str:
    lead = (
        "Original follow-up was already sent."
        if record.claimed
        else "Original follow-up is no longer queued."
    )
    tail = picker_hint("Enter keeps your revision in the editor · Esc discards.")
    return f"{lead} {tail}"


def _stale_saved_notice(record: PendingPrompt) -> str:
    if record.claimed:
        return (
            "Original follow-up was already sent; kept your revision in the composer"
            " instead of sending a duplicate."
        )
    return "Original follow-up is no longer queued; kept your revision in the composer."


def _stale_unchanged_status(record: PendingPrompt) -> str:
    if record.claimed:
        return "Original follow-up was already sent; no changes were saved."
    return "Original follow-up is no longer queued; no changes were saved."


class QueueModal(ModalScreen[None]):
    """Modal browser and inline editor for queued follow-up prompts."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss_modal", "Close", priority=True),
        Binding("enter", "confirm", "Edit or Save", show=False, priority=True),
        Binding("shift+enter", "insert_newline", "Newline", show=False, priority=True),
        Binding("ctrl+j", "insert_newline", "Newline", show=False, priority=True),
        Binding("delete", "remove_selected", "Remove", show=False),
        Binding("d", "remove_selected", "Remove", show=False),
    ]

    def __init__(
        self,
        state: TuiSessionState,
        *,
        refresh_status: Callable[[], None],
        append_notice: Callable[[str], None],
    ) -> None:
        super().__init__()
        self._state = state
        self._refresh_status = refresh_status
        self._append_notice = append_notice
        self._editing_record: PendingPrompt | None = None
        self._original_display = ""
        self._last_snapshot: tuple[tuple[str, str, str], ...] | None = None

    @property
    def editing(self) -> bool:
        """Return True while editing a queued follow-up record inline."""
        return self._editing_record is not None

    def compose(self) -> ComposeResult:
        """Render the centered queued follow-up modal."""
        with Vertical(id="queue-dialog"):
            yield Static(self._title_text(), id="queue-title", classes="modal-title", markup=False)
            yield OptionList(id="queue-list")
            editor = TextArea(id="queue-editor")
            editor.display = False
            yield editor
            yield Static("", id="queue-status", classes="modal-status", markup=False)
            yield Static(_browse_hint(), id="queue-hint", classes="modal-hint", markup=False)

    def on_mount(self) -> None:
        """Populate live queue rows and focus the follow-up list."""
        self._render_rows(select_first=True)
        self.query_one("#queue-list", OptionList).focus()

    def on_screen_resume(self) -> None:
        """Reconcile live queue rows when returning from an overlaid modal."""
        self.sync_queue()

    def sync_queue(self) -> None:
        """Reconcile the modal with live queue mutations without losing an active edit."""
        if self._editing_record is not None:
            if self._state.find_followup(self._editing_record.id) is None:
                self._set_status(_stale_warning(self._editing_record))
            return
        if self._snapshot() == self._last_snapshot:
            return
        self._render_rows(highlight_id=self._highlighted_id())

    def action_confirm(self) -> None:
        """Enter edit mode from browse mode, or save the active inline revision."""
        if self._editing_record is not None:
            self._save_edit(self._editing_record)
        else:
            self._start_edit()

    def action_remove_selected(self) -> None:
        """Remove the highlighted follow-up synchronously while browsing."""
        if self._editing_record is not None:
            return
        item_id = self._highlighted_id()
        if item_id is None:
            return
        next_id = self._adjacent_followup_id(item_id)
        removed = self._state.remove_followup(item_id)
        if removed is None:
            self._handle_stale_selection()
            return
        self._render_rows(highlight_id=next_id)
        self._refresh_status()
        self._set_status("Removed queued follow-up.")

    def action_insert_newline(self) -> None:
        """Insert a literal newline inside the inline follow-up editor."""
        if self._editing_record is None:
            return
        self.query_one("#queue-editor", TextArea).insert("\n")

    def action_dismiss_modal(self) -> None:
        """Cancel inline editing if active, otherwise close the modal."""
        if self._editing_record is not None:
            prev_id = self._editing_record.id
            self._set_status("")
            self._exit_edit_mode(highlight_id=prev_id)
            return
        self.dismiss(None)

    @on(OptionList.OptionSelected)
    def _on_option_selected(self, _event: OptionList.OptionSelected) -> None:
        if self._editing_record is None:
            self._start_edit()

    def _title_text(self) -> str:
        if self._editing_record is not None:
            return "Edit Queued Follow-up"
        count = len(self._state.editable_followups())
        return f"Queued Follow-ups ({count})"

    def _set_status(self, text: str) -> None:
        self.query_one("#queue-status", Static).update(text)

    def _highlighted_id(self) -> str | None:
        opt_list = self.query_one("#queue-list", OptionList)
        idx = opt_list.highlighted
        if idx is None or not (0 <= idx < opt_list.option_count):
            return None
        option = opt_list.get_option_at_index(idx)
        return None if option.disabled else option.id

    def _adjacent_followup_id(self, item_id: str) -> str | None:
        followups = self._state.editable_followups()
        for idx, item in enumerate(followups):
            if item.id == item_id:
                if idx + 1 < len(followups):
                    return followups[idx + 1].id
                return followups[idx - 1].id if idx > 0 else None
        return None

    def _snapshot(self) -> tuple[tuple[str, str, str], ...]:
        return (
            *(("steer", item.id, _preview(item)) for item in self._state.steering.values()),
            *(("late", item.id, _preview(item)) for item in self._state.late_steers()),
            *(("followup", item.id, _preview(item)) for item in self._state.editable_followups()),
        )

    def _render_rows(self, *, highlight_id: str | None = None, select_first: bool = False) -> None:
        opt_list = self.query_one("#queue-list", OptionList)
        opt_list.clear_options()
        self._last_snapshot = self._snapshot()
        for item in self._state.steering.values():
            opt_list.add_option(
                Option(Content(f"Steering · {_preview(item)} (read-only)"), disabled=True)
            )
        for item in self._state.late_steers():
            opt_list.add_option(
                Option(Content(f"Late steer · {_preview(item)} (read-only)"), disabled=True)
            )
        first_enabled, chosen = self._append_followup_rows(opt_list, highlight_id)
        if opt_list.option_count == 0:
            opt_list.add_option(Option(Content("No queued follow-ups."), disabled=True))
        self._apply_highlight(
            opt_list,
            highlight_id=highlight_id,
            chosen=chosen,
            first_enabled=first_enabled,
            select_first=select_first,
        )
        self.query_one("#queue-title", Static).update(self._title_text())

    def _append_followup_rows(
        self, opt_list: OptionList, highlight_id: str | None
    ) -> tuple[int | None, int | None]:
        first_enabled: int | None = None
        chosen: int | None = None
        for idx, item in enumerate(self._state.editable_followups(), start=1):
            row_index = opt_list.option_count
            opt_list.add_option(Option(Content(f"{idx}. {_preview(item)}"), id=item.id))
            if first_enabled is None:
                first_enabled = row_index
            if highlight_id is not None and item.id == highlight_id:
                chosen = row_index
        return first_enabled, chosen

    def _apply_highlight(
        self,
        opt_list: OptionList,
        *,
        highlight_id: str | None,
        chosen: int | None,
        first_enabled: int | None,
        select_first: bool,
    ) -> None:
        if chosen is not None:
            opt_list.highlighted = chosen
        elif highlight_id is not None:
            opt_list.highlighted = None
            self._set_status("That follow-up is no longer queued.")
        else:
            opt_list.highlighted = first_enabled if select_first else None

    def _handle_stale_selection(self) -> None:
        self.query_one("#queue-list", OptionList).highlighted = None
        self._render_rows(highlight_id=None, select_first=False)
        self._set_status("That follow-up is no longer queued.")

    def _start_edit(self) -> None:
        item_id = self._highlighted_id()
        if item_id is None:
            return
        record = self._state.find_followup(item_id)
        if record is None:
            self._handle_stale_selection()
            return
        if not record.is_editable:
            self._set_status("Generated prompts cannot be edited in place; press Del to remove.")
            return
        self._editing_record = record
        self._original_display = record.display
        self.query_one("#queue-list", OptionList).display = False
        editor = self.query_one("#queue-editor", TextArea)
        editor.display = True
        editor.load_text(record.display)
        editor.move_cursor(editor.document.end)
        editor.focus()
        self.query_one("#queue-title", Static).update(self._title_text())
        self.query_one("#queue-hint", Static).update(_edit_hint())
        self._set_status("")

    def _exit_edit_mode(self, *, highlight_id: str | None = None) -> None:
        self._editing_record = None
        self._original_display = ""
        editor = self.query_one("#queue-editor", TextArea)
        editor.display = False
        opt_list = self.query_one("#queue-list", OptionList)
        opt_list.display = True
        self._render_rows(highlight_id=highlight_id)
        self.query_one("#queue-hint", Static).update(_browse_hint())
        opt_list.focus()

    def _save_edit(self, record: PendingPrompt) -> None:
        cleaned = self.query_one("#queue-editor", TextArea).text.strip()
        if len(cleaned) == 0:
            self._set_status("Follow-up cannot be empty. " + picker_hint("Press Esc to cancel."))
            return
        live = self._state.find_followup(record.id)
        if live is record and record.revise(cleaned):
            self._exit_edit_mode(highlight_id=record.id)
            self._refresh_status()
            self._set_status("Updated queued follow-up.")
            return
        self._finish_stale_save(record, cleaned)

    def _finish_stale_save(self, record: PendingPrompt, cleaned: str) -> None:
        if cleaned == self._original_display.strip():
            self._exit_edit_mode()
            self._refresh_status()
            self._set_status(_stale_unchanged_status(record))
            return
        composer = self._stash_in_composer(cleaned)
        composer.images.extend(selected_images(cleaned, prompt_images(record.prompt)))
        self._append_notice(_stale_saved_notice(record))
        self._editing_record = None
        self._original_display = ""
        self.dismiss(None)
        self._refresh_status()
        composer.focus()

    def _stash_in_composer(self, text: str) -> Composer:
        composer = self.app.query_one("#composer", Composer)
        sep = "\n\n" if composer.text else ""
        composer.insert(sep + text, location=composer.document.end)
        composer.move_cursor(composer.document.end)
        return composer


def open_or_sync_queue(app: App[str | None], modal: QueueModal) -> None:
    """Sync an active QueueModal in place or push the new modal onto the app stack."""
    if isinstance(app.screen, QueueModal):
        app.screen.sync_queue()
        return
    app.push_screen(modal)
