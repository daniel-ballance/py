"""Shared searchable modal scaffold for model, scoped-model, and thinking pickers."""

from collections.abc import Sequence
from typing import ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from py_agent.interfaces.tui.keys.hotkeys import picker_hint


class PickerBase[T](ModalScreen[T | None]):
    """Reusable keyboard-navigable picker modal with optional live search input."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss_modal", "Close", priority=True),
        Binding("up", "navigate('up')", "Up", show=False, priority=True),
        Binding("down", "navigate('down')", "Down", show=False, priority=True),
        Binding("pageup", "navigate('page_up')", "PgUp", show=False, priority=True),
        Binding("pagedown", "navigate('page_down')", "PgDn", show=False, priority=True),
    ]
    _prefix: ClassVar[str]
    _empty = "No matches · keep typing or Esc"
    _hint: str
    _placeholder: ClassVar[str] = ""
    _search_cls: ClassVar[type[Input]] = Input
    _title_text: str = ""
    _initial_query: str = ""

    def compose(self) -> ComposeResult:
        p = self._prefix
        with Vertical(id=f"{p}-dialog"):
            yield Static(self._title_text, id=f"{p}-title", classes="modal-title", markup=False)
            if self._placeholder:
                yield self._search_cls(
                    value=self._initial_query, placeholder=self._placeholder, id=f"{p}-search"
                )
            yield OptionList(id=f"{p}-list")
            if p == "model":
                yield Static("", id="model-details", markup=False)
            yield Static(picker_hint(self._hint, p), classes="modal-hint", markup=False)

    def on_mount(self) -> None:
        self._refresh(self._initial_query, initial=True)
        self.query_one(f"#{self._prefix}-{'search' if self._placeholder else 'list'}").focus()

    def _populate(
        self, rows: Sequence[tuple[str, str | Content]], highlight_id: str | None = None
    ) -> None:
        opt_list = self.query_one(f"#{self._prefix}-list", OptionList)
        opt_list.clear_options()
        hi = 0
        for idx, (opt_id, text) in enumerate(rows):
            prompt = text if isinstance(text, Content) else Content(text)
            opt_list.add_option(Option(prompt, id=opt_id))
            if highlight_id is not None and opt_id == highlight_id:
                hi = idx
        if rows:
            opt_list.highlighted = hi
        else:
            opt_list.add_option(Option(Content(picker_hint(self._empty)), disabled=True))

    def _refresh(self, query: str, *, initial: bool = False) -> None: ...

    def on_input_changed(self, event: Input.Changed) -> None:
        self._refresh(event.value)

    @on(Input.Submitted)
    @on(OptionList.OptionSelected)
    def _handle_activate(self) -> None:
        self.action_activate("once")

    def action_activate(self, mode: str = "once") -> None: ...

    def action_navigate(self, direction: str) -> None:
        ol = self.query_one(f"#{self._prefix}-list", OptionList)
        nav = {
            "up": ol.action_cursor_up,
            "down": ol.action_cursor_down,
            "page_up": ol.action_page_up,
            "page_down": ol.action_page_down,
        }
        if ol.option_count and (fn := nav.get(direction)):
            fn()

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)
