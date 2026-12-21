"""Modal offering an explicit checkpoint fork when another client owns the session."""

from typing import ClassVar, Literal

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static

from py_agent.interfaces.tui.keys.hotkeys import picker_hint

type BusyDecision = Literal["stay", "fork"]

BUSY_MODAL_TITLE = "Session is busy"
BUSY_MODAL_BODY = "Another client is writing this conversation.\nA settled checkpoint is available."


class BusySessionModal(ModalScreen[BusyDecision]):
    """Confirm staying on a busy session (safe default) or forking its settled checkpoint."""

    DEFAULT_CSS = """
    BusySessionModal {
        align: center middle;
        background: rgba(15, 16, 23, 0.75);
    }
    #busy-session-dialog {
        width: 64;
        max-width: 94%;
        height: auto;
        max-height: 85%;
        background: $surface;
        border: solid $primary;
        padding: 1 2;
    }
    #busy-session-body {
        margin: 1 0;
    }
    #busy-session-options {
        height: auto;
        max-height: 5;
        background: $surface;
        border: none;
        padding: 0;
    }
    #busy-session-dialog .modal-title, #busy-session-dialog .modal-hint {
        padding: 0;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "stay", "Stay here", priority=True),
    ]

    def __init__(self, *, action_label: str = "Fork checkpoint and run") -> None:
        super().__init__()
        self._action_label = action_label

    def compose(self) -> ComposeResult:
        with Vertical(id="busy-session-dialog"):
            yield Static(BUSY_MODAL_TITLE, classes="modal-title", markup=False)
            yield Static(BUSY_MODAL_BODY, id="busy-session-body", markup=False)
            yield OptionList("Stay here", self._action_label, id="busy-session-options")
            yield Static(
                picker_hint("Enter choose · Esc stay"),
                classes="modal-hint",
                markup=False,
            )

    def on_mount(self) -> None:
        options = self.query_one("#busy-session-options", OptionList)
        options.highlighted = 0
        options.focus()

    def action_stay(self) -> None:
        self.dismiss("stay")

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss("fork" if event.option_index == 1 else "stay")
