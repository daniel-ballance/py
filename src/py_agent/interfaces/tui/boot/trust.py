"""Choose startup trust before plugin imports and edit saved decisions from /trust."""

from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from py_agent.config import PySettings
from py_agent.config.trust import TrustChoice, apply_trust_choice, saved_trust
from py_agent.interfaces.tui.keys.hotkeys import picker_hint


def _status(*, trusted: bool) -> str:
    return "trusted" if trusted else "untrusted"


class TrustModal(ModalScreen[TrustChoice | None]):
    """Scope all changes to the local machine, even for a connected client."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "cancel", "Cancel")]
    DEFAULT_CSS = """
    TrustModal { align: center middle; }
    TrustModal > VerticalScroll {
        width: 82; max-width: 96%; height: auto; max-height: 95%;
        border: round $primary; background: $surface; padding: 0 1;
    }
    TrustModal .trust-title { color: $accent; text-style: bold; }
    TrustModal OptionList, TrustModal OptionList:focus {
        height: auto; margin: 1 0; border: none; padding: 0;
    }
    TrustModal .trust-hint { color: $text-muted; }
    """

    def __init__(self, workspace: Path, details: str, *, startup: bool) -> None:
        super().__init__()
        self._workspace = workspace
        self._details = details
        self._startup = startup

    def compose(self) -> ComposeResult:
        choices = {
            TrustChoice.TRUST: "Trust this folder",
            TrustChoice.PARENT: f"Trust parent and descendants ({self._workspace.parent})",
        }
        if self._startup:
            choices[TrustChoice.SESSION] = "Trust for this session only"
        choices[TrustChoice.DENY] = "Do not trust this folder"
        if self._startup:
            choices[TrustChoice.SKIP] = "Do not trust for this session only"
        else:
            choices[TrustChoice.FORGET] = "Forget this decision and restore inheritance"
        with VerticalScroll():
            yield Static("Local project trust", classes="trust-title", markup=False)
            yield Static(str(self._workspace), markup=False)
            yield Static(self._details, markup=False)
            yield OptionList(
                *(Option(Content(label), id=key.name) for key, label in choices.items())
            )
            cancel = "skip this session" if self._startup else "cancel"
            yield Static(
                picker_hint(f"↑ ↓ choose · Enter confirm · Esc {cancel}"),
                classes="trust-hint",
                markup=False,
            )

    def on_mount(self) -> None:
        options = self.query_one(OptionList)
        options.highlighted = options.option_count - 1 if self._startup else None
        options.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_id is not None:
            self.dismiss(TrustChoice[event.option_id])

    def action_cancel(self) -> None:
        self.dismiss(None)


class TrustApp(App[TrustChoice | None]):
    """Small preflight app with no project theme, extensions or agent runtime."""

    def __init__(self, workspace: Path, resources: tuple[str, ...]) -> None:
        super().__init__()
        self.theme = "tokyo-night"
        self._workspace = workspace
        self._resources = resources

    def on_mount(self) -> None:
        details = (
            f"Found {', '.join(self._resources)}.\n"
            "Trust allows project settings, instructions and code to load. "
            "Plugins can run immediately. Shell and file tools remain available either way."
        )
        self.push_screen(TrustModal(self._workspace, details, startup=True), self.exit)


def prompt_for_trust(workspace: Path, resources: tuple[str, ...]) -> TrustChoice | None:
    return TrustApp(workspace, resources).run()


def manage_trust(
    app: App[str | None],
    settings: PySettings,
    notice: Callable[[str], None],
    error: Callable[[str], None],
) -> None:
    workspace = settings.resolved_workspace
    try:
        saved = saved_trust(workspace)
    except (OSError, ValueError) as exc:
        error(str(exc))
        return
    decision = f"{_status(trusted=saved[1])} at {saved[0]}" if saved else "none"
    current = _status(trusted=settings.project_trusted)
    details = (
        f"Local process is {current}. Saved decision is {decision}.\n"
        "Changes take effect on restart. Remote hosts manage their own trust."
    )

    def save(choice: TrustChoice | None) -> None:
        if choice is None:
            return
        try:
            apply_trust_choice(workspace, choice)
        except (OSError, ValueError) as exc:
            error(str(exc))
            return
        notice("Updated local project trust. Restart Py to apply the change.")

    app.push_screen(TrustModal(workspace, details, startup=False), save)
