"""Single-line non-focusable strip displaying a staged one-prompt model/effort override."""

from typing import ClassVar

from textual.content import Content
from textual.widgets import Static

from py_agent.config.keybindings import CLEAR_ONCE, DEFAULTS, FOLLOW, Keybindings
from py_agent.interfaces.tui.chrome.chrome import format_token_count, model_display_name
from py_agent.interfaces.tui.keys.hotkeys import label
from py_agent.interfaces.tui.session.turn_choice import TurnChoice


def _strip_candidates(
    choice: TurnChoice,
    *,
    window: int | None,
    fast_effective: bool,
    running: bool,
    bindings: Keybindings,
) -> list[str]:
    clear_key = label(bindings, CLEAR_ONCE, first=True) if bindings[CLEAR_ONCE] else ""
    follow_key = label(bindings, FOLLOW, first=True) if bindings[FOLLOW] else ""
    full_model = model_display_name(choice.spec)
    short_model = choice.spec.split(":", maxsplit=1)[-1]
    win_parts = [format_token_count(window)] if window is not None else []
    fast_parts = ["Fast*"] if fast_effective else []
    clear_hint = [f"{clear_key} clear"] if clear_key else []
    follow_hint = [f"{follow_key} follow-up"] if running and follow_key else []
    all_hints = [*follow_hint, *clear_hint]
    base_full = ["Once", full_model, choice.reasoning_label, *fast_parts]
    base_short = ["Once", short_model, choice.reasoning_label, *fast_parts]
    return [
        " · ".join([*base_full, *win_parts, *all_hints]),
        " · ".join([*base_full, *all_hints]),
        " · ".join([*base_short, *all_hints]),
        " · ".join([*base_short, *clear_hint]),
        " · ".join(base_short),
    ]


class DraftOverrideStrip(Static):
    """Compact one-line banner above the composer announcing an armed one-prompt override."""

    can_focus = False
    DEFAULT_CSS: ClassVar[str] = """
    DraftOverrideStrip {
        height: 1;
        width: 100%;
        background: $surface;
        color: $accent;
        padding: 0 1;
        text-wrap: nowrap;
        overflow-x: hidden;
    }
    """

    def __init__(self) -> None:
        super().__init__("", id="draft-override-strip", markup=False)
        self.display = False
        self._choice: TurnChoice | None = None
        self._window: int | None = None
        self._fast_effective = False
        self._running = False
        self._bindings: Keybindings = DEFAULTS

    def update_override(
        self,
        choice: TurnChoice | None,
        *,
        window: int | None,
        fast_effective: bool,
        running: bool,
        bindings: Keybindings,
    ) -> None:
        """Show the staged override with width-aware fallback, or hide when unarmed."""
        self._choice = choice
        self._window = window
        self._fast_effective = fast_effective
        self._running = running
        self._bindings = bindings
        if choice is None:
            if self.display or self.content:
                self.display = False
                self.update("")
                self.tooltip = None
            return
        self.display = True
        self._render_strip(choice)

    def on_resize(self) -> None:
        if self._choice is not None:
            self._render_strip(self._choice)

    def _render_strip(self, choice: TurnChoice) -> None:
        candidates = _strip_candidates(
            choice,
            window=self._window,
            fast_effective=self._fast_effective,
            running=self._running,
            bindings=self._bindings,
        )
        self.tooltip = candidates[0]
        fallback_width = max(10, self.app.size.width - 2) if self.is_attached else 80
        width = self.content_size.width or fallback_width
        chosen = next(
            (line for line in candidates if Content(line).cell_length <= width),
            Content(candidates[-1]).truncate(width, ellipsis=True).plain,
        )
        self.update(chosen)
