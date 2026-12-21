"""Translate a physical key once, before Textual dispatches priority and widget bindings."""

import os
from collections.abc import Callable
from dataclasses import dataclass

from textual import events
from textual.app import App
from textual.screen import ModalScreen, Screen

from py_agent.config.keybindings import (
    COMPOSER_KEYS,
    DEFAULTS,
    EDITOR_KEYS,
    MODEL_KEYS,
    NEWLINE,
    SEARCH,
    SELECTION_KEYS,
    SESSION_KEYS,
    THINKING_KEYS,
    TREE_KEYS,
    Keybindings,
)
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.modals.model_modal import (
    ModelPickerModal,
    ScopedModelsModal,
    ThinkingPickerModal,
)
from py_agent.interfaces.tui.modals.queue_modal import QueueModal
from py_agent.interfaces.tui.modals.session_modal import SessionPickerModal
from py_agent.interfaces.tui.modals.tree_modal import SessionTreeModal
from py_agent.interfaces.tui.review.modal import DiffReview
from py_agent.interfaces.tui.transcript.navigation import PROMPT_KEYS, navigate_transcript
from py_agent.interfaces.tui.transcript.search import SearchInput

_EDIT_MODAL_KEYS: dict[str, tuple[str, ...]] = {
    action: SELECTION_KEYS[action] for action in ("tui.select.confirm", "tui.select.cancel")
}
_QUEUE_EDIT_KEYS: dict[str, tuple[str, ...]] = {
    **_EDIT_MODAL_KEYS,
    NEWLINE: COMPOSER_KEYS[NEWLINE],
}
_MODAL_EXTRA_KEYS: tuple[tuple[type[Screen], dict[str, tuple[str, ...]]], ...] = (
    (SessionPickerModal, SESSION_KEYS),
    (ScopedModelsModal, {k: v for k, v in MODEL_KEYS.items() if k != "app.models.useOnce"}),
    (
        ModelPickerModal,
        {
            "app.models.save": MODEL_KEYS["app.models.save"],
            "app.models.useOnce": MODEL_KEYS["app.models.useOnce"],
        },
    ),
    (ThinkingPickerModal, THINKING_KEYS),
)


def _scope(screen: Screen) -> dict[str, tuple[str, ...]]:
    if isinstance(screen, DiffReview) and screen.editing:
        return _EDIT_MODAL_KEYS
    if isinstance(screen, QueueModal) and screen.editing:
        return _QUEUE_EDIT_KEYS
    if isinstance(screen, SessionTreeModal) and not screen.editing:
        return SELECTION_KEYS | TREE_KEYS
    for modal_type, extra in _MODAL_EXTRA_KEYS:
        if isinstance(screen, modal_type):
            return SELECTION_KEYS | extra
    return SELECTION_KEYS if isinstance(screen, ModalScreen) else EDITOR_KEYS


def _translate(keys: Keybindings, defaults: Keybindings, key: str) -> str | None:
    for action in defaults:
        if key in keys[action]:
            return DEFAULTS[action][0] if DEFAULTS[action] else action
    return None if any(key in value for value in defaults.values()) else key


def _editor_key(composer: Composer, keys: Keybindings, key: str) -> str | None:
    if composer.menu_open:
        choice = _translate(keys, SELECTION_KEYS, key)
        if (
            choice is None
            or choice != key
            or key in ("up", "down", "pageup", "pagedown", "enter", "escape")
        ):
            return choice
    return _context_key(composer, keys, key)


def _context_key(composer: Composer, keys: Keybindings, key: str) -> str | None:
    if not composer.text and key in keys["app.exit"]:
        return "ctrl+d"
    if composer.selected_text and key in keys["tui.input.copy"]:
        return "ctrl+c"
    if composer.selected_text and key == "ctrl+x":
        return key
    if key in keys["app.clear"]:
        return "app.clear"
    if (
        key in keys["tui.input.copy"]
        or (composer.selected_text and key in keys["app.message.copy"])
        or (key in keys["app.exit"] and key not in keys["tui.editor.deleteCharForward"])
    ):
        return None
    return _translate(keys, COMPOSER_KEYS, key)


def _has_job_control(app: App) -> bool:
    if app.is_headless or app.is_web or os.name != "posix":
        return False
    try:
        return os.tcgetpgrp(0) == os.getpgrp() and os.getsid(0) != os.getpgrp()
    except OSError:
        return False


@dataclass(frozen=True, slots=True)
class KeyRouter:
    """Use the host's existing clear and slash command handlers for direct actions."""

    app: App
    clear: Callable[[], None]
    command: Callable[[str], None]

    def _editor_action(self, composer: Composer, action: str) -> None:
        if action == "app.suspend":
            if _has_job_control(self.app):
                self.app.action_suspend_process()
                self.app.refresh(layout=True)
            else:
                self.app.notify("Suspend unavailable: no shell job control.")
        elif action == "app.clear":
            self.clear()
        elif action.startswith("app.session."):
            self.command("/" + action.rsplit(".", 1)[-1])
        elif action.startswith("tui.editor.history"):
            composer.browse_history(-1 if action.endswith("Previous") else 1)
        elif action.startswith("tui.editor.page"):
            if action.endswith("Up"):
                composer.action_cursor_page_up()
            else:
                composer.action_cursor_page_down()
        else:
            navigate_transcript(self.app.query_one("#transcript"), action)

    def route(self, event: events.Event, keys: Keybindings) -> bool:
        """Return whether this key was consumed before normal Textual delivery."""
        if not isinstance(event, events.Key) or event.is_forwarded:
            return False
        key = {"ctrl+-": "ctrl+minus", "ctrl+_": "ctrl+underscore"}.get(event.key, event.key)
        key = key.replace("ctrl+right_square_bracket", "ctrl+]")
        key = key.replace("ctrl+alt+right_square_bracket", "alt+ctrl+]").replace(
            "ctrl+alt+]", "alt+ctrl+]"
        )
        focused = self.app.focused
        if isinstance(focused, SearchInput):
            return focused.route_search(keys, key)
        if isinstance(focused, Composer):
            consumed, mapped = self._composer_key(focused, keys, key)
        else:
            consumed, mapped = self._screen_key(keys, key)
        if consumed or mapped is None:
            return True
        if mapped != event.key:
            event.key, event.character = mapped, None
        return False

    def _composer_key(
        self, composer: Composer, keys: Keybindings, key: str
    ) -> tuple[bool, str | None]:
        if key in keys[SEARCH]:
            self.app.screen.mount(SearchInput(), before=composer)
            return True, None
        mapped = _editor_key(composer, keys, key)
        if (
            mapped is not None
            and (mapped in DEFAULTS or mapped in PROMPT_KEYS)
            and mapped != "tui.editor.yank"
        ):
            self._editor_action(composer, PROMPT_KEYS.get(mapped, mapped))
            return True, mapped
        return False, mapped

    def _screen_key(self, keys: Keybindings, key: str) -> tuple[bool, str | None]:
        screen = self.app.screen
        if isinstance(screen, SessionTreeModal) and not screen.editing:
            key = f"shift+{key.lower()}" if len(key) == 1 and key.isupper() else key
            for action in TREE_KEYS:
                if key in keys[action]:
                    screen.tree_action(action)
                    return True, None
        return False, _translate(keys, _scope(screen), key)
