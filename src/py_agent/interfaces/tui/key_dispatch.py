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
    SEARCH,
    SELECTION_KEYS,
    SESSION_KEYS,
    THINKING_KEYS,
    Keybindings,
)
from py_agent.interfaces.tui.composer import Composer
from py_agent.interfaces.tui.model_modal import (
    ModelPickerModal,
    ScopedModelsModal,
    ThinkingPickerModal,
)
from py_agent.interfaces.tui.session_modal import SessionPickerModal
from py_agent.interfaces.tui.transcript_navigation import PROMPT_KEYS, navigate_transcript
from py_agent.interfaces.tui.transcript_search import SearchInput


def _scope(screen: Screen) -> dict[str, tuple[str, ...]]:
    if isinstance(screen, SessionPickerModal):
        return SELECTION_KEYS | SESSION_KEYS
    if isinstance(screen, ScopedModelsModal):
        return SELECTION_KEYS | MODEL_KEYS
    if isinstance(screen, ModelPickerModal):
        return SELECTION_KEYS | {"app.models.save": MODEL_KEYS["app.models.save"]}
    if isinstance(screen, ThinkingPickerModal):
        return SELECTION_KEYS | THINKING_KEYS
    if isinstance(screen, ModalScreen):
        return SELECTION_KEYS
    return EDITOR_KEYS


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
        if isinstance(self.app.focused, SearchInput):
            return self.app.focused.route_search(keys, key)
        if isinstance(self.app.focused, Composer):
            if key in keys[SEARCH]:
                self.app.screen.mount(SearchInput(), before=self.app.focused)
                return True
            mapped = _editor_key(self.app.focused, keys, key)
            if (
                mapped is not None
                and (mapped in DEFAULTS or mapped in PROMPT_KEYS)
                and mapped != "tui.editor.yank"
            ):
                self._editor_action(self.app.focused, PROMPT_KEYS.get(mapped, mapped))
                return True
        else:
            mapped = _translate(keys, _scope(self.app.screen), key)
        if mapped is None:
            return True
        if mapped != event.key:
            event.key, event.character = mapped, None
        return False
