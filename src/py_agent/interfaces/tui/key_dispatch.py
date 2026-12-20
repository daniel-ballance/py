"""Translate a physical key once, before Textual dispatches priority and widget bindings."""

from collections.abc import Callable
from dataclasses import dataclass

from textual import events
from textual.app import App
from textual.screen import ModalScreen, Screen

from py_agent.config.keybindings import (
    DEFAULTS,
    EDITOR_KEYS,
    MODEL_KEYS,
    SELECTION_KEYS,
    SESSION_KEYS,
    THINKING_KEYS,
    TREE_KEYS,
    Keybindings,
)
from py_agent.interfaces.tui.composer import Composer
from py_agent.interfaces.tui.model_modal import (
    ModelPickerModal,
    ScopedModelsModal,
    ThinkingPickerModal,
)
from py_agent.interfaces.tui.session_modal import SessionPickerModal
from py_agent.interfaces.tui.tree_modal import SessionTreeModal


def _scope(screen: Screen) -> dict[str, tuple[str, ...]]:
    if isinstance(screen, SessionTreeModal) and not screen.editing:
        return SELECTION_KEYS | TREE_KEYS
    if isinstance(screen, SessionPickerModal):
        return SELECTION_KEYS | SESSION_KEYS
    if isinstance(screen, ScopedModelsModal):
        return SELECTION_KEYS | MODEL_KEYS
    if isinstance(screen, ModelPickerModal):
        return SELECTION_KEYS | {"app.models.save": MODEL_KEYS["app.models.save"]}
    if isinstance(screen, ThinkingPickerModal):
        return SELECTION_KEYS | THINKING_KEYS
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
    return _translate(keys, EDITOR_KEYS, key)


@dataclass(frozen=True, slots=True)
class KeyRouter:
    """Use the host's existing clear and slash command handlers for direct actions."""

    app: App
    clear: Callable[[], None]
    command: Callable[[str], None]

    def _editor_action(self, composer: Composer, action: str) -> None:
        if action == "app.clear":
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
            self.app.query_one("#transcript").scroll_relative(
                y=-1 if action.endswith("Up") else 1, animate=False
            )

    def route(self, event: events.Event, keys: Keybindings) -> bool:
        """Return whether this key was consumed before normal Textual delivery."""
        if not isinstance(event, events.Key) or event.is_forwarded:
            return False
        key = {"ctrl+-": "ctrl+minus", "ctrl+_": "ctrl+underscore"}.get(event.key, event.key)
        if isinstance(self.app.focused, Composer):
            mapped = _editor_key(self.app.focused, keys, key)
            if mapped is not None and mapped in DEFAULTS:
                self._editor_action(self.app.focused, mapped)
                return True
        else:
            screen = self.app.screen
            scope = _scope(screen)
            if isinstance(screen, SessionTreeModal) and not screen.editing:
                key = f"shift+{key.lower()}" if len(key) == 1 and key.isupper() else key
                for action in TREE_KEYS:
                    if key in keys[action]:
                        screen.tree_action(action)
                        return True
            mapped = _translate(keys, scope, key)
        if mapped is None:
            return True
        if mapped != event.key:
            event.key, event.character = mapped, None
        return False
