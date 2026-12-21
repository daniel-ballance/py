"""Validated terminal bindings shared by local and connected clients."""

import re
from collections.abc import Mapping
from typing import Annotated

from pydantic import BeforeValidator

SUBMIT = "tui.input.submit"
NEWLINE = "tui.input.newLine"
COMPLETE = "tui.input.tab"
FOLLOW = "app.message.followUp"
DEQUEUE = "app.message.dequeue"
CLEAR_ONCE = "app.message.clearOnce"
EDITOR = "app.editor.external"
INTERRUPT = "app.interrupt"

SEARCH = "tui.altScreen.search"
NEXT_MATCH = "tui.altScreen.searchNext"
PREVIOUS_MATCH = "tui.altScreen.searchPrevious"
CLOSE_SEARCH = "tui.altScreen.searchClose"
SEARCH_KEYS = {
    NEXT_MATCH: ("enter", "ctrl+g"),
    PREVIOUS_MATCH: ("shift+enter", "ctrl+shift+g"),
    CLOSE_SEARCH: ("escape",),
}

COMPOSER_KEYS: dict[str, tuple[str, ...]] = {
    SEARCH: ("alt+g", "ctrl+shift+f"),
    SUBMIT: ("enter",),
    NEWLINE: ("shift+enter", "ctrl+j"),
    COMPLETE: ("tab",),
    FOLLOW: ("alt+enter", "ctrl+q"),
    DEQUEUE: ("alt+up",),
    CLEAR_ONCE: ("alt+x",),
    EDITOR: ("ctrl+g",),
    INTERRUPT: ("escape",),
    "tui.input.copy": ("ctrl+c",),
    "tui.editor.cursorUp": ("up",),
    "tui.editor.cursorDown": ("down",),
    "tui.editor.historyPrevious": (),
    "tui.editor.historyNext": (),
    "tui.editor.cursorLeft": ("left", "ctrl+b"),
    "tui.editor.cursorRight": ("right", "ctrl+f"),
    "tui.editor.cursorWordLeft": ("alt+left", "ctrl+left", "alt+b"),
    "tui.editor.cursorWordRight": ("alt+right", "ctrl+right", "alt+f"),
    "tui.editor.cursorLineStart": ("home", "ctrl+a"),
    "tui.editor.cursorLineEnd": ("end", "ctrl+e"),
    "tui.editor.pageUp": (),
    "tui.editor.pageDown": (),
    "tui.editor.deleteCharBackward": ("backspace",),
    "tui.editor.deleteCharForward": ("delete", "ctrl+d"),
    "tui.editor.deleteWordBackward": ("ctrl+w", "ctrl+backspace", "alt+backspace"),
    "tui.editor.deleteWordForward": ("alt+d", "alt+delete"),
    "tui.editor.deleteToLineStart": ("ctrl+u",),
    "tui.editor.deleteToLineEnd": ("ctrl+k",),
    "tui.editor.jumpForward": ("ctrl+]",),
    "tui.editor.jumpBackward": ("alt+ctrl+]",),
    "tui.editor.yank": (),
    "tui.editor.yankPop": ("alt+y",),
    "tui.editor.undo": ("ctrl+z", "ctrl+minus", "ctrl+underscore"),
    "tui.altScreen.pageUp": ("pageup",),
    "tui.altScreen.pageDown": ("pagedown",),
    "tui.altScreen.top": ("ctrl+home",),
    "tui.altScreen.bottom": ("ctrl+end",),
    "tui.altScreen.lineUp": (),
    "tui.altScreen.lineDown": (),
    "tui.altScreen.halfPageUp": (),
    "tui.altScreen.halfPageDown": (),
    "tui.altScreen.previousPrompt": ("alt+k", "ctrl+shift+up"),
    "tui.altScreen.nextPrompt": ("alt+j", "ctrl+shift+down"),
    "app.clear": ("ctrl+c",),
    "app.suspend": (),
    "app.exit": ("ctrl+d",),
    "app.clipboard.pasteImage": ("ctrl+v",),
    "app.session.new": ("ctrl+n",),
    "app.session.tree": (),
    "app.session.fork": (),
    "app.session.resume": (),
    "app.model.select": ("ctrl+l",),
    "app.model.cycleForward": ("ctrl+p",),
    "app.model.cycleBackward": ("alt+p",),
    "app.thinking.cycle": ("shift+tab",),
    "app.thinking.toggle": ("ctrl+t",),
    "app.tools.expand": ("ctrl+o",),
    "app.message.copy": ("ctrl+x",),
}
EDITOR_KEYS = COMPOSER_KEYS | SEARCH_KEYS
SELECTION_KEYS: dict[str, tuple[str, ...]] = {
    "tui.select.up": ("up",),
    "tui.select.down": ("down",),
    "tui.select.pageUp": ("pageup",),
    "tui.select.pageDown": ("pagedown",),
    "tui.select.confirm": ("enter",),
    "tui.select.cancel": ("escape",),
}
SESSION_KEYS: dict[str, tuple[str, ...]] = {
    "app.session.toggleSort": ("ctrl+s",),
    "app.session.toggleNamedFilter": ("ctrl+n",),
    "app.session.rename": ("ctrl+r",),
    "app.session.togglePath": ("ctrl+p",),
    "app.session.deleteNoninvasive": ("ctrl+backspace",),
    "app.session.delete": ("ctrl+d",),
}
MODEL_KEYS: dict[str, tuple[str, ...]] = {
    "app.models.save": ("ctrl+s",),
    "app.models.useOnce": ("ctrl+g",),
    "app.models.enableAll": ("ctrl+a",),
    "app.models.clearAll": ("ctrl+x",),
    "app.models.toggleProvider": ("ctrl+p",),
    "app.models.reorderUp": ("alt+up",),
    "app.models.reorderDown": ("alt+down",),
}
THINKING_KEYS: dict[str, tuple[str, ...]] = {
    "app.thinking.save": ("ctrl+s",),
    "app.thinking.useOnce": ("ctrl+g",),
}
TREE_KEYS: dict[str, tuple[str, ...]] = {
    "app.tree.foldOrUp": ("ctrl+left", "alt+left"),
    "app.tree.unfoldOrDown": ("ctrl+right", "alt+right"),
    "app.tree.editLabel": ("shift+l",),
    "app.tree.toggleLabelTimestamp": ("shift+t",),
    "app.tree.filter.default": ("ctrl+d",),
    "app.tree.filter.noTools": ("ctrl+t",),
    "app.tree.filter.userOnly": ("ctrl+u",),
    "app.tree.filter.labeledOnly": ("ctrl+l",),
    "app.tree.filter.all": ("ctrl+a",),
    "app.tree.filter.cycleForward": ("ctrl+o",),
    "app.tree.filter.cycleBackward": ("alt+i", "ctrl+shift+o"),
}
DEFAULTS = TREE_KEYS | EDITOR_KEYS | SELECTION_KEYS | SESSION_KEYS | MODEL_KEYS | THINKING_KEYS
_FALLBACKS = {
    SEARCH: "alt+g",
    "tui.altScreen.previousPrompt": "alt+k",
    "tui.altScreen.nextPrompt": "alt+j",
    "app.tree.filter.cycleBackward": "alt+i",
}
_SHARED = ({"app.clear", "tui.input.copy"}, {"app.exit", "tui.editor.deleteCharForward"})
_NAMED = re.compile(
    r"enter|escape|tab|backspace|delete|minus|underscore|up|down|left|right|"
    r"home|end|pageup|pagedown|f(?:[1-9]|1\d|2[0-4])"
)
_ALIASES = {"esc": "escape", "return": "enter", "-": "minus", "_": "underscore"}
_MODIFIERS = {"ctrl", "alt", "shift"}


def _chord(raw: str, *, tree: bool) -> str:
    *modifiers, key = raw.lower().strip().split("+")
    key = _ALIASES.get(key, key)
    mods = set(modifiers)
    chord = "+".join([*sorted(mods), key])
    letter = re.fullmatch("[a-z0-9]|space|]", key) is not None and mods.intersection(
        {"alt", "ctrl"}
    )
    shifted = tree and mods == {"shift"} and re.fullmatch("[a-z]", key) is not None
    if (
        len(mods) != len(modifiers)
        or not mods <= _MODIFIERS
        or not (_NAMED.fullmatch(key) or letter or shifted)
    ):
        msg = f"Unknown key {raw!r}. Try alt+enter, ctrl+q or f2."
        raise ValueError(msg)
    if chord in {"f1", "ctrl+y", "ctrl+shift+k"}:
        msg = f"Key {chord!r} is already assigned to a Py shortcut."
        raise ValueError(msg)
    return chord


def _bindings(value: object) -> object:
    if not isinstance(value, Mapping):
        return value
    result = DEFAULTS.copy()
    for action, keys in value.items():
        if action not in DEFAULTS:
            msg = f"Unknown keybinding action {action!r}. Quote each action name."
            raise ValueError(msg)
        entries = [keys] if isinstance(keys, str) else keys
        if not isinstance(entries, (list, tuple)) or not all(isinstance(k, str) for k in entries):
            msg = f"Expected a key or list of keys for {action}."
            raise ValueError(msg)
        result[action] = tuple(
            dict.fromkeys(_chord(key, tree=action in TREE_KEYS) for key in entries)
        )
    _yield_fallbacks(result, {str(action) for action in value})
    _validate_bindings(result)
    return result


def _yield_fallbacks(result: dict[str, tuple[str, ...]], chosen: set[str]) -> None:
    """Let an explicit binding take a fallback chord from an action the user left at default.

    These terminal-safe aliases became defaults after users could already assign the chords.
    """
    for action, key in _FALLBACKS.items():
        if action in chosen:
            continue
        scope = COMPOSER_KEYS if action in COMPOSER_KEYS else SELECTION_KEYS | TREE_KEYS
        if any(key in result[other] for other in chosen & scope.keys()):
            result[action] = tuple(k for k in result[action] if k != key)


def _validate_bindings(result: dict[str, tuple[str, ...]]) -> None:
    if not result[SUBMIT] or not result[INTERRUPT]:
        msg = "Submit and interrupt each need at least one key."
        raise ValueError(msg)
    if not result["tui.select.cancel"] or not result["tui.select.confirm"]:
        msg = "Selection confirm and cancel each need at least one key."
        raise ValueError(msg)
    if not result[CLOSE_SEARCH]:
        msg = "Transcript search needs a close key."
        raise ValueError(msg)
    for group in (
        COMPOSER_KEYS,
        SEARCH_KEYS,
        *[SELECTION_KEYS | scope for scope in (TREE_KEYS, SESSION_KEYS, MODEL_KEYS, THINKING_KEYS)],
    ):
        _check_conflicts({action: result[action] for action in group})
    for action in (*SELECTION_KEYS, "app.models.save", "app.models.useOnce"):
        if set(result[action]).intersection({"tab", "ctrl+f"}):
            msg = f"Tab and Ctrl+F are already assigned in the model picker ({action})."
            raise ValueError(msg)


def _check_conflicts(bindings: dict[str, tuple[str, ...]]) -> None:
    assigned: dict[str, str] = {}
    for action, keys in bindings.items():
        for key in keys:
            if key in assigned and {action, assigned[key]} not in _SHARED:
                msg = (
                    f"Key {key!r} already assigned. "
                    f"It is bound to both {assigned[key]} and {action}."
                )
                raise ValueError(msg)
            assigned[key] = action


type Keybindings = Annotated[dict[str, tuple[str, ...]], BeforeValidator(_bindings)]
