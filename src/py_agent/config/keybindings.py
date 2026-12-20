"""Validated composer bindings shared by local and connected clients."""

import re
from collections.abc import Mapping
from typing import Annotated

from pydantic import BeforeValidator

SUBMIT = "tui.input.submit"
NEWLINE = "tui.input.newLine"
COMPLETE = "tui.input.tab"
FOLLOW = "app.message.followUp"
DEQUEUE = "app.message.dequeue"
EDITOR = "app.editor.external"
INTERRUPT = "app.interrupt"

DEFAULTS = {
    SUBMIT: ("enter",),
    NEWLINE: ("shift+enter", "ctrl+j"),
    COMPLETE: ("tab",),
    FOLLOW: ("alt+enter", "ctrl+q"),
    DEQUEUE: ("alt+up",),
    EDITOR: ("ctrl+g",),
    INTERRUPT: ("escape",),
}
_RESERVED = {
    "ctrl+c",
    "ctrl+d",
    "ctrl+l",
    "ctrl+n",
    "ctrl+o",
    "ctrl+p",
    "alt+p",
    "ctrl+t",
    "shift+tab",
    "ctrl+v",
    "ctrl+x",
    "f1",
    "ctrl+z",
    "ctrl+home",
    "ctrl+end",
}
_NAMED = re.compile(
    r"enter|escape|tab|up|down|left|right|home|end|pageup|pagedown|f(?:[1-9]|1\d|2[0-4])"
)
_ALIASES = {"esc": "escape", "return": "enter"}
_MODIFIERS = {"ctrl", "alt", "shift"}


def _chord(raw: str) -> str:
    *modifiers, key = raw.lower().strip().split("+")
    key = _ALIASES.get(key, key)
    mods = set(modifiers)
    chord = "+".join([*sorted(mods), key])
    letter = re.fullmatch("[a-z0-9]|space", key) is not None and mods.intersection({"alt", "ctrl"})
    if (
        len(mods) != len(modifiers)
        or not mods <= _MODIFIERS
        or not (_NAMED.fullmatch(key) or letter)
    ):
        msg = f"Unknown key {raw!r}. Try alt+enter, ctrl+q or f2."
        raise ValueError(msg)
    if chord in _RESERVED:
        msg = f"Key {chord!r} is already assigned to a Py shortcut."
        raise ValueError(msg)
    return chord


def _bindings(value: object) -> object:
    if not isinstance(value, Mapping):
        return value
    result = DEFAULTS.copy()
    for action, keys in value.items():
        if action not in DEFAULTS:
            msg = f"Unknown keybinding action {action!r}. Choose from {', '.join(DEFAULTS)}."
            raise ValueError(msg)
        entries = [keys] if isinstance(keys, str) else keys
        if not isinstance(entries, (list, tuple)) or not all(isinstance(k, str) for k in entries):
            msg = f"Expected a key or list of keys for {action}."
            raise ValueError(msg)
        result[action] = tuple(dict.fromkeys(_chord(key) for key in entries))
    if not result[SUBMIT] or not result[INTERRUPT]:
        msg = "Submit and interrupt each need at least one key."
        raise ValueError(msg)
    assigned: dict[str, str] = {}
    for action, keys in result.items():
        for key in keys:
            if key in assigned:
                msg = f"Key {key!r} is bound to both {assigned[key]} and {action}."
                raise ValueError(msg)
            assigned[key] = action
    return result


type Keybindings = Annotated[dict[str, tuple[str, ...]], BeforeValidator(_bindings)]
