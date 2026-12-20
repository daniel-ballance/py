"""The `/hotkeys` reference, kept in step with the bindings in palette.py and composer.py."""

from py_agent.config.keybindings import (
    COMPLETE,
    DEFAULTS,
    DEQUEUE,
    EDITOR,
    FOLLOW,
    INTERRUPT,
    NEWLINE,
    SUBMIT,
    Keybindings,
)


def label(bindings: Keybindings, action: str, *, first: bool = False) -> str:
    keys = bindings[action][:1] if first else bindings[action]
    return " / ".join(key.title().replace("Escape", "Esc") for key in keys) or "Unbound"


def composer_hint(bindings: Keybindings, *, running: bool) -> str:
    submit = label(bindings, SUBMIT, first=True)
    if running:
        pieces = [f"{submit} steer"]
        if bindings[FOLLOW]:
            pieces.append(f"{label(bindings, FOLLOW, first=True)} follow-up")
        pieces.append(f"{label(bindings, INTERRUPT, first=True)} stop")
        return " · ".join(pieces)
    hint = "Ask Py" if submit == "Enter" else f"Ask Py  ·  {submit} send"
    if bindings[NEWLINE]:
        hint += f"  ·  {label(bindings, NEWLINE, first=True)} newline"
    return hint + "  / commands  @ files"


def editor_key(bindings: Keybindings, key: str) -> str:
    """Map configured keys to composer commands before TextArea handles editor shortcuts."""
    for action, keys in bindings.items():
        if key in keys:
            return DEFAULTS[action][0]
    return "" if any(key in keys for keys in DEFAULTS.values()) else key


_HOTKEY_SECTIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "App",
        (
            (INTERRUPT, "Interrupt the running turn"),
            ("Ctrl+C", "Clear the editor (twice quickly: quit)"),
            ("Ctrl+D", "Quit when the editor is empty"),
            ("Shift+Tab", "Cycle thinking level"),
            ("F1", "Open command palette"),
            ("Ctrl+L", "Open model picker"),
            ("Ctrl+P / Alt+P", "Cycle scoped models forward / backward"),
            ("Ctrl+O", "Expand or collapse tool output"),
            ("Ctrl+T", "Show or hide thinking blocks"),
            ("Ctrl+N", "Start a new session"),
            ("PgUp / PgDn", "Scroll the transcript"),
            ("Ctrl+Home / Ctrl+End", "Jump to top / latest"),
        ),
    ),
    (
        "Editor",
        (
            (SUBMIT, "Send or steer the running turn"),
            (DEQUEUE, "Edit queued messages"),
            (FOLLOW, "Queue a follow-up after the turn"),
            (NEWLINE, "Insert newline"),
            ("Ctrl+A / Ctrl+E", "Move to start / end of line"),
            ("Ctrl+W", "Delete previous word"),
            ("Ctrl+U / Ctrl+K", "Delete to line start / end"),
            ("Up / Down", "Prompt history"),
            (COMPLETE, "Complete slash command or @file"),
            ("Ctrl+V twice", "Expand a collapsed paste"),
            (EDITOR, "Edit the draft in $EDITOR"),
            ("Ctrl+X", "Copy the last reply (no selection)"),
            ("!command", "Run a shell command yourself"),
            ("@path", "Attach a file"),
        ),
    ),
    (
        "Model & Thinking Modals",
        (
            ("Up / Down / PgUp / PgDn", "Navigate list while searching"),
            ("Enter", "Select highlighted model or thinking level"),
            ("Ctrl+S", "Select and save as default"),
            ("Tab", "Toggle Scoped-only vs All models"),
            ("Esc", "Close modal"),
        ),
    ),
    (
        "Scoped Models Modal",
        (
            ("Enter / Space", "Toggle highlighted model in cycle"),
            ("Ctrl+A / Ctrl+X", "Enable all / clear all visible models"),
            ("Ctrl+P", "Toggle all models for highlighted provider"),
            ("Alt+Up / Alt+Down", "Reorder enabled model in cycle"),
            ("Ctrl+S", "Save scoped cycle order"),
            ("Esc", "Cancel without saving"),
        ),
    ),
    (
        "Session Picker",
        (
            ("Up / Down / PgUp / PgDn", "Navigate sessions while searching"),
            ("Enter", "Resume highlighted session"),
            ("Ctrl+R", "Inline rename highlighted session"),
            ("Ctrl+D", "Delete highlighted session (inactive only)"),
            ("Ctrl+S", "Cycle sort order (recent / runs / name)"),
            ("Ctrl+N", "Toggle named-only filter"),
            ("Esc", "Cancel rename or close modal"),
        ),
    ),
)


def format_hotkeys_reference(keys: Keybindings = DEFAULTS) -> str:
    """Return a clean categorized `/hotkeys` reference table for Py's TUI."""
    lines: list[str] = ["Py Keyboard Shortcuts"]
    for title, bindings in _HOTKEY_SECTIONS:
        lines.append("")
        lines.append(title)
        for key, desc in bindings:
            shortcut = label(keys, key) if key in keys else key
            lines.append(f"  {shortcut:<24} {desc}")
    return "\n".join(lines)


__all__ = ["format_hotkeys_reference"]
