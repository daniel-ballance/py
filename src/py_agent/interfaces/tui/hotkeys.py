"""The `/hotkeys` reference, kept in step with the bindings in palette.py and composer.py."""

_HOTKEY_SECTIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "App",
        (
            ("Esc", "Interrupt the running turn"),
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
            ("Enter", "Send or steer the running turn"),
            ("Alt+Up", "Edit queued messages"),
            ("Alt+Enter", "Queue a follow-up after the turn"),
            ("Shift+Enter", "Insert newline"),
            ("Ctrl+A / Ctrl+E", "Move to start / end of line"),
            ("Ctrl+W", "Delete previous word"),
            ("Ctrl+U / Ctrl+K", "Delete to line start / end"),
            ("Up / Down", "Prompt history"),
            ("Tab", "Complete slash command or @file"),
            ("Ctrl+V twice", "Expand a collapsed paste"),
            ("Ctrl+G", "Edit the draft in $EDITOR"),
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


def format_hotkeys_reference() -> str:
    """Return a clean categorized `/hotkeys` reference table for Py's TUI."""
    lines: list[str] = ["Py Keyboard Shortcuts"]
    for title, bindings in _HOTKEY_SECTIONS:
        lines.append("")
        lines.append(title)
        lines.extend(f"  {key:<24} {desc}" for key, desc in bindings)
    return "\n".join(lines)


__all__ = ["format_hotkeys_reference"]
