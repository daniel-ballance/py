"""The `/hotkeys` reference, kept in step with the bindings in palette.py and composer.py."""

import re

from textual import active_app
from textual.content import Content

from py_agent.config.keybindings import (
    CLEAR_ONCE,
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


def composer_hint(bindings: Keybindings, width: int, *, running: bool) -> str:
    submit = label(bindings, SUBMIT, first=True)
    if running:
        pieces = [f"{submit} steer"]
        if bindings[FOLLOW]:
            pieces.append(f"{label(bindings, FOLLOW, first=True)} follow-up")
        pieces.append(f"{label(bindings, INTERRUPT, first=True)} stop")
        return " · ".join(pieces)
    segments = []
    if submit != "Enter":
        segments.append(f"  ·  {submit} send")
    if bindings[NEWLINE]:
        segments.append(f"  ·  {label(bindings, NEWLINE, first=True)} newline")
    hint = "Ask Py"
    for segment in [*segments, "  / commands", "  @ files"]:
        if Content(hint + segment).cell_length > width:
            break
        hint += segment
    return hint


def shortcut(action: str) -> str:
    """Resolve hints while composing a view, including after a config reload."""
    settings = getattr(active_app.get(None), "_settings", None)
    return label(getattr(settings, "keybindings", DEFAULTS), action, first=True)


_PICKER_HINTS = {
    "Enter": "tui.select.confirm",
    "Esc": "tui.select.cancel",
    "Ctrl+R": "app.session.rename",
    "Ctrl+D": "app.session.delete",
    "Ctrl+N": "app.session.toggleNamedFilter",
    "Ctrl+A": "app.models.enableAll",
    "Ctrl+X": "app.models.clearAll",
    "Ctrl+P": "app.models.toggleProvider",
    "Alt+Up": "app.models.reorderUp",
    "Alt+Down": "app.models.reorderDown",
}
_PICKER_KEYS = re.compile(r"\b(?:Enter|Esc|Ctrl\+[RDSNAXPG]|Alt\+Up|Alt\+Down)\b")
_SAVE = {"session": "app.session.toggleSort", "thinking": "app.thinking.save"}
_ONCE = {"thinking": "app.thinking.useOnce"}


def picker_hint(template: str, scope: str = "") -> str:
    """Substitute only keys in a Py-owned picker label, once even when keys swap."""
    keys = {
        **_PICKER_HINTS,
        "Ctrl+S": _SAVE.get(scope, "app.models.save"),
        "Ctrl+G": _ONCE.get(scope, "app.models.useOnce"),
    }
    return _PICKER_KEYS.sub(lambda match: shortcut(keys[match[0]]), template)


_HOTKEY_SECTIONS = (
    (
        "App",
        (
            (INTERRUPT, "Interrupt the running turn"),
            ("app.clear", "Clear the editor (twice quickly to quit)"),
            ("app.suspend", "Suspend to shell (fg to resume)"),
            ("app.exit", "Quit when the editor is empty"),
            ("app.thinking.cycle", "Cycle thinking level"),
            ("F1", "Open command palette"),
            ("app.model.select", "Open model picker"),
            (
                "app.model.cycleForward app.model.cycleBackward",
                "Cycle scoped models forward / backward",
            ),
            ("app.tools.expand", "Expand or collapse tool output"),
            ("app.thinking.toggle", "Show or hide thinking blocks"),
            ("app.session.new", "Start a new session"),
            ("app.session.tree", "Open session tree"),
            ("app.session.fork", "Fork the session"),
            ("app.session.resume", "Resume a session"),
            ("tui.altScreen.search", "Search the transcript"),
            ("tui.altScreen.searchNext", "Next search match"),
            ("tui.altScreen.searchPrevious", "Previous search match"),
            ("tui.altScreen.searchClose", "Close transcript search"),
            ("tui.altScreen.pageUp tui.altScreen.pageDown", "Scroll the transcript"),
            ("tui.altScreen.lineUp tui.altScreen.lineDown", "Scroll by one line"),
            ("tui.altScreen.halfPageUp tui.altScreen.halfPageDown", "Scroll by half a page"),
            (
                "tui.altScreen.previousPrompt tui.altScreen.nextPrompt",
                "Jump to previous / next user message",
            ),
            ("tui.altScreen.top tui.altScreen.bottom", "Jump to top / latest"),
        ),
    ),
    (
        "Editor",
        (
            (SUBMIT, "Send or steer the running turn"),
            (DEQUEUE, "Edit queued messages"),
            (FOLLOW, "Queue a follow-up after the turn"),
            (CLEAR_ONCE, "Clear pending one-prompt model/effort"),
            (NEWLINE, "Insert newline"),
            (
                "tui.editor.cursorUp tui.editor.cursorDown",
                "Move vertically or browse history at a boundary",
            ),
            ("tui.editor.historyPrevious tui.editor.historyNext", "Previous / next prompt"),
            ("tui.editor.cursorLeft tui.editor.cursorRight", "Move left / right"),
            ("tui.editor.cursorWordLeft", "Previous word"),
            ("tui.editor.cursorWordRight", "Next word"),
            ("tui.editor.cursorLineStart tui.editor.cursorLineEnd", "Go to line start / end"),
            ("tui.editor.pageUp tui.editor.pageDown", "Page through the draft"),
            ("tui.editor.deleteCharBackward tui.editor.deleteCharForward", "Delete left / right"),
            ("tui.editor.deleteWordBackward", "Delete previous word"),
            ("tui.editor.deleteWordForward", "Delete next word"),
            (
                "tui.editor.deleteToLineStart tui.editor.deleteToLineEnd",
                "Delete to line start / end",
            ),
            ("tui.editor.jumpForward", "Jump to next typed character"),
            ("tui.editor.jumpBackward", "Jump to previous typed character"),
            ("tui.editor.yank", "Yank latest word or line deletion"),
            ("tui.editor.yankPop", "Cycle deletions after yank"),
            ("tui.editor.undo", "Undo an edit"),
            (COMPLETE, "Complete slash command or @file"),
            ("tui.input.copy", "Copy selection"),
            ("app.clipboard.pasteImage", "Paste text (twice to expand a collapsed paste)"),
            (EDITOR, "Edit the draft in $EDITOR"),
            ("app.message.copy", "Copy the last reply (no selection)"),
            ("!command", "Run a shell command yourself"),
            ("@path", "Attach a file"),
        ),
    ),
    (
        "Model & Thinking Modals",
        (
            ("tui.select.up tui.select.down", "Navigate choices"),
            ("tui.select.pageUp tui.select.pageDown", "Page through choices"),
            ("tui.select.confirm", "Confirm selection"),
            ("tui.select.cancel", "Close modal"),
            ("app.models.save", "Save default model or scoped cycle"),
            ("app.thinking.save", "Save default thinking level"),
            ("app.models.useOnce", "Use highlighted model for one prompt"),
            ("app.thinking.useOnce", "Use highlighted thinking level for one prompt"),
            ("Tab", "Toggle Scoped-only vs All models"),
        ),
    ),
    (
        "Scoped Models Modal",
        (
            ("app.models.enableAll app.models.clearAll", "Enable all / clear all visible models"),
            ("app.models.toggleProvider", "Toggle all models for highlighted provider"),
            ("app.models.reorderUp app.models.reorderDown", "Reorder enabled model in cycle"),
        ),
    ),
    (
        "Session Tree",
        (
            ("app.tree.foldOrUp", "Fold or jump to previous branch"),
            ("app.tree.unfoldOrDown", "Unfold or jump to next branch"),
            ("app.tree.editLabel", "Rename session"),
            ("app.tree.toggleLabelTimestamp", "Toggle last run time on named sessions"),
            ("app.tree.filter.default", "Reset filter"),
            ("app.tree.filter.noTools", "Hide tools (sessions unchanged)"),
            ("app.tree.filter.userOnly", "Sessions with prompts"),
            ("app.tree.filter.labeledOnly", "Named sessions"),
            ("app.tree.filter.all", "All sessions"),
            ("app.tree.filter.cycleForward", "Next filter"),
            ("app.tree.filter.cycleBackward", "Previous filter"),
        ),
    ),
    (
        "Session Picker",
        (
            ("app.session.togglePath", "Toggle runtime workspace"),
            ("app.session.deleteNoninvasive", "Delete only with empty search"),
            ("app.session.rename", "Inline rename highlighted session"),
            ("app.session.delete", "Delete highlighted session (inactive only)"),
            ("app.session.toggleSort", "Cycle sort order (recent / runs / name)"),
            ("app.session.toggleNamedFilter", "Toggle named-only filter"),
        ),
    ),
    (
        "Diff Review",
        (
            ("F1", "Review captured, unstaged, or staged diff (/diff review)"),
            ("tui.select.confirm", "Add or edit a note on the highlighted line or hunk"),
            ("x", "Remove the note on the highlighted target"),
            ("f b", "Jump to next / previous file"),
            ("n p", "Jump to next / previous hunk"),
            ("Tab", "Switch between Patch and Saved Notes views"),
            ("r", "Refresh the diff and reconcile saved notes"),
            ("d", "Discard review notes (with confirmation)"),
            ("tui.select.cancel", "Insert saved notes into the composer, or close"),
        ),
    ),
)


_UNBOUND_HINTS = {
    "app.suspend": '  Unbound (optional)       Suspend: "app.suspend" = "f8" under [keybindings]'
    " (requires shell job control)",
    "tui.editor.yank": '  Unbound                  Yank: set "tui.editor.yank" = "f9"'
    " in [keybindings]",
}


def format_hotkeys_reference(keys: Keybindings = DEFAULTS) -> str:
    """Show all active shortcuts and any disabled defaults."""
    lines = ["Py Keyboard Shortcuts"]
    for title, bindings in _HOTKEY_SECTIONS:
        lines.extend(("", title))
        for actions, desc in bindings:
            if actions in _UNBOUND_HINTS and not keys[actions]:
                lines.append(_UNBOUND_HINTS[actions])
                continue
            names = actions.split()
            if all(name in DEFAULTS and not DEFAULTS[name] and not keys[name] for name in names):
                continue
            shortcut_text = " / ".join(
                label(keys, name) if name in keys else name for name in names
            )
            lines.append(f"  {shortcut_text:<24} {desc}")
    return "\n".join(lines)
