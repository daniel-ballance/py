"""Exercise tree-specific shortcuts through Textual's key router."""

from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from textual.widgets import Input, Static, Tree

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp, SessionTreeModal
from py_agent.interfaces.tui.keys.hotkeys import format_hotkeys_reference
from py_agent.protocol import SessionSummary

_DEFAULT = {
    "app.tree.foldOrUp": "ctrl+left",
    "app.tree.unfoldOrDown": "ctrl+right",
    "app.tree.editLabel": "shift+l",
    "app.tree.toggleLabelTimestamp": "shift+t",
    "app.tree.filter.default": "ctrl+d",
    "app.tree.filter.noTools": "ctrl+t",
    "app.tree.filter.userOnly": "ctrl+u",
    "app.tree.filter.labeledOnly": "ctrl+l",
    "app.tree.filter.all": "ctrl+a",
    "app.tree.filter.cycleForward": "ctrl+o",
    "app.tree.filter.cycleBackward": "ctrl+shift+o",
}


def test_tree_conflicts():
    with pytest.raises(ValidationError, match="already assigned"):
        PySettings.model_validate({"keybindings": {"app.tree.editLabel": "enter"}})


@pytest.mark.tui
@pytest.mark.parametrize("remap", [False, True], ids=["default", "custom"])
async def test_tree_shortcuts(tmp_path: Path, remap):
    keys = {name: f"f{i}" for i, name in enumerate(_DEFAULT, 2)} if remap else _DEFAULT
    settings = PySettings.model_validate(
        {"workspace": tmp_path, "enabled_plugins": (), "keybindings": keys if remap else {}}
    )
    app = PyApp(LocalRuntime(settings, model="test"), settings)
    for key in keys.values():
        assert key.title() in format_hotkeys_reference(settings.keybindings)
    root = SessionSummary(thread_id="root", run_count=1, preview="question")
    branch = SessionSummary(thread_id="branch", parent_thread_id="root", run_count=1)
    leaf = SessionSummary(
        thread_id="leaf",
        parent_thread_id="branch",
        run_count=1,
        preview="prompt",
        last_started_at=datetime(2020, 1, 1, 12, 34).astimezone(),
    )
    sibling = SessionSummary(thread_id="other", parent_thread_id="root", run_count=1)

    async def rename(thread_id: str, name: str) -> SessionSummary:
        assert thread_id == "leaf"
        return leaf.model_copy(update={"label": name})

    async with app.run_test() as pilot:
        modal = SessionTreeModal([root, branch, leaf, sibling], "root", rename)
        app.push_screen(modal)
        await pilot.pause()
        tree = modal.query_one(Tree)
        status = modal.query_one("#tree-filter", Static)
        assert keys["app.tree.editLabel"].title() in str(status.content)
        left, right, edit, stamp, reset, tools, users, named, show, forward, back = keys.values()
        await _navigate(pilot, modal, left, right, remap)
        await pilot.press(right, edit)
        assert isinstance(app.focused, Input)
        await pilot.press("escape", edit, "T", "o", "p", "enter")
        assert tree.cursor_node is not None
        assert "Top" in str(tree.cursor_node.label)
        await pilot.press(stamp)
        assert "12:34" in str(tree.cursor_node.label)
        await pilot.press(stamp)
        assert "12:34" not in str(tree.cursor_node.label)
        for key, mode in [
            (tools, "noTools"),
            (tools, "default"),
            (forward, "userOnly"),
            (back, "default"),
            (back, "labeledOnly"),
            (users, "userOnly"),
            (named, "labeledOnly"),
            (show, "all"),
            (reset, "default"),
        ]:
            await pilot.press(key)
            assert f"Filter: {mode}" in str(status.content)
            assert ("same as default in Py" in str(status.content)) == (mode in {"noTools", "all"})
            assert tree.cursor_node is not None
            assert tree.cursor_node.parent is not None
            assert tree.cursor_node.data == "leaf"
            if mode == "userOnly":
                assert tree.cursor_node.parent.data == "root"
            elif mode == "labeledOnly":
                assert tree.cursor_node.parent is tree.root
            else:
                assert tree.cursor_node.parent.data == "branch"
        await pilot.press("escape")
        assert app.screen is not modal


@pytest.mark.tui
async def test_tree_duplicate_views(tmp_path: Path):
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    app = PyApp(LocalRuntime(settings, model="test"), settings)
    row = SessionSummary(thread_id="only", run_count=1, preview="prompt")
    async with app.run_test() as pilot:
        modal = SessionTreeModal([row], "only")
        app.push_screen(modal)
        await pilot.pause()
        status = modal.query_one("#tree-filter", Static)
        for key in ("ctrl+o", "ctrl+shift+o"):
            await pilot.press("ctrl+t", key)
            assert "Filter: labeledOnly" in str(status.content)
            await pilot.press(key)
            assert "Filter: default" in str(status.content)
            await pilot.press("ctrl+u", key)
            assert "Filter: labeledOnly" in str(status.content)
            await pilot.press("ctrl+d")


async def _navigate(pilot, modal, left, right, remap):
    tree = modal.query_one(Tree)
    first = tree.root.children[0]
    await pilot.press(left)
    assert not first.is_expanded
    await pilot.press(right)
    assert first.is_expanded
    if not remap:
        await pilot.press("alt+left")
        assert not first.is_expanded
        await pilot.press("alt+right")
        assert first.is_expanded
    else:
        await pilot.press("ctrl+left", "L")
        assert first.is_expanded
        assert not modal.editing
    await pilot.press(right)
    assert tree.cursor_node.data == "branch"
    await pilot.press(right)
    assert tree.cursor_node.data == "leaf"
    await pilot.press(left)
    assert tree.cursor_node.data == "branch"
