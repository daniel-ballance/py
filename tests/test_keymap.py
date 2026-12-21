"""Remap existing Py actions in the editor and independent modal contexts."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_ai.models.test import TestModel as LocalModel
from textual.widgets import OptionList, Static, TextArea

from py_agent.config import PySettings
from py_agent.config.keybindings import (
    DEFAULTS,
    EDITOR_KEYS,
    MODEL_KEYS,
    SELECTION_KEYS,
    SESSION_KEYS,
    THINKING_KEYS,
    TREE_KEYS,
)
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.indicators import JumpToEndBar, render_unified_diff
from py_agent.interfaces.tui.chrome.panels import DiffNotice, PanelDetail
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.keys.hotkeys import format_hotkeys_reference
from py_agent.interfaces.tui.keys.key_dispatch import _QUEUE_EDIT_KEYS, _scope, _translate
from py_agent.interfaces.tui.modals.model_modal import (
    ModelPickerModal,
    ScopedModelsModal,
    ThinkingPickerModal,
)
from py_agent.interfaces.tui.modals.queue_modal import QueueModal
from py_agent.interfaces.tui.modals.session_modal import SessionPickerModal
from py_agent.interfaces.tui.modals.tree_modal import SessionTreeModal
from py_agent.interfaces.tui.tools.code_output import numbered_diff
from py_agent.protocol import ModelCatalogEntry, PanelView, SessionSummary


def _configured(tmp_path, keys):
    settings = PySettings.model_validate(
        {"workspace": tmp_path, "enabled_plugins": (), "keybindings": keys}
    )
    return PyApp(LocalRuntime(settings, model=LocalModel()), settings)


def test_all_action_names_and_conflicts():
    for scope in [EDITOR_KEYS, SELECTION_KEYS, MODEL_KEYS, SESSION_KEYS, THINKING_KEYS]:
        for name, defaults in scope.items():
            settings = PySettings.model_validate({"keybindings": {name: "f12"}})
            assert _translate(settings.keybindings, scope, "f12") == (
                defaults[0] if defaults else name
            )
            assert "F12" in format_hotkeys_reference(settings.keybindings)
    assert len(DEFAULTS) == sum(
        map(len, (TREE_KEYS, EDITOR_KEYS, SELECTION_KEYS, MODEL_KEYS, SESSION_KEYS, THINKING_KEYS))
    )
    for keys in (
        {"tui.select.confirm": []},
        {"tui.select.down": "ctrl+s"},
        {"tui.select.up": "tab"},
        {"app.models.save": "ctrl+f"},
        {"app.model.select": "ctrl+o"},
        {"app.session.toggleSort": "ctrl+d"},
        {"app.tools.expand": "f1"},
    ):
        with pytest.raises(ValidationError):
            PySettings.model_validate({"keybindings": keys})


@pytest.mark.tui
async def test_editor_remaps_and_history(tmp_path: Path):
    app = _configured(
        tmp_path,
        {
            "tui.editor.cursorLineStart": "f2",
            "tui.editor.deleteCharForward": "f3",
            "tui.editor.historyPrevious": "f4",
            "tui.editor.historyNext": "f5",
            "tui.editor.pageUp": "f6",
            "tui.editor.pageDown": "f7",
            "tui.altScreen.lineUp": "f8",
            "tui.altScreen.lineDown": "f9",
            "tui.input.copy": "f10",
            "app.message.copy": "alt+q",
            "app.clear": "f11",
            "app.exit": "f12",
            "tui.altScreen.bottom": "alt+end",
            "tui.editor.undo": "ctrl+-",
        },
    )
    async with app.run_test() as pilot:
        area = app.query_one(Composer)
        area.load_text("/hotkeys")
        await pilot.press("enter")
        area.load_text("draft\nnext line")
        area.move_cursor((1, 4))
        await pilot.press("f4")
        assert area.text == "/hotkeys"
        await pilot.press("f5")
        assert area.text == "draft\nnext line"
        await pilot.press("f6", "f7", "f8", "f9")
        assert "alt+end" in str(app.query_one(JumpToEndBar).render())
        area.load_text("food")
        area.move_cursor((0, 4))
        await pilot.press("ctrl+a", "delete")
        assert area.cursor_location == (0, 4)
        await pilot.press("f2", "f3", "f10", "f12")
        assert area.text == "ood"
        area.action_select_all()
        await pilot.press("f10")
        assert app.clipboard == "ood"
        await pilot.press("alt+q")
        assert area.selected_text == "ood"
        await pilot.press("ctrl+x")
        assert not area.text
        area.load_text("reset")
        await pilot.press("f11")
        assert not area.text
        await pilot.press("f12")


async def _assert_queue_modal_scopes(app: PyApp, pilot) -> None:
    app._state.enqueue_prompt("alpha", "alpha")
    app._state.enqueue_prompt("beta", "beta")
    app.push_screen(
        QueueModal(
            app._state,
            refresh_status=app._refresh_status,
            append_notice=app._append_notice,
        )
    )
    await pilot.pause()
    assert _scope(app.screen) == SELECTION_KEYS
    await pilot.press("f8", "f11")
    await pilot.pause()
    assert _scope(app.screen) == _QUEUE_EDIT_KEYS
    assert "F5 newline" in str(app.screen.query_one("#queue-hint", Static).content)
    editor = app.screen.query_one("#queue-editor", TextArea)
    await pilot.press("f5", "f9")
    editor.insert("line2")
    assert editor.text == "beta\nline2"
    await pilot.press("f10", "f10")
    await pilot.pause()
    assert not isinstance(app.screen, QueueModal)
    app._state.queued_prompts.clear()


@pytest.mark.tui
async def test_modal_and_editor_scopes(tmp_path: Path, monkeypatch):
    keys = {
        "app.model.select": "f2",
        "app.session.resume": "f3",
        "app.session.tree": "f4",
        "app.models.save": "f2",
        "app.thinking.save": "f2",
        "app.session.toggleSort": "f2",
        "app.models.clearAll": "f3",
        "app.models.enableAll": "f4",
        "app.models.toggleProvider": "f5",
        "app.models.reorderUp": "f6",
        "app.models.reorderDown": "f7",
        "tui.select.down": "f8",
        "tui.select.up": "f9",
        "tui.select.cancel": "f10",
        "tui.select.confirm": "f11",
        "tui.input.newLine": "f5",
        "app.session.rename": "f6",
    }
    app = _configured(tmp_path, keys)
    models = [
        ModelCatalogEntry(spec="test:" + n, provider="test", model_id=n) for n in ("one", "two")
    ]
    async with app.run_test(size=(120, 40)) as pilot:

        async def catalog():
            return models

        async def sessions():
            return [SessionSummary(thread_id="saved", run_count=2, preview="Selected")]

        monkeypatch.setattr(app.runtime.catalog, "list_models", catalog)
        monkeypatch.setattr(app.runtime, "list_sessions", sessions)
        await pilot.press("ctrl+l")
        assert not isinstance(app.screen, ModelPickerModal)
        await pilot.press("f2")
        assert isinstance(app.screen, ModelPickerModal)
        assert "F2 save" in str(app.screen.query_one(".modal-hint", Static).content)
        await pilot.press("f8")
        assert app.screen.query_one(OptionList).highlighted == 1
        await pilot.press("f9", "escape")
        assert app.screen.query_one(OptionList).highlighted == 0
        await pilot.press("f10")
        await pilot.press("f3")
        assert isinstance(app.screen, SessionPickerModal)
        assert "F6 rename" in str(app.screen.query_one(".modal-hint", Static).content)
        await pilot.press("f2")
        assert "sort: runs" in str(app.screen.query_one("#session-title", Static).content)
        await pilot.press("f10", "f4")
        assert isinstance(app.screen, SessionTreeModal)
        assert "F11 switch" in str(app.screen.query_one(".tree-title", Static).content)
        await pilot.press("f10")
        answers = []
        app.push_screen(ThinkingPickerModal(["low", "high"], "low", model="test"), answers.append)
        await pilot.pause()
        await pilot.press("f8", "f2")
        assert answers[-1].level == "high"
        assert answers[-1].save_default
        app.push_screen(ScopedModelsModal(models, []), answers.append)
        await pilot.pause()
        await pilot.press("f4", "f3", "f5", "f8", "f6", "f7", "f6", "f2")
        assert answers[-1] == ["test:two", "test:one"]
        await _assert_queue_modal_scopes(app, pilot)
        area = app.query_one(Composer)
        await pilot.press("slash", "h", "o", "t", "k", "e", "y", "s", "f11")
        assert not area.text


@pytest.mark.tui
async def test_remapped_tool_and_panel_hints(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PY_HOME", str(tmp_path))
    app = _configured(
        tmp_path,
        {"app.tools.expand": "f2", "app.model.cycleForward": "f3", "tui.select.cancel": "f4"},
    )
    async with app.run_test() as pilot:
        assert _scope(app.screen) == EDITOR_KEYS
        view = PanelView(notice="Diff\n2 lines", detail="-old\n+new")
        assert "F2 toggles all" in str(DiffNotice(view).render())
        assert "f2 to expand" in render_unified_diff("old", "new", max_lines=1)[0].plain
        diff = "--- a\n+++ b\n@@ -1 +1 @@\n" + "+new\n" * 30
        assert "f2" in numbered_diff(diff, expanded=False).plain
        app._modals._on_scoped_saved(["test:local"])
        await pilot.pause()
        app.push_screen(PanelDetail("diff", view.detail))
        await pilot.pause()
        assert "F4 to close" in str(app.screen.query_one(".modal-title", Static).content)
        await pilot.press("f4")
        assert not isinstance(app.screen, PanelDetail)
