"""Pilot coverage for two-key jumps and kill ring editing."""

import pytest
from pydantic_ai.models.test import TestModel as LocalModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.composer import Composer
from py_agent.interfaces.tui.hotkeys import format_hotkeys_reference


def _app(tmp_path, **keys):
    settings = PySettings.model_validate(
        {
            "workspace": tmp_path,
            "enabled_plugins": (),
            "keybindings": {f"tui.editor.{name}": key for name, key in keys.items()},
        }
    )
    return PyApp(LocalRuntime(settings, model=LocalModel()), settings)


@pytest.mark.tui
async def test_editor_character_jumps(tmp_path):
    for keys, forward, backward in [
        ({}, "ctrl+]", "ctrl+alt+]"),
        ({}, "ctrl+right_square_bracket", "alt+ctrl+right_square_bracket"),
        ({"jumpForward": "f2", "jumpBackward": "f3"}, "f2", "f3"),
    ]:
        async with _app(tmp_path, **keys).run_test() as pilot:
            area = pilot.app.query_one(Composer)
            area.load_text("aab\nza")
            await pilot.press(forward, "a")
            assert area.cursor_location == (0, 1)
            await pilot.press(forward, "a", forward, "q")
            assert area.cursor_location == (1, 1)
            await pilot.press(backward, "a")
            assert area.cursor_location == (0, 1)
            await pilot.press(forward, backward, "x")
            assert area.text == "axab\nza"


@pytest.mark.tui
async def test_editor_yank_and_cycle(tmp_path):
    async with _app(tmp_path).run_test() as pilot:
        area = pilot.app.query_one(Composer)
        assert not area.keybindings["tui.editor.yank"]
        assert "Yank latest" not in format_hotkeys_reference(area.keybindings)
        await pilot.press("a", "ctrl+z", "ctrl+y", "alt+y")
        assert area.text == "a"
    for keys, pop in [({}, "alt+y"), ({"yankPop": "f8"}, "f8")]:
        async with _app(tmp_path, yank="f9", **keys).run_test() as pilot:
            area = pilot.app.query_one(Composer)
            area.read_only = True
            await pilot.press("f9")
            area.read_only = False
            area.load_text("one two\nthree")
            await pilot.press("ctrl+k", "ctrl+k", "end", "ctrl+w", "f9")
            assert area.text == "three"
            await pilot.press(pop)
            assert area.text == "one two\n"
            await pilot.press(pop, "left", "right", pop)
            assert area.text == "three"
            await pilot.press("home", "alt+d", "f9")
            assert area.text == "three"
            area.load_text("red blue")
            await pilot.press("end", "ctrl+w", "ctrl+u", "f9")
            assert area.text == "red blue"
