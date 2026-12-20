"""Pilot coverage for compact composer and model picker layouts."""

from pathlib import Path

import pytest
from pydantic_ai.models.test import TestModel as LocalModel
from textual.widgets import OptionList

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.composer import Composer
from py_agent.interfaces.tui.model_modal import ModelPickerModal
from py_agent.protocol import ModelCatalogEntry


@pytest.mark.parametrize("remap", [False, True])
async def test_narrow_layout(tmp_path: Path, *, remap: bool):
    keys = {"tui.input.submit": "f2"} if remap else {}
    settings = PySettings.model_validate(
        {"workspace": tmp_path, "enabled_plugins": (), "keybindings": keys}
    )
    app = PyApp(LocalRuntime(settings, model=LocalModel()), settings)
    sizes = [(60, 18), (90, 30), (120, 40)]
    async with app.run_test(size=sizes[0]) as pilot:
        composer = app.query_one(Composer)
        for size in sizes:
            await pilot.resize_terminal(*size)
            await pilot.pause()
            expected = "Ask Py" + ("  ·  F2 send" if remap else "")
            expected += "  ·  Shift+Enter newline  / commands"
            if not remap or size != sizes[0]:
                expected += "  @ files"
            assert str(composer.placeholder) == composer.render_line(0).text == expected
        name = "very-long-model-" * 6
        model = ModelCatalogEntry(
            spec=f"anthropic:{name}",
            provider="anthropic",
            model_id=name,
            reasoning_levels=["low", "high"],
            context_window=200_000,
        )
        modal = ModelPickerModal([model], model.spec)
        app.push_screen(modal)
        await pilot.pause()
        options = modal.query_one(OptionList)
        for size in sizes:
            await pilot.resize_terminal(*size)
            await pilot.pause()
            row = str(options.options[0].prompt)
            assert row.startswith("▸ very-long-")
            assert "[anthropic]" in row
            assert "…" in row
            assert row.endswith("200k think")
            assert options.virtual_size.height == 1
