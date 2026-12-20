"""Streamed assistant text reaches the Markdown widget once per frame, and every delta arrives."""

from pathlib import Path

import pytest
from pydantic_ai.models.test import TestModel as LocalModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.indicators import WorkingIndicator
from py_agent.interfaces.tui.markdown_view import PyMarkdown
from py_agent.interfaces.tui.widgets import STREAM_FRAME_SECONDS, AssistantMessageView


def _app(tmp_path: Path) -> PyApp:
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    return PyApp(LocalRuntime(settings, model=LocalModel()), settings)


@pytest.mark.tui
async def test_deltas_are_batched_per_frame(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        reply = AssistantMessageView()
        await app.query_one("#transcript").mount(reply)
        markdown = reply.query_one(PyMarkdown)
        for word in ("- one\n", "- two\n", "- three"):
            await reply.append_delta(word)
        assert markdown.source == ""
        await pilot.pause(STREAM_FRAME_SECONDS * 4)
        assert markdown.source == "- one\n- two\n- three"
        await reply.append_delta("\n\nDone.")
        await reply.finish()
        assert markdown.source.endswith("Done.")
        assert reply.full_text == markdown.source


@pytest.mark.tui
async def test_finish_writes_the_queued_frame_at_once(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)):
        reply = AssistantMessageView()
        await app.query_one("#transcript").mount(reply)
        await reply.append_delta("last words")
        await reply.finish()
        assert reply.query_one(PyMarkdown).source == "last words"


@pytest.mark.tui
async def test_spinner_ticks_repaint_without_layout(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        indicator = app.query_one(WorkingIndicator)
        indicator.start("Thinking")
        await pilot.pause()
        layouts = []
        original = indicator.refresh

        def refresh(*regions, **flags):
            layouts.append(flags.get("layout", False))
            return original(*regions, **flags)

        indicator.refresh = refresh
        indicator.set_phase("Working")
        assert layouts == [False]
        assert "Working" in str(indicator.render())
        indicator.stop()
