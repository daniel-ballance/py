"""Streamed assistant text reaches the Markdown widget once per frame, and every delta arrives."""

from pathlib import Path

import pytest
from pydantic_ai.models.test import TestModel as LocalModel
from textual.widgets import Label, Markdown, Static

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
        await reply.append_delta("")
        assert reply._flush_timer is None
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


@pytest.mark.tui
async def test_incremental_markdown_keeps_rows_and_matches_full_render(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        streamed = PyMarkdown()
        full = Markdown()
        await app.query_one("#transcript").mount(streamed, full)
        for prefix, delta, reuse in (
            ("- one\n- two", " more\n- three", True),
            ("1. one\n2. two", " more\n3. three", True),
            ("> quote", " end\n> next", True),
            ("9. nine", "\n10. ten", False),
            ("-", " first", False),
            ("- one", "\n  - nested", False),
            ("- one\n  - nested", " more", False),
            ("> quote", "\n>\n> second paragraph", True),
            ("- one", "\n\n  another paragraph", False),
        ):
            await streamed.update("")
            await streamed.append(prefix)
            await full.update(prefix + delta)
            await pilot.pause()
            row = streamed.children[0].children[0]
            await streamed.append(delta)
            await pilot.pause()
            assert (streamed.children[0].children[0] is row) == reuse
            assert _rendered(streamed) == _rendered(full)


def _rendered(markdown: Markdown) -> list[tuple[str, int, int]]:
    return [
        (str(w.render()), w.size.width, w.size.height)
        for w in markdown.query("*")
        if not w.children
    ]


@pytest.mark.tui
async def test_streamed_fence_updates_language_and_code(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        view = PyMarkdown()
        await app.query_one("#transcript").mount(view)
        await view.append("```py")
        await view.append("thon\nprint(1)\n```")
        await pilot.pause()
        header = view.query_one("#code-lang", Static)
        assert header.display
        assert str(header.render()) == "python"
        assert "print(1)" in str(view.query_one("#code-content", Label).render())
