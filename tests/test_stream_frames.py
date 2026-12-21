"""Streamed assistant text reaches the Markdown widget once per frame, and every delta arrives."""

from pathlib import Path
from time import monotonic

import pytest
from pydantic_ai.models.test import TestModel as LocalModel
from textual.widgets import Label, Markdown, Static
from textual.widgets.markdown import MarkdownBlock

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.indicators import WorkingIndicator
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.interfaces.tui.tools.split_cards import CodeModeCard, NestedCard
from py_agent.interfaces.tui.transcript.lifecycle import TranscriptScroll
from py_agent.interfaces.tui.transcript.markdown_view import PyMarkdown, PyMarkdownFence
from py_agent.interfaces.tui.transcript.thinking_view import ThinkingBlock
from py_agent.interfaces.tui.transcript.widgets import (
    STREAM_FRAME_SECONDS,
    AssistantMessageView,
    UserMessageCard,
)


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
async def test_a_delta_inside_a_frame_waits_and_finish_writes_it_at_once(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        reply = AssistantMessageView()
        await app.query_one("#transcript").mount(reply)
        markdown = reply.query_one(PyMarkdown)
        reply._next_frame = monotonic() + 60
        await reply.append_delta("held for the frame")
        await pilot.pause()
        assert reply._flush_timer is not None
        assert markdown.source == ""
        await reply.finish()
        assert reply._flush_timer is None
        assert markdown.source == "held for the frame"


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
        full = PyMarkdown()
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


@pytest.mark.tui
async def test_same_height_markdown_and_fence_updates_skip_layout_and_rehighlight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        view = PyMarkdown()
        await app.query_one("#transcript").mount(view)
        await view.append("hello")
        await pilot.pause()

        para = view.children[0]
        layouts: list[bool] = []
        orig_refresh = para.refresh

        def spy_refresh(*regions, **flags):
            layouts.append(flags.get("layout", False))
            return orig_refresh(*regions, **flags)

        para.refresh = spy_refresh
        await view.append(" world")
        await pilot.pause()
        assert layouts == [False]
        assert str(para.render()) == "hello world"

        layouts.clear()
        await view.append(" " + ("wrap " * 25))
        await pilot.pause()
        assert any(layouts)

        await view.append("\n\n```python\nx = 1")
        await pilot.pause()
        fence = view.query_one(PyMarkdownFence)
        code_label = fence.query_one("#code-content", Label)
        code_layouts: list[bool] = []
        orig_label_refresh = code_label.refresh

        def spy_label(*regions, **flags):
            code_layouts.append(flags.get("layout", False))
            return orig_label_refresh(*regions, **flags)

        code_label.refresh = spy_label
        await view.append(" + 2")
        await pilot.pause()
        assert code_layouts == [False]
        assert "x = 1 + 2" in str(code_label.render())

        highlight_calls = 0
        orig_highlight = PyMarkdownFence.highlight

        def spy_highlight(code: str, language: str, *args: bool, **kwargs: bool):
            nonlocal highlight_calls
            highlight_calls += 1
            return orig_highlight(code, language, *args, **kwargs)

        monkeypatch.setattr(fence, "highlight", spy_highlight)
        fence.notify_style_update()
        assert highlight_calls == 0
        app.theme = "textual-light"
        await pilot.pause()
        assert highlight_calls >= 1


@pytest.mark.tui
async def test_streaming_table_reuses_trailing_row_cells_and_matches_full_render(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        streamed = PyMarkdown()
        full = Markdown()
        await app.query_one("#transcript").mount(streamed, full)
        chunks = [
            "| Col A | Col B |\n| --- | --- |\n| r1a | r1b |\n| r2a | ",
            "r2b",
            " |\n| r3a | r3b |",
        ]
        await streamed.append(chunks[0])
        await pilot.pause()
        row2_cells = list(streamed.query(".cell.row2"))
        assert len(row2_cells) == 2

        await streamed.append(chunks[1])
        await pilot.pause()
        assert list(streamed.query(".cell.row2")) == row2_cells

        await streamed.append(chunks[2])
        await full.update("".join(chunks))
        await pilot.pause()
        assert _rendered(streamed) == _rendered(full)


@pytest.mark.tui
async def test_thinking_block_batches_deltas_and_skips_hidden_updates(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        transcript = app.query_one("#transcript")
        hidden = ThinkingBlock(hidden=True)
        visible = ThinkingBlock(hidden=False)
        await transcript.mount(hidden, visible)
        await pilot.pause()

        hidden_updates = 0
        orig_hidden_update = hidden.update

        def spy_hidden(content="", *, layout=True):
            nonlocal hidden_updates
            hidden_updates += 1
            return orig_hidden_update(content, layout=layout)

        hidden.update = spy_hidden
        for piece in ("first ", "second ", "third"):
            hidden.append_delta(piece)
        assert hidden_updates == 0
        hidden.finish()
        assert hidden_updates == 1
        assert "Thought" in str(hidden.render())
        hidden.set_hidden(hidden=False)
        assert str(hidden.render()) == "first second third"

        visible.append_delta("alpha ")
        visible.append_delta("beta")
        assert visible._flush_timer is not None
        await pilot.pause(STREAM_FRAME_SECONDS * 3)
        assert str(visible.render()) == "alpha beta"
        visible.append_delta(" gamma")
        visible.finish()
        assert str(visible.render()) == "alpha beta gamma"


@pytest.mark.tui
async def test_tool_card_elapsed_ticks_and_compact_nested_read_skip_layout(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        transcript = app.query_one("#transcript")
        card = ToolCallCard("shell", "call-1")
        group = CodeModeCard("code-1", expanded=False, renderers={})
        await transcript.mount(card, group)
        await pilot.pause()

        footer_layouts: list[bool] = []
        orig_footer_refresh = card._footer_view.refresh

        def spy_footer(*regions, **flags):
            footer_layouts.append(flags.get("layout", False))
            return orig_footer_refresh(*regions, **flags)

        card._footer_view.refresh = spy_footer
        card._tick_elapsed()
        assert footer_layouts == [False]
        card.set_result("ok")

        payload = {
            "parentCallId": "code-1",
            "toolCallId": "nc-1",
            "order": 0,
            "toolName": "read_file",
            "summary": "read_file(path='a.py')",
            "status": "finished",
            "cardArgs": {"path": "a.py"},
            "cardOutput": "line 1\nline 2\n",
        }
        group.record_nested_activity(payload["summary"], "finished", payload)
        await pilot.pause()
        nested = group.query_one(NestedCard)
        assert nested._result_view.display is False
        group.set_expanded(expanded=True)
        await pilot.pause()
        assert nested._result_view.display is True


@pytest.mark.tui
async def test_streaming_layout_stays_visible_only_and_preserves_scroll_and_resize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one("#transcript", TranscriptScroll)
        first = UserMessageCard("first prompt")
        await transcript.mount(first)
        for idx in range(18):
            await transcript.mount(Static(f"history line {idx}\n" * 3, markup=False))
        reply = AssistantMessageView()
        await transcript.mount(reply)
        await pilot.pause()
        assert transcript.max_scroll_y > 10
        assert transcript.scroll_y >= transcript.max_scroll_y - 0.5

        full_reflows = 0
        orig_arrange = app.screen._compositor._arrange_root

        def spy_arrange(root, size, *args, **kwargs):
            nonlocal full_reflows
            visible_only = args[0] if args else kwargs.get("visible_only", True)
            if not visible_only:
                full_reflows += 1
            return orig_arrange(root, size, *args, **kwargs)

        monkeypatch.setattr(app.screen._compositor, "_arrange_root", spy_arrange)
        for step in range(4):
            await reply.append_delta(f"Line {step} streamed text.\n\n")
            await pilot.pause(STREAM_FRAME_SECONDS * 2)
        await reply.finish()
        await pilot.pause()
        assert full_reflows == 0
        assert transcript.scroll_y >= transcript.max_scroll_y - 0.5

        assert first.virtual_region.y >= 0
        assert full_reflows >= 1
        before_resize = full_reflows
        await pilot.resize_terminal(60, 20)
        await pilot.pause()
        assert full_reflows > before_resize
        assert transcript.scroll_y >= transcript.max_scroll_y - 0.5


def test_thinking_text_arriving_before_mount_is_visible():
    thinking = ThinkingBlock()
    thinking.append_delta("First words")
    assert str(thinking.render()) == "First words"


@pytest.mark.tui
async def test_table_rebuilds_on_incompatible_blocks_and_missing_cells(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 32)) as pilot:
        view = PyMarkdown()
        await app.query_one("#transcript").mount(view)
        header = "| A | B |\n| --- | --- |\n"
        body = header + "| old | values |\n"
        await view.append(header)
        await view.append("| old | values |\n")
        await pilot.pause()
        assert len(view.query(".cell.row1")) == 2
        for replacement in (body.replace("A", "New"), "| One |\n| --- |\n| data |", body):
            incoming = view._build_from_source(replacement)[0]
            await view.query_one(MarkdownBlock)._update_from_block(incoming)
            await pilot.pause()
            assert view.children[0] is incoming
        await view.query_one(".cell.row1").remove()
        incoming = view._build_from_source(body)[0]
        await view.query_one(MarkdownBlock)._update_from_block(incoming)
        await pilot.pause()
        assert len(view.query(".cell.row1")) == 2
        await view.update("```python\nx = 1\n```")
        await view.query_one(PyMarkdownFence)._update_from_block(
            view._build_from_source("plain")[0]
        )
        await pilot.pause()
        assert not view.query(PyMarkdownFence)


@pytest.mark.tui
async def test_offscreen_lookup_cannot_leave_a_stale_spinner_row(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        indicator = app.query_one(WorkingIndicator)
        indicator.start("Responding")
        await pilot.pause()
        compositor = app.screen._compositor
        region = indicator.region
        assert region.height == 1
        indicator.stop()
        assert indicator not in compositor.full_map
        result = compositor.reflow(app.screen, app.screen.size)
        assert indicator in result.hidden
        assert any(dirty.overlaps(region) for dirty in compositor._dirty_regions)
