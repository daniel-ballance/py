"""Long sessions stay responsive: first token, frame pacing, scrolling, and resume order."""

import json
from pathlib import Path

import pytest
from ag_ui.core import (
    AssistantMessage,
    FunctionCall,
    MessagesSnapshotEvent,
    ReasoningMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from pydantic_ai.models.test import TestModel as LocalModel
from textual.events import Resize
from textual.pilot import Pilot
from textual.widget import Widget
from textual.widgets import Static

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.interfaces.tui.tools.split_cards import NestedCard
from py_agent.interfaces.tui.transcript import replay, widgets
from py_agent.interfaces.tui.transcript.lifecycle import TranscriptScroll, scroll_transcript
from py_agent.interfaces.tui.transcript.markdown_view import PyMarkdown
from py_agent.interfaces.tui.transcript.thinking_view import ThinkingBlock
from py_agent.interfaces.tui.transcript.widgets import (
    MAX_FRAME_SECONDS,
    STREAM_FRAME_SECONDS,
    AssistantMessageView,
    UserMessageCard,
)
from py_agent.plugins.tool_activity import CODE_GROUP, CodeCall, CodeGroup


def _app(tmp_path: Path) -> PyApp:
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    return PyApp(LocalRuntime(settings, model=LocalModel()), settings)


def _snapshot(turns: int) -> MessagesSnapshotEvent:
    messages: list[UserMessage | AssistantMessage | ToolMessage | ReasoningMessage] = []
    for turn in range(turns):
        call = ToolCall(
            id=f"call-{turn}",
            function=FunctionCall(name="shell", arguments=json.dumps({"command": f"ls {turn}"})),
        )
        messages.extend(
            (
                UserMessage(id=f"u{turn}", content=f"prompt {turn}"),
                AssistantMessage(id=f"a{turn}", content=f"answer {turn}", tool_calls=[call]),
                ToolMessage(id=f"t{turn}", tool_call_id=call.id, content=f"output {turn}"),
            )
        )
    return MessagesSnapshotEvent(messages=messages)


@pytest.mark.tui
async def test_first_delta_is_drawn_at_once_and_the_rest_wait_for_the_frame(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        reply = AssistantMessageView()
        await app.query_one("#transcript").mount(reply)
        markdown = reply.query_one(PyMarkdown)
        await reply.append_delta("Hello")
        await pilot.pause()
        assert markdown.source == "Hello"
        await reply.append_delta(" there")
        await reply.append_delta(" friend")
        assert markdown.source == "Hello"
        assert reply._flush_timer is not None or reply._drawing
        await pilot.pause(STREAM_FRAME_SECONDS * 4)
        assert markdown.source == "Hello there friend"
        await reply.finish()


@pytest.mark.tui
async def test_a_slow_frame_stretches_the_next_one_up_to_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)):
        reply = AssistantMessageView()
        await app.query_one("#transcript").mount(reply)
        now = 100.0
        monkeypatch.setattr(widgets, "monotonic", lambda: now)
        reply._drawn(now - 0.001)
        assert reply._next_frame == pytest.approx(now - 0.001 + STREAM_FRAME_SECONDS)
        reply._drawn(now - 0.2)
        assert reply._next_frame == pytest.approx(now + 0.2)
        reply._drawn(now - 30.0)
        assert reply._next_frame == pytest.approx(now - 30.0 + MAX_FRAME_SECONDS)
        await reply.append_delta("late text")
        assert reply._flush_timer is None
        await reply.finish()
        assert reply.query_one(PyMarkdown).source == "late text"


@pytest.mark.tui
async def test_a_frame_that_cannot_wait_for_its_paint_does_not_block_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        reply = AssistantMessageView()
        await app.query_one("#transcript").mount(reply)
        monkeypatch.setattr(reply, "call_after_refresh", lambda *_: False)
        await reply.append_delta("one")
        await pilot.pause()
        assert not reply._drawing
        await reply.append_delta(" two")
        await pilot.pause()
        assert reply.query_one(PyMarkdown).source == "one two"
        await reply.finish()


@pytest.mark.tui
async def test_finish_during_a_draw_keeps_every_delta_in_order(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        reply = AssistantMessageView()
        await app.query_one("#transcript").mount(reply)
        words = [f"word{index} " for index in range(40)]
        for word in words[:20]:
            await reply.append_delta(word)
        await reply._flush()
        for word in words[20:]:
            await reply.append_delta(word)
        await reply.finish()
        await pilot.pause(STREAM_FRAME_SECONDS * 3)
        assert reply.query_one(PyMarkdown).source == "".join(words)
        assert reply.full_text == "".join(words)


@pytest.mark.tui
async def test_settled_documents_hold_no_parser_and_still_accept_edits(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        transcript = app.query_one("#transcript")
        card = UserMessageCard("a **prompt**")
        reply = AssistantMessageView()
        await transcript.mount(card, reply)
        await pilot.pause()
        assert card._parsers.cache_info().currsize == 0
        markdown = reply.query_one(PyMarkdown)
        await reply.append_delta("- one\n")
        await pilot.pause()
        assert markdown._parsers.cache_info().currsize == 1
        await reply.finish()
        assert markdown._parsers.cache_info().currsize == 0
        await markdown.append("- two")
        await pilot.pause()
        assert markdown.source == "- one\n- two"


@pytest.mark.tui
async def test_scrolling_a_long_transcript_does_not_arrange_it_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one("#transcript", TranscriptScroll)
        await transcript.mount_all(
            [Static(f"history line {index}\n" * 3, markup=False) for index in range(40)]
        )
        await transcript.mount(PyMarkdown("```python\nprint(1)\n```"))
        await pilot.pause()
        transcript.scroll_end(animate=False)
        await pilot.pause()
        assert transcript.max_scroll_y > 40
        full_arranges = 0
        compositor = app.screen._compositor
        original = compositor._arrange_root

        def spy(root, size, *args, **kwargs):
            nonlocal full_arranges
            if not (args[0] if args else kwargs.get("visible_only", True)):
                full_arranges += 1
            return original(root, size, *args, **kwargs)

        monkeypatch.setattr(compositor, "_arrange_root", spy)
        start = transcript.scroll_y
        for _ in range(3):
            transcript.scroll_page_up(animate=False)
            await pilot.pause()
        transcript.scroll_up(animate=False)
        await pilot.pause()
        assert transcript.scroll_y < start
        assert full_arranges == 0


@pytest.mark.tui
async def test_resume_mounts_the_newest_messages_first_and_keeps_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app = _app(tmp_path)
    monkeypatch.setattr(replay, "BACKFILL_WIDGETS", 20)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one("#transcript", TranscriptScroll)
        groups: list[list[Widget]] = []
        original = transcript.mount_all

        def spy(found: list[Widget], **kwargs: Widget | None):
            groups.append(list(found))
            return original(found, **kwargs)

        monkeypatch.setattr(transcript, "mount_all", spy)
        snapshot = _snapshot(30)
        snapshot.messages.insert(1, ReasoningMessage(id="r0", content="weighing options"))
        count, last = await replay.hydrate_snapshot_messages(transcript, snapshot)
        await pilot.pause()
        assert (count, last) == (91, "answer 29")
        children = list(transcript.children)
        before_thinking = children[children.index(transcript.query_one(ThinkingBlock)) - 1]
        assert isinstance(before_thinking, UserMessageCard)
        assert before_thinking.prompt == "prompt 0"
        assert len(groups) > 2
        assert len(groups[0]) == replay.MIN_TAIL_WIDGETS
        prompts = [card.prompt for card in transcript.query(UserMessageCard)]
        assert prompts == [f"prompt {turn}" for turn in range(30)]
        cards = list(transcript.query(ToolCallCard))
        assert [card.tool_call_id for card in cards] == [f"call-{turn}" for turn in range(30)]
        assert all(card.has_class("tool-done") for card in cards)
        newest = groups[0][-1]
        assert newest is cards[-1]
        assert list(transcript.children)[-1] is newest
        assert transcript.scroll_y >= transcript.max_scroll_y - 0.5


@pytest.mark.tui
async def test_resume_stops_filling_in_once_the_transcript_is_cleared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app = _app(tmp_path)
    monkeypatch.setattr(replay, "BACKFILL_WIDGETS", 10)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one("#transcript", TranscriptScroll)
        mounts = 0
        original = replay._mount

        async def clearing(target, group, results, before) -> None:
            nonlocal mounts
            mounts += 1
            await original(target, group, results, before)
            if mounts == 2:
                await transcript.remove_children()

        monkeypatch.setattr(replay, "_mount", clearing)
        count, _ = await replay.hydrate_snapshot_messages(transcript, _snapshot(30))
        await pilot.pause()
        assert count == 90
        assert mounts == 2
        assert not transcript.query(UserMessageCard)


@pytest.mark.tui
async def test_resume_keeps_the_readers_place_while_older_messages_fill_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app = _app(tmp_path)
    monkeypatch.setattr(replay, "BACKFILL_WIDGETS", 20)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one("#transcript", TranscriptScroll)
        mounts = 0
        place: tuple[Widget, float] | None = None
        original = replay._mount

        async def reading(target, group, results, before) -> None:
            nonlocal mounts, place
            mounts += 1
            if mounts == 2:
                transcript.scroll_relative(y=-5, animate=False, immediate=True)
                seen = transcript.query(UserMessageCard).first()
                place = (seen, seen.virtual_region.y - transcript.scroll_y)
            await original(target, group, results, before)

        monkeypatch.setattr(replay, "_mount", reading)
        await replay.hydrate_snapshot_messages(transcript, _snapshot(30))
        await pilot.pause()
        assert mounts > 2
        assert place is not None
        seen, gap = place
        assert transcript.query(UserMessageCard).first() is not seen
        assert seen.virtual_region.y - transcript.scroll_y == gap
        assert transcript.scroll_y < transcript.max_scroll_y - 1
        assert app._jump_to_end.display


@pytest.mark.tui
async def test_single_newlines_stay_line_breaks_outside_code(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 18)) as pilot:
        transcript = app.query_one("#transcript")
        prompt = UserMessageCard("first line\nsecond line")
        reply = AssistantMessageView()
        await transcript.mount(prompt, reply)
        await reply.append_delta("FOLLOWCHECK\n1\n2")
        await reply.append_delta("\n3\n\n- item\n  continued\n\n```text\na\nb\n```")
        await reply.finish()
        await pilot.pause()
        assert str(prompt.children[0].render()) == "first line\nsecond line"
        blocks = [str(block.render()) for block in reply.query_one(PyMarkdown).children]
        assert blocks[0] == "FOLLOWCHECK\n1\n2\n3"
        leaves = [str(w.render()) for w in reply.query("*") if not w.children]
        assert "item\ncontinued" in leaves
        assert "a\nb" in str(reply.query_one("#code-content").render())


async def _history(app: PyApp, pilot: Pilot[str | None]) -> TranscriptScroll:
    transcript = app.query_one("#transcript", TranscriptScroll)
    await transcript.mount_all(
        [Static(f"history line {index}\n" * 3, markup=False) for index in range(20)]
    )
    await pilot.pause()
    transcript.scroll_end(animate=False)
    await pilot.pause()
    return transcript


@pytest.mark.tui
async def test_scrolling_back_down_by_the_same_amount_clears_the_jump_hint(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = await _history(app, pilot)
        for _ in range(4):
            transcript.scroll_up(animate=False)
            await pilot.pause()
        assert app._jump_to_end.display
        for _ in range(4):
            transcript.scroll_down(animate=False)
            await pilot.pause()
        await pilot.pause()
        assert not app._jump_to_end.display
        assert transcript.scroll_y == transcript.max_scroll_y


@pytest.mark.tui
async def test_paging_up_then_down_returns_to_the_latest_output(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = await _history(app, pilot)
        scroll_transcript(transcript, "page_up")
        await pilot.pause()
        await pilot.pause()
        assert app._jump_to_end.display
        scroll_transcript(transcript, "page_down")
        await pilot.pause()
        await pilot.pause()
        assert not app._jump_to_end.display
        assert transcript.scroll_y == transcript.max_scroll_y


@pytest.mark.tui
async def test_scrolling_up_as_the_transcript_resizes_is_not_undone(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = await _history(app, pilot)
        scroll_transcript(transcript, "page_up")
        transcript.post_message(Resize(transcript.size, transcript.virtual_size))
        await pilot.pause()
        await pilot.pause()
        assert transcript.scroll_y < transcript.max_scroll_y - 1
        assert app._jump_to_end.display


@pytest.mark.tui
async def test_scrolling_up_releases_an_anchor_textual_still_holds(tmp_path: Path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = await _history(app, pilot)
        scroll_transcript(transcript, "page_up")
        await pilot.pause()
        transcript.snap_to_bottom()
        await pilot.pause()
        transcript._bottom_anchored = False
        scroll_transcript(transcript, "page_up")
        await pilot.pause()
        assert not transcript.is_anchored
        transcript.scroll_end(animate=False, immediate=True)
        transcript.scroll_relative(y=-6, animate=False, immediate=True)
        await transcript.mount(Static("late output\n" * 8, markup=False))
        await pilot.pause()
        await pilot.pause()
        assert transcript.scroll_y < transcript.max_scroll_y - 1
        assert app._jump_to_end.display


@pytest.mark.tui
async def test_content_shrinking_under_a_scrolled_up_reader_does_not_resume_following(
    tmp_path: Path,
):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = await _history(app, pilot)
        transcript.scroll_relative(y=-10, animate=False, immediate=True)
        await pilot.pause()
        assert app._jump_to_end.display
        await transcript.query(Static).last().remove()
        await transcript.query(Static).last().remove()
        await transcript.query(Static).last().remove()
        await transcript.query(Static).last().remove()
        await pilot.pause()
        await pilot.pause()
        assert not transcript._follow_bottom
        assert app._jump_to_end.display
        await transcript.mount(Static("streamed later\n" * 6, markup=False))
        await pilot.pause()
        await pilot.pause()
        assert transcript.scroll_y < transcript.max_scroll_y - 1


def _mixed_codemode_snapshot(turns: int) -> MessagesSnapshotEvent:
    messages: list[UserMessage | AssistantMessage | ToolMessage | ReasoningMessage] = []
    for turn in range(turns):
        if turn % 2 == 0:
            call = ToolCall(
                id=f"code-{turn}",
                function=FunctionCall(
                    name="run_code",
                    arguments=json.dumps({"code": f"await shell(command='echo {turn}')"}),
                ),
            )
            group = CodeGroup(
                calls=[
                    CodeCall(
                        tool_call_id=f"code-{turn}__0",
                        tool_name="shell",
                        summary=f"echo {turn}",
                        status="finished",
                        card_args={"command": f"echo {turn}"},
                        card_output=f"line 1 of {turn}\nline 2 of {turn}",
                        elapsed=0.05,
                    ),
                    CodeCall(
                        tool_call_id=f"code-{turn}__1",
                        tool_name="read_file",
                        summary=f"file_{turn}.py",
                        status="finished",
                        card_args={"path": f"file_{turn}.py"},
                        card_output=f"body {turn}\nnext {turn}",
                        elapsed=0.03,
                    ),
                ],
                elapsed=0.1,
            )
            messages.extend(
                (
                    UserMessage(id=f"cu{turn}", content=f"code prompt {turn}"),
                    AssistantMessage(
                        id=f"ca{turn}",
                        content=f"code answer {turn}\n\n- detail {turn}",
                        tool_calls=[call],
                    ),
                    ToolMessage(
                        id=f"ct{turn}",
                        tool_call_id=call.id,
                        content=f"script output {turn}\nsecond line {turn}",
                        metadata={CODE_GROUP: group.model_dump(by_alias=True)},
                    ),
                )
            )
        else:
            call = ToolCall(
                id=f"sh-{turn}",
                function=FunctionCall(
                    name="shell", arguments=json.dumps({"command": f"printf '{turn}'"})
                ),
            )
            messages.extend(
                (
                    UserMessage(id=f"su{turn}", content=f"shell prompt {turn}"),
                    AssistantMessage(
                        id=f"sa{turn}",
                        content=f"shell answer {turn}\nline two {turn}",
                        tool_calls=[call],
                    ),
                    ToolMessage(
                        id=f"st{turn}",
                        tool_call_id=call.id,
                        content=f"out {turn}\nextra {turn}\nthird {turn}",
                    ),
                )
            )
    return MessagesSnapshotEvent(messages=messages)


@pytest.mark.tui
async def test_resume_ignores_height_growth_below_anchor_during_prepend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app = _app(tmp_path)
    monkeypatch.setattr(replay, "BACKFILL_WIDGETS", 20)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one("#transcript", TranscriptScroll)
        mounts = 0
        place: tuple[Widget, float] | None = None
        original = replay._mount

        async def reading(target, group, results, before) -> None:
            nonlocal mounts, place
            mounts += 1
            if mounts == 2:
                transcript.scroll_relative(y=-5, animate=False, immediate=True)
                seen = transcript.query(UserMessageCard).first()
                place = (seen, seen.virtual_region.y - transcript.scroll_y)
                await transcript.mount(Static("below-anchor extra row", markup=False))
            await original(target, group, results, before)

        monkeypatch.setattr(replay, "_mount", reading)
        await replay.hydrate_snapshot_messages(transcript, _snapshot(30))
        assert mounts > 2
        assert place is not None
        seen, gap = place
        immediate_gap = seen.virtual_region.y - transcript.scroll_y
        assert immediate_gap == gap, (
            f"expected anchor gap {gap} immediately after hydrate, got {immediate_gap}"
        )
        await pilot.pause()
        settled_gap = seen.virtual_region.y - transcript.scroll_y
        assert settled_gap == gap, f"expected anchor gap {gap} after pause, got {settled_gap}"
        assert transcript.query(UserMessageCard).first() is not seen
        assert transcript.scroll_y < transcript.max_scroll_y - 1
        assert app._jump_to_end.display


@pytest.mark.tui
async def test_resume_settles_codemode_nested_cards_during_backfill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    app = _app(tmp_path)
    monkeypatch.setattr(replay, "BACKFILL_WIDGETS", 16)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one("#transcript", TranscriptScroll)
        mounts = 0
        place: tuple[Widget, float] | None = None
        original = replay._mount

        async def reading(target, group, results, before) -> None:
            nonlocal mounts, place
            mounts += 1
            if mounts == 2:
                transcript.scroll_relative(y=-5, animate=False, immediate=True)
                seen = transcript.query(UserMessageCard).first()
                place = (seen, seen.virtual_region.y - transcript.scroll_y)
            await original(target, group, results, before)

        monkeypatch.setattr(replay, "_mount", reading)
        await replay.hydrate_snapshot_messages(transcript, _mixed_codemode_snapshot(24))
        assert mounts > 2
        assert place is not None
        assert list(transcript.query(NestedCard))
        seen, gap = place
        immediate_gap = seen.virtual_region.y - transcript.scroll_y
        assert immediate_gap == gap, (
            f"expected anchor gap {gap} immediately after hydrate, got {immediate_gap}"
        )
        await pilot.pause()
        settled_gap = seen.virtual_region.y - transcript.scroll_y
        assert settled_gap == gap, f"expected anchor gap {gap} after pause, got {settled_gap}"
        assert transcript.query(UserMessageCard).first() is not seen
        assert transcript.scroll_y < transcript.max_scroll_y - 1
        assert app._jump_to_end.display
