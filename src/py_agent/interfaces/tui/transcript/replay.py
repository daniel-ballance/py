"""Replay a persisted thread into the transcript, newest messages first."""

import asyncio
from collections.abc import Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass, field

from ag_ui.core import (
    AssistantMessage,
    MessagesSnapshotEvent,
    ReasoningMessage,
    ToolMessage,
    UserMessage,
)
from textual.containers import VerticalScroll
from textual.geometry import Size
from textual.widget import Widget

from py_agent.interfaces.tui.tools.display import TOOL_OUTCOME_KEY
from py_agent.interfaces.tui.tools.split_cards import tool_card
from py_agent.interfaces.tui.transcript.sources import source_lists
from py_agent.interfaces.tui.transcript.thinking_view import ThinkingBlock
from py_agent.interfaces.tui.transcript.widgets import (
    AssistantMessageView,
    ToolCallCard,
    UserMessageCard,
    format_tool_result_content,
)
from py_agent.plugins import ToolHeaderRenderer

MIN_TAIL_WIDGETS = 12
BACKFILL_WIDGETS = 160
FIRST_PAINT_SECONDS = 1.0


@dataclass(slots=True)
class _Replay:
    widgets: list[Widget] = field(default_factory=list)
    cards: dict[str, ToolCallCard] = field(default_factory=dict)
    results: dict[ToolCallCard, ToolMessage] = field(default_factory=dict)
    sources: int = 0
    last_assistant: str = ""


def _build(
    snapshot: MessagesSnapshotEvent,
    *,
    thinking_collapsed: bool,
    expanded: bool,
    renderers: Mapping[str, ToolHeaderRenderer],
) -> _Replay:
    replay = _Replay()
    for message in snapshot.messages:
        if isinstance(message, UserMessage):
            text = format_tool_result_content(message.content)
            if len(text.strip()) > 0:
                replay.widgets.append(UserMessageCard(text))
        elif isinstance(message, ReasoningMessage) and len(message.content.strip()) > 0:
            replay.widgets.append(ThinkingBlock(message.content, hidden=thinking_collapsed))
        elif isinstance(message, AssistantMessage):
            if message.content is not None and len(message.content.strip()) > 0:
                replay.last_assistant = message.content
                sources = source_lists(message.metadata)
                replay.sources += len(sources)
                replay.widgets.extend((AssistantMessageView(message.content), *sources))
            for call in message.tool_calls or ():
                card = tool_card(call.function.name, call.id, renderers, expanded=expanded)
                card.append_args(call.function.arguments)
                replay.cards[call.id] = card
                replay.widgets.append(card)
        elif isinstance(message, ToolMessage) and message.tool_call_id in replay.cards:
            replay.results[replay.cards[message.tool_call_id]] = message
    return replay


def _newest_first(widgets: list[Widget], tail: int) -> Iterator[list[Widget]]:
    end = len(widgets)
    size = tail
    while end > 0:
        start = max(0, end - size)
        yield widgets[start:end]
        end, size = start, BACKFILL_WIDGETS


async def _mount(
    transcript: VerticalScroll,
    group: list[Widget],
    results: Mapping[ToolCallCard, ToolMessage],
    before: Widget | None,
) -> None:
    with transcript.app.batch_update():
        await transcript.mount_all(group, before=before)
        for card in group:
            if not isinstance(card, ToolCallCard):
                continue
            await card.finalize_args()
            message = results.get(card)
            if message is not None:
                card.set_result(
                    message.content,
                    metadata=message.metadata,
                    outcome=(message.metadata or {}).get(TOOL_OUTCOME_KEY),
                    is_error=message.error is not None,
                    replayed=True,
                )


async def _wait_settled(transcript: VerticalScroll, anchor: Widget | None) -> None:
    previous: tuple[Size, int] | None = None
    while True:
        await transcript.wait_for_refresh()
        anchor_y = (
            anchor.virtual_region.y if anchor is not None and anchor.parent is transcript else 0
        )
        current = (transcript.virtual_size, anchor_y)
        if current == previous:
            return
        previous = current


async def _painted(transcript: VerticalScroll, anchor: Widget | None = None) -> None:
    with suppress(TimeoutError):
        async with asyncio.timeout(FIRST_PAINT_SECONDS):
            await _wait_settled(transcript, anchor)


async def hydrate_snapshot_messages(
    transcript: VerticalScroll,
    snapshot: MessagesSnapshotEvent,
    *,
    default_thinking_collapsed: bool = True,
    expanded: bool = False,
    tool_renderers: Mapping[str, ToolHeaderRenderer] | None = None,
) -> tuple[int, str]:
    """Mount persisted AG-UI messages, returning `(count, last_assistant_text)`.

    The newest screenful is mounted and scrolled into view first, so a long session shows where
    it left off at once. Older messages then fill in above it in large groups, and a reader who
    has scrolled away keeps their place as each group lands. Each group is one mount and each
    card gets its result before the next layout, so replay lays the transcript out once per group
    instead of once per message.
    """
    replay = _build(
        snapshot,
        thinking_collapsed=default_thinking_collapsed,
        expanded=expanded,
        renderers=tool_renderers or {},
    )
    tail = max(MIN_TAIL_WIDGETS, transcript.size.height // 2)
    oldest: Widget | None = None
    for group in _newest_first(replay.widgets, tail):
        if oldest is not None and oldest.parent is not transcript:
            break
        anchor_y = oldest.virtual_region.y if oldest is not None else 0
        await _mount(transcript, group, replay.results, oldest)
        if oldest is None:
            transcript.scroll_end(animate=False)
        await _painted(transcript, oldest)
        if (
            oldest is not None
            and oldest.parent is transcript
            and (delta := oldest.virtual_region.y - anchor_y) > 0
            and transcript.scroll_y < transcript.max_scroll_y
        ):
            transcript.scroll_relative(y=delta, animate=False, immediate=True)
        oldest = group[0]
    return len(replay.widgets) - replay.sources, replay.last_assistant
