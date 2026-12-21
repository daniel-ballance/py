"""Provisional answer tracking and citation grouping for Py AG-UI event streams."""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from itertools import groupby

from ag_ui.core import CustomEvent, TextMessageStartEvent
from pydantic_ai.messages import (
    EnqueuedMessagesEvent,
    FunctionToolCallEvent,
    ModelMessage,
    ModelResponse,
    ModelResponseRejectedEvent,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    WebCitationSource,
)
from pydantic_ai.run import AgentRunResultEvent
from pydantic_ai.ui import NativeEvent

from py_agent.protocol import EVENT_ANSWER, PROVISIONAL_TEXT_KEY, AnswerStatus
from py_agent.protocol.sources import WebSource, web_source


def collect_sources(part: TextPart, sources: dict[str, WebSource]) -> None:
    """Record unique public web citations from a completed text part."""
    for citation in part.citations or ():
        for ref in citation.sources:
            if (
                isinstance(ref, WebCitationSource)
                and (source := web_source(ref.url, ref.title)) is not None
            ):
                sources.setdefault(source["url"], source)


def source_groups(history: list[ModelMessage]) -> dict[str, deque[list[WebSource]]]:
    """Match adjacent text parts as AG-UI groups them, including repeated answers."""
    groups: dict[str, deque[list[WebSource]]] = defaultdict(deque)
    for response in history:
        if not isinstance(response, ModelResponse):
            continue
        for is_text, group in groupby(response.parts, key=lambda p: isinstance(p, TextPart)):
            if not is_text:
                continue
            sources: dict[str, WebSource] = {}
            text: list[str] = []
            for part in group:
                if isinstance(part, TextPart):
                    collect_sources(part, sources)
                    text.append(part.content)
            groups["".join(text)].append(list(sources.values()))
    return groups


def _disposition(status: AnswerStatus, ids: list[str]) -> CustomEvent:
    return CustomEvent(name=EVENT_ANSWER, value={"status": status, "messageIds": list(ids)})


@dataclass
class AnswerEventTracker:
    """Tracks provisional text message IDs and emits `py.answer` disposition events."""

    provisional_response: bool = False
    tool_called: bool = False
    pending_ids: list[str] = field(default_factory=list)

    def _consume_pending(self, status: AnswerStatus) -> CustomEvent | None:
        if not self.pending_ids:
            return None
        event = _disposition(status, self.pending_ids)
        self.pending_ids.clear()
        return event

    def on_policy(self, *, provisional: bool) -> CustomEvent | None:
        """Apply a new per-request provisional policy, superseding any lingering candidates."""
        event = self._consume_pending("superseded")
        self.provisional_response = provisional
        self.tool_called = False
        return event

    def on_text_start(self, item: TextMessageStartEvent) -> None:
        """Annotate a text message start event as provisional when the response may redirect."""
        if not self.provisional_response or self.tool_called:
            return
        item.metadata = {**(item.metadata or {}), PROVISIONAL_TEXT_KEY: True}
        if item.message_id not in self.pending_ids:
            self.pending_ids.append(item.message_id)

    def before_event(self, event: NativeEvent) -> CustomEvent | None:
        """Emit a disposition before forwarding an event that resolves provisional text."""
        match event:
            case PartStartEvent(part=ToolCallPart()) | FunctionToolCallEvent():
                self.tool_called = True
                return self._consume_pending("commentary")
            case EnqueuedMessagesEvent() | ModelResponseRejectedEvent():
                return self._consume_pending("superseded")
            case AgentRunResultEvent():
                return self._consume_pending("accepted")
            case _:
                return None
