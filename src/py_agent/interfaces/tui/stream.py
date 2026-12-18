"""AG-UI 1.0 event stream projection onto Textual transcript widgets."""

from ag_ui.core import (
    BaseEvent,
    ReasoningMessageContentEvent,
    ReasoningMessageEndEvent,
    ReasoningMessageStartEvent,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
)
from textual.containers import VerticalScroll

from py_agent.interfaces.tui.widgets import (
    AssistantMessageView,
    ReasoningCard,
    SystemNoticeCard,
    ToolCallCard,
)


class TranscriptStreamController:
    """Projects a turn's AG-UI 1.0 event stream onto transcript widgets and tracks token deltas."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self._active_assistant: AssistantMessageView | None = None
        self._active_reasoning: ReasoningCard | None = None
        self._tool_cards: dict[str, ToolCallCard] = {}

    def reset(self) -> None:
        """Reset per-turn widget pointers and token delta accumulators."""
        self.input_tokens = 0
        self.output_tokens = 0
        self._active_assistant = None
        self._active_reasoning = None
        self._tool_cards.clear()

    async def handle_event(self, transcript: VerticalScroll, event: BaseEvent) -> bool:
        """Apply one AG-UI 1.0 event to the transcript, returning True when rendered."""
        return (
            await self._handle_run_event(transcript, event)
            or await self._handle_reasoning_event(transcript, event)
            or await self._handle_text_event(transcript, event)
            or await self._handle_tool_event(transcript, event)
        )

    async def finalize(self) -> None:
        """Close any still-open streaming assistant or reasoning widgets."""
        await self._finish_assistant()
        if self._active_reasoning is not None:
            self._active_reasoning.finish()
            self._active_reasoning = None

    async def _handle_run_event(self, transcript: VerticalScroll, event: BaseEvent) -> bool:
        match event:
            case RunStartedEvent():
                return True
            case RunFinishedEvent():
                self._record_usage(event)
                return True
            case RunErrorEvent(message=message):
                await transcript.mount(SystemNoticeCard(f"Error: {message}", is_error=True))
                return True
            case _:
                return False

    async def _handle_reasoning_event(self, transcript: VerticalScroll, event: BaseEvent) -> bool:
        match event:
            case ReasoningMessageStartEvent():
                self._active_reasoning = ReasoningCard()
                await transcript.mount(self._active_reasoning)
                return True
            case ReasoningMessageContentEvent(delta=delta):
                if self._active_reasoning is not None:
                    self._active_reasoning.append_delta(delta)
                return True
            case ReasoningMessageEndEvent():
                if self._active_reasoning is not None:
                    self._active_reasoning.finish()
                    self._active_reasoning = None
                return True
            case _:
                return False

    async def _handle_text_event(self, transcript: VerticalScroll, event: BaseEvent) -> bool:
        match event:
            case TextMessageStartEvent():
                self._active_assistant = AssistantMessageView()
                await transcript.mount(self._active_assistant)
                return True
            case TextMessageContentEvent(delta=delta):
                if self._active_assistant is None:
                    self._active_assistant = AssistantMessageView()
                    await transcript.mount(self._active_assistant)
                await self._active_assistant.append_delta(delta)
                return True
            case TextMessageEndEvent():
                await self._finish_assistant()
                return True
            case _:
                return False

    async def _finish_assistant(self) -> None:
        if self._active_assistant is None:
            return
        await self._active_assistant.finish()
        if len(self._active_assistant.full_text.strip()) == 0:
            await self._active_assistant.remove()
        self._active_assistant = None

    async def _handle_tool_event(self, transcript: VerticalScroll, event: BaseEvent) -> bool:
        match event:
            case ToolCallStartEvent(tool_call_id=call_id, tool_call_name=name):
                card = ToolCallCard(name, call_id)
                self._tool_cards[call_id] = card
                await transcript.mount(card)
                return True
            case ToolCallArgsEvent(tool_call_id=call_id, delta=delta):
                card = self._tool_cards.get(call_id)
                if card is not None:
                    card.append_args(delta)
                return True
            case ToolCallEndEvent(tool_call_id=call_id):
                card = self._tool_cards.get(call_id)
                if card is not None:
                    await card.finalize_args()
                return True
            case ToolCallResultEvent(tool_call_id=call_id, content=content):
                card = self._tool_cards.get(call_id)
                if card is not None:
                    card.set_result(content)
                return True
            case _:
                return False

    def _record_usage(self, event: RunFinishedEvent) -> None:
        if event.usage is None:
            return
        for entry in event.usage:
            if entry.input_tokens is not None and entry.input_tokens >= 0:
                self.input_tokens += entry.input_tokens
            if entry.output_tokens is not None and entry.output_tokens >= 0:
                self.output_tokens += entry.output_tokens
