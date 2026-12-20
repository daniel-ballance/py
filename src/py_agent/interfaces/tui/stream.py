"""AG-UI 1.0 event stream projection and MessagesSnapshot hydration for Textual."""

from collections.abc import Awaitable, Callable, Mapping

from ag_ui.core import (
    ActivitySnapshotEvent,
    BaseEvent,
    CustomEvent,
    MessagesSnapshotEvent,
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
from pydantic import ValidationError
from textual.containers import VerticalScroll

from py_agent.interfaces.tui.questions import interactive_events
from py_agent.interfaces.tui.session_ops import extract_context_usage, hydrate_snapshot_messages
from py_agent.interfaces.tui.sources import mount_sources
from py_agent.interfaces.tui.thinking_view import ThinkingBlock
from py_agent.interfaces.tui.tool_display import (
    TOOL_OUTCOME_KEY,
    humanize_run_error,
    tool_phase_label,
)
from py_agent.interfaces.tui.widgets import (
    AssistantMessageView,
    StatusSnapshot,
    SystemNoticeCard,
    ToolCallCard,
)
from py_agent.plugins import ToolHeaderRenderer
from py_agent.protocol import (
    ACTIVITY_CODE_MODE_TOOL,
    ACTIVITY_CONTEXT_USAGE,
    ACTIVITY_PANEL_CHANGE,
    EVENT_RELOAD_REQUESTED,
    AgentRuntime,
    ReloadRequest,
    RunRequest,
    SessionInfo,
    TurnState,
)


class TranscriptStreamController:
    """Projects AG-UI 1.0 streams and MessagesSnapshotEvents onto Textual transcript widgets."""

    def __init__(self, *, tool_renderers: Mapping[str, ToolHeaderRenderer] | None = None) -> None:
        self.input_tokens = self.output_tokens = self.cached_input_tokens = 0
        self.session_cached_input_tokens = 0
        self.context_percent: int | None = None
        self.context_fraction: float | None = None
        self.context_window_tokens: int | None = None
        self.last_assistant_text = ""
        self.pending_reload: ReloadRequest | None = None
        self.default_tools_expanded = False
        self.default_thinking_collapsed = False
        self._tool_renderers: dict[str, ToolHeaderRenderer] = dict(tool_renderers or {})
        self._active_assistant: AssistantMessageView | None = None
        self._active_reasoning: ThinkingBlock | None = None
        self._tool_cards: dict[str, ToolCallCard] = {}
        self._active_code_mode_call_id: str | None = None
        self._pending_nested_activities: list[tuple[str, str]] = []
        self.on_activity: Callable[[str], Awaitable[None]] | None = None
        self._on_phase_change: Callable[[str], None] | None = None

    def set_tool_renderers(self, renderers: Mapping[str, ToolHeaderRenderer]) -> None:
        """Replace plugin-supplied tool header renderers after a runtime reload."""
        self._tool_renderers = dict(renderers)

    def reset_session(self) -> None:
        """Reset session-scoped context, cache usage, and last assistant response."""
        self.session_cached_input_tokens = 0
        self.context_percent = self.context_fraction = self.context_window_tokens = None
        self.last_assistant_text = ""

    def snapshot_status(
        self,
        *,
        turn_state: TurnState,
        info: SessionInfo,
        model: str,
        reasoning: str,
        queued_count: int,
    ) -> StatusSnapshot:
        """Build a StatusSnapshot combining TurnState, SessionInfo, and stream telemetry."""
        thread_display = turn_state.session_id
        if info.session_label is not None and info.session_label:
            thread_display = f"{info.session_label} · {thread_display}"
        return StatusSnapshot(
            model=model,
            thread_id=thread_display,
            running=turn_state.is_active,
            input_tokens=turn_state.tokens.input_tokens,
            output_tokens=turn_state.tokens.output_tokens,
            skills_count=info.skills_count,
            context_percent=self.context_percent,
            context_fraction=self.context_fraction,
            context_window_tokens=self.context_window_tokens,
            cached_input_tokens=self.session_cached_input_tokens,
            queued_count=queued_count,
            workspace=info.workspace,
            reasoning=reasoning,
        )

    def reset(self) -> None:
        """Reset per-turn widget pointers, reload state, and token delta accumulators."""
        self.input_tokens = self.output_tokens = self.cached_input_tokens = 0
        self.pending_reload = None
        self._active_assistant = self._active_reasoning = self._active_code_mode_call_id = None
        self._tool_cards.clear()
        self._pending_nested_activities.clear()

    async def consume_turn(
        self,
        runtime: AgentRuntime,
        request: RunRequest,
        transcript: VerticalScroll,
        *,
        on_context_change: Callable[[], None],
        on_phase_change: Callable[[str], None] | None = None,
    ) -> None:
        """Stream live events, routing questions to the connected interface."""
        self._on_phase_change = on_phase_change
        try:
            events = interactive_events(runtime, request, transcript, self._notify_phase)
            async for event in events:
                previous_ctx = self.context_percent
                await self.handle_event(transcript, event)
                if self.context_percent != previous_ctx:
                    on_context_change()
        finally:
            self._on_phase_change = None

    def _notify_phase(self, phase: str) -> None:
        if self._on_phase_change is not None:
            self._on_phase_change(phase)

    async def handle_event(self, transcript: VerticalScroll, event: BaseEvent) -> bool:
        """Apply one AG-UI 1.0 event to the transcript, returning True when rendered."""
        return (
            await self._handle_run_event(transcript, event)
            or await self._handle_activity_event(event)
            or await self._handle_reasoning_event(transcript, event)
            or await self._handle_text_event(transcript, event)
            or await self._handle_tool_event(transcript, event)
        )

    async def hydrate_thread(
        self, runtime: AgentRuntime, thread_id: str, transcript: VerticalScroll
    ) -> int:
        """Load a persisted thread snapshot, render it into transcript, and scroll to end."""
        snapshot = await runtime.load_messages_snapshot(thread_id)
        count = await self.hydrate_snapshot(transcript, snapshot)
        if count > 0:
            transcript.scroll_end(animate=False)
        return count

    async def hydrate_snapshot(
        self, transcript: VerticalScroll, snapshot: MessagesSnapshotEvent
    ) -> int:
        """Render persisted AG-UI 1.0 messages into the transcript and return message count."""
        count, last_text = await hydrate_snapshot_messages(
            transcript,
            snapshot,
            default_thinking_collapsed=self.default_thinking_collapsed,
            tool_renderers=self._tool_renderers,
        )
        if len(last_text) > 0:
            self.last_assistant_text = last_text
        return count

    async def finalize(self) -> None:
        await self._finish_assistant()
        await self._finish_reasoning()
        # A cancel or failure can end the turn before a call ever reports a result.
        for card in self._tool_cards.values():
            card.abandon()

    async def _finish_reasoning(self) -> None:
        if self._active_reasoning is None:
            return
        self._active_reasoning.finish()
        if len(self._active_reasoning.full_text.strip()) == 0:
            await self._active_reasoning.remove()
        self._active_reasoning = None

    async def _handle_run_event(self, transcript: VerticalScroll, event: BaseEvent) -> bool:
        match event:
            case RunStartedEvent():
                self._notify_phase("Working")
                return True
            case CustomEvent(name=name, value=value) if name == EVENT_RELOAD_REQUESTED:
                try:
                    self.pending_reload = ReloadRequest.model_validate(value)
                except ValidationError:
                    self.pending_reload = None
                return True
            case RunFinishedEvent():
                self._record_usage(event)
                return True
            case RunErrorEvent(message=message):
                text = f"Error: {humanize_run_error(message)}"
                await transcript.mount(SystemNoticeCard(text, is_error=True))
                return True
            case _:
                return False

    async def _handle_activity_event(self, event: BaseEvent) -> bool:
        if not isinstance(event, ActivitySnapshotEvent) or not isinstance(event.content, dict):
            return False
        if event.activity_type == "py.capability" and self.on_activity is not None:
            await self.on_activity(str(event.content.get("kind", "")))
            return True
        if event.activity_type == ACTIVITY_PANEL_CHANGE:
            card = self._tool_cards.get(str(event.content.get("toolCallId", "")))
            if card is not None:
                card.set_panel_change(event.content.get("change"))
            return True
        return self._handle_runtime_activity(event)

    def _handle_runtime_activity(self, event: ActivitySnapshotEvent) -> bool:
        if event.activity_type == "py.compaction":
            phase = "Compacting" if event.content.get("status") == "started" else "Working"
            self._notify_phase(phase)
            return True
        if event.activity_type == ACTIVITY_CONTEXT_USAGE:
            window, fraction = extract_context_usage(event.content)
            if window is not None:
                self.context_window_tokens = window
            if fraction is not None:
                self.context_fraction, self.context_percent = fraction, round(fraction * 100)
                return True
        if event.activity_type == ACTIVITY_CODE_MODE_TOOL:
            summary, status = event.content.get("summary"), event.content.get("status")
            if isinstance(summary, str) and isinstance(status, str):
                self._record_nested_activity(summary, status)
                return True
        return False

    def _record_nested_activity(self, summary: str, status: str) -> None:
        if self._active_code_mode_call_id is not None:
            card = self._tool_cards.get(self._active_code_mode_call_id)
            if card is not None:
                card.record_nested_activity(summary, status)
                return
        self._pending_nested_activities.append((summary, status))

    async def _handle_reasoning_event(self, transcript: VerticalScroll, event: BaseEvent) -> bool:
        match event:
            case ReasoningMessageStartEvent():
                self._notify_phase("Thinking")
                self._active_reasoning = ThinkingBlock(hidden=self.default_thinking_collapsed)
                await transcript.mount(self._active_reasoning)
                return True
            case ReasoningMessageContentEvent(delta=delta):
                if self._active_reasoning is None and len(delta) > 0:
                    self._active_reasoning = ThinkingBlock(hidden=self.default_thinking_collapsed)
                    await transcript.mount(self._active_reasoning)
                if self._active_reasoning is not None:
                    self._active_reasoning.append_delta(delta)
                return True
            case ReasoningMessageEndEvent():
                await self._finish_reasoning()
                return True
            case _:
                return False

    async def _handle_text_event(self, transcript: VerticalScroll, event: BaseEvent) -> bool:
        match event:
            case TextMessageStartEvent():
                self._notify_phase("Responding")
                self._active_assistant = AssistantMessageView()
                await transcript.mount(self._active_assistant)
                return True
            case TextMessageContentEvent(delta=delta):
                if self._active_assistant is None:
                    self._active_assistant = AssistantMessageView()
                    await transcript.mount(self._active_assistant)
                await self._active_assistant.append_delta(delta)
                return True
            case TextMessageEndEvent(metadata=metadata):
                await self._finish_assistant()
                await mount_sources(transcript, metadata, expanded=self.default_tools_expanded)
                return True
            case _:
                return False

    async def _finish_assistant(self) -> None:
        if self._active_assistant is None:
            return
        await self._active_assistant.finish()
        text = self._active_assistant.full_text
        if len(text.strip()) == 0:
            await self._active_assistant.remove()
        else:
            self.last_assistant_text = text
        self._active_assistant = None

    async def _start_tool_card(self, transcript: VerticalScroll, call_id: str, name: str) -> None:
        self._notify_phase(tool_phase_label(name))
        card = ToolCallCard(
            name,
            call_id,
            custom_renderer=self._tool_renderers.get(name),
            collapsed=not self.default_tools_expanded,
        )
        self._tool_cards[call_id] = card
        if name == "run_code":
            self._active_code_mode_call_id = call_id
            for summary, status in self._pending_nested_activities:
                card.record_nested_activity(summary, status)
            self._pending_nested_activities.clear()
        await transcript.mount(card)

    async def _handle_tool_event(self, transcript: VerticalScroll, event: BaseEvent) -> bool:
        match event:
            case ToolCallStartEvent(tool_call_id=call_id, tool_call_name=name):
                await self._start_tool_card(transcript, call_id, name)
                return True
            case ToolCallArgsEvent(tool_call_id=call_id, delta=delta):
                if (card := self._tool_cards.get(call_id)) is not None:
                    card.append_args(delta)
                return True
            case ToolCallEndEvent(tool_call_id=call_id):
                if (card := self._tool_cards.get(call_id)) is not None:
                    await card.finalize_args()
                return True
            case ToolCallResultEvent(tool_call_id=call_id, content=content):
                if (card := self._tool_cards.get(call_id)) is not None:
                    card.set_result(content, outcome=(event.metadata or {}).get(TOOL_OUTCOME_KEY))
                if self._active_code_mode_call_id == call_id:
                    self._active_code_mode_call_id = None
                self._notify_phase("Working")
                return True
            case _:
                return False

    def _record_usage(self, event: RunFinishedEvent) -> None:
        if event.usage is None:
            return
        for entry in event.usage:
            self.input_tokens += max(0, entry.input_tokens or 0)
            self.output_tokens += max(0, entry.output_tokens or 0)
            cached = max(0, entry.cached_input_tokens or 0)
            self.cached_input_tokens += cached
            self.session_cached_input_tokens += cached
