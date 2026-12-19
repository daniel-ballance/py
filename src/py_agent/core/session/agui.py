"""Py AG-UI 1.0 adapter enriching event streams with context usage and CodeMode activity."""

from collections import defaultdict, deque
from collections.abc import AsyncIterator
from dataclasses import dataclass
from uuid import uuid4

from ag_ui.core import (
    ActivitySnapshotEvent,
    BaseEvent,
    MessagesSnapshotEvent,
    RunAgentInput,
    ToolMessage,
    UserMessage,
)
from pydantic_ai.messages import (
    CapabilityEvent,
    CompactionEndEvent,
    CompactionStartEvent,
    ModelMessage,
    ModelRequest,
    ToolReturnPart,
)
from pydantic_ai.ui import NativeEvent, UIEventStream
from pydantic_ai.ui.ag_ui import AGUIAdapter, AGUIEventStream
from pydantic_ai_harness.compaction import ContextUsageMeasuredEvent

from py_agent.core.agent import CodeModeToolActivityEvent
from py_agent.plugins.session import PanelChangeEvent
from py_agent.protocol import (
    ACTIVITY_CODE_MODE_TOOL,
    ACTIVITY_CONTEXT_USAGE,
    ACTIVITY_PANEL_CHANGE,
    RunRequest,
)

AG_UI_PROTOCOL_VERSION = "1.0.0"


def dump_snapshot(history: list[ModelMessage] | None) -> MessagesSnapshotEvent:
    """Preserve app-authored card annotations without exposing the rest of tool metadata."""
    if history is None or len(history) == 0:
        return MessagesSnapshotEvent(messages=[])
    dumped = PyAGUIAdapter.dump_messages(history, ag_ui_version=AG_UI_PROTOCOL_VERSION)
    changes: dict[str, deque[object]] = defaultdict(deque)
    for request in history:
        if isinstance(request, ModelRequest):
            for part in request.parts:
                if isinstance(part, ToolReturnPart):
                    metadata = part.metadata if isinstance(part.metadata, dict) else {}
                    changes[part.tool_call_id].append(metadata.get(ACTIVITY_PANEL_CHANGE))
    for message in dumped:
        if (
            isinstance(message, ToolMessage)
            and (pending := changes[message.tool_call_id])
            and (change := pending.popleft()) is not None
        ):
            message.metadata = {**(message.metadata or {}), ACTIVITY_PANEL_CHANGE: change}
    return MessagesSnapshotEvent(messages=dumped)


def build_run_input(request: RunRequest) -> RunAgentInput:
    run_id = request.run_id if request.run_id is not None else f"run-{uuid4().hex[:12]}"
    return RunAgentInput(
        thread_id=request.thread_id,
        run_id=run_id,
        state=request.state,
        messages=[UserMessage(id=f"user-{uuid4().hex[:12]}", content=request.prompt)],
        tools=[],
        context=[],
        forwarded_props={},
    )


@dataclass(kw_only=True)
class PyAGUIEventStream[AgentDepsT, OutputDataT](AGUIEventStream[AgentDepsT, OutputDataT]):
    """Translates Py internal capability events into AG-UI 1.0 ActivitySnapshotEvents."""

    panel_events: tuple[str, ...] = ()

    async def handle_event(self, event: NativeEvent) -> AsyncIterator[BaseEvent]:
        if isinstance(event, (CompactionStartEvent, CompactionEndEvent)):
            content: dict[str, object] = {"status": "started"}
            if isinstance(event, CompactionEndEvent):
                content = {"status": "finished", "handler": event.record.handler}
                if (event.record.metadata or {}).get("background"):
                    content["background"] = True
            yield ActivitySnapshotEvent(
                message_id=self.new_message_id(), activity_type="py.compaction", content=content
            )
            return
        async for item in super().handle_event(event):
            yield item

    async def handle_capability_event(
        self,
        event: CapabilityEvent,
    ) -> AsyncIterator[BaseEvent]:
        """Forward context usage and nested CodeMode tool activity as AG-UI activities."""
        if isinstance(event, ContextUsageMeasuredEvent):
            yield ActivitySnapshotEvent(
                message_id=self.new_message_id(),
                activity_type=ACTIVITY_CONTEXT_USAGE,
                content={
                    "usedTokens": event.used_tokens,
                    "windowTokens": event.window_tokens,
                    "fraction": event.fraction,
                    "resolved": event.resolved,
                },
            )
            return
        if isinstance(event, CodeModeToolActivityEvent):
            yield ActivitySnapshotEvent(
                message_id=self.new_message_id(),
                activity_type=ACTIVITY_CODE_MODE_TOOL,
                content={
                    "toolName": event.nested_tool_name,
                    "toolCallId": event.nested_tool_call_id,
                    "status": event.status,
                    "summary": event.summary,
                },
            )
            return
        if isinstance(event, PanelChangeEvent):
            yield ActivitySnapshotEvent(
                message_id=self.new_message_id(),
                activity_type=ACTIVITY_PANEL_CHANGE,
                content={
                    "toolCallId": event.outer_call_id,
                    "change": event.change.model_dump(mode="json"),
                },
            )
            return
        if not event.kind.startswith(self.panel_events):
            return
        yield ActivitySnapshotEvent(
            message_id=self.new_message_id(),
            activity_type="py.capability",
            content={"kind": event.kind},
        )


@dataclass(kw_only=True)
class PyAGUIAdapter[AgentDepsT, OutputDataT](AGUIAdapter[AgentDepsT, OutputDataT]):
    """AGUIAdapter subclass wiring PyAGUIEventStream for capability activity forwarding."""

    panel_events: tuple[str, ...] = ()

    def build_event_stream(
        self,
    ) -> UIEventStream[RunAgentInput, BaseEvent, AgentDepsT, OutputDataT]:
        """Return PyAGUIEventStream configured identically to AGUIAdapter defaults."""
        return PyAGUIEventStream(
            self.run_input,
            accept=self.accept,
            panel_events=self.panel_events,
            ag_ui_version=self.ag_ui_version,
            include_usage=self.include_usage,
            manage_system_prompt=self.manage_system_prompt,
            preserve_file_data=self.preserve_file_data,
        )
