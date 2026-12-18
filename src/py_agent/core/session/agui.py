"""Py AG-UI 1.0 adapter enriching event streams with context usage and CodeMode activity."""

from collections.abc import AsyncIterator

from ag_ui.core import ActivitySnapshotEvent, BaseEvent, RunAgentInput
from pydantic_ai.messages import CapabilityEvent
from pydantic_ai.ui import UIEventStream
from pydantic_ai.ui.ag_ui import AGUIAdapter, AGUIEventStream
from pydantic_ai_harness.compaction import ContextUsageMeasuredEvent

from py_agent.core.agent import CodeModeToolActivityEvent
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, ACTIVITY_CONTEXT_USAGE


class PyAGUIEventStream[AgentDepsT, OutputDataT](AGUIEventStream[AgentDepsT, OutputDataT]):
    """Translates Py internal capability events into AG-UI 1.0 ActivitySnapshotEvents."""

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


class PyAGUIAdapter[AgentDepsT, OutputDataT](AGUIAdapter[AgentDepsT, OutputDataT]):
    """AGUIAdapter subclass wiring PyAGUIEventStream for capability activity forwarding."""

    def build_event_stream(
        self,
    ) -> UIEventStream[RunAgentInput, BaseEvent, AgentDepsT, OutputDataT]:
        """Return PyAGUIEventStream configured identically to AGUIAdapter defaults."""
        return PyAGUIEventStream(
            self.run_input,
            accept=self.accept,
            ag_ui_version=self.ag_ui_version,
            include_usage=self.include_usage,
            manage_system_prompt=self.manage_system_prompt,
            preserve_file_data=self.preserve_file_data,
        )
