"""Py AG-UI 1.0 adapter enriching event streams with context usage and CodeMode activity."""

import asyncio
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from ag_ui.core import (
    ActivitySnapshotEvent,
    AssistantMessage,
    BaseEvent,
    CustomEvent,
    MessagesSnapshotEvent,
    RunAgentInput,
    TextMessageEndEvent,
    TextMessageStartEvent,
    ToolCallResultEvent,
    ToolMessage,
    UserMessage,
)
from pydantic import TypeAdapter
from pydantic_ai.messages import (
    SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
    CapabilityEvent,
    CompactionEndEvent,
    CompactionStartEvent,
    FunctionToolResultEvent,
    ModelMessage,
    NativeToolReturnPart,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    ToolReturnPart,
)
from pydantic_ai.ui import NativeEvent, UIEventStream
from pydantic_ai.ui.ag_ui import AGUIAdapter, AGUIEventStream
from pydantic_ai_harness.compaction import ContextUsageMeasuredEvent
lazy from pydantic_ai_harness.ask_user import AskUserRequest, AskUserRequestedEvent

from py_agent.core.agent import CodeModeToolActivityEvent
from py_agent.core.agent.activity import REPLAY_SUMMARIES, summarize_tool_call
from py_agent.core.agent.answer_policy import AnswerPolicyEvent
from py_agent.core.agent.code_group import edit_pairs, missing_path
from py_agent.core.session.answer_events import AnswerEventTracker, collect_sources, source_groups
from py_agent.core.session.prompt_replay import project_user_prompt
from py_agent.core.session.questions import InteractiveTurn
from py_agent.plugins.session import PanelChangeEvent
from py_agent.plugins.tool_activity import CODE_GROUP
from py_agent.plugins.workspace_files import expand_at_file_references
from py_agent.protocol import (
    ACTIVITY_CODE_MODE_TOOL,
    ACTIVITY_CODE_MODE_TOOL_IO,
    ACTIVITY_CONTEXT_USAGE,
    ACTIVITY_PANEL_CHANGE,
    EVENT_QUESTION,
    RECOVERY_METADATA_KEY,
    RunRequest,
)
from py_agent.protocol.sources import SOURCES, WebSource

AG_UI_PROTOCOL_VERSION = "1.0.0"
_RECOVERY_VALUES = frozenset({"completed_unavailable", "failed", "unknown"})


def _file_activities(metadata: dict[str, object]) -> list[dict[str, object]]:
    """Rebuild public filesystem activity from completed Code Mode checkpoints."""
    calls, returns = metadata.get("tool_calls"), metadata.get("tool_returns")
    if not isinstance(calls, dict) or not isinstance(returns, dict):
        return []
    rows: list[dict[str, object]] = []
    for key, call in calls.items():
        result = returns.get(key)
        if not isinstance(call, dict) or not isinstance(result, dict):
            continue
        name, args = call.get("tool_name"), call.get("args")
        if (
            name not in ("read_file", "edit_file", "write_file")
            or call.get("tool_kind") != f"file_system.{name}"
            or call.get("ui_visibility") not in (None, "public")
            or result.get("ui_visibility") not in (None, "public")
            or result.get("outcome") != "success"
            or not isinstance(args, dict)
            or not isinstance(args.get("path"), str)
        ):
            continue
        rows.append(
            {
                "summary": summarize_tool_call(name, {"path": args["path"]}),
                "toolCallId": key,
                "missing": missing_path(call.get("tool_kind"), args["path"], result.get("content")),
                "edits": edit_pairs(args) if name == "edit_file" else [],
            }
        )
    return rows


def _recovery_annotation(metadata: dict[str, object]) -> str | None:
    recovery = metadata.get(RECOVERY_METADATA_KEY)
    if isinstance(recovery, str) and recovery in _RECOVERY_VALUES:
        return recovery
    if metadata.get(SYNTHESIZED_TOOL_RETURN_METADATA_KEY) is True:
        return "unknown"
    return None


def _tool_annotations(part: ToolReturnPart) -> dict[str, object]:
    annotations: dict[str, object] = {}
    if not isinstance(part.metadata, dict) or part.ui_visibility not in (None, "public"):
        return annotations
    if (change := part.metadata.get(ACTIVITY_PANEL_CHANGE)) is not None:
        annotations[ACTIVITY_PANEL_CHANGE] = change
    if part.outcome != "success":
        annotations["py.tool_outcome"] = part.outcome
    if (recovery := _recovery_annotation(part.metadata)) is not None:
        annotations[RECOVERY_METADATA_KEY] = recovery
    if part.tool_name == "run_code":
        if CODE_GROUP in part.metadata:
            annotations[CODE_GROUP] = part.metadata[CODE_GROUP]
        summaries = part.metadata.get(REPLAY_SUMMARIES)
        rows = list(summaries) if isinstance(summaries, list) else []
        rows.extend(_file_activities(part.metadata))
        if rows:
            annotations[ACTIVITY_CODE_MODE_TOOL] = rows
    return annotations


def _collect_tool_annotations(history: list[ModelMessage]) -> dict[str, deque[dict[str, object]]]:
    changes: dict[str, deque[dict[str, object]]] = defaultdict(deque)
    for message in history:
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                changes[part.tool_call_id].append(_tool_annotations(part))
            elif isinstance(part, NativeToolReturnPart) and part.ui_visibility in (None, "public"):
                key = f"pyd_ai_builtin|{part.provider_name or ''}|{part.tool_call_id}"
                note: dict[str, object] = (
                    {"py.tool_outcome": part.outcome} if part.outcome != "success" else {}
                )
                changes[key].append(note)
    return changes


def dump_snapshot(history: list[ModelMessage] | None) -> MessagesSnapshotEvent:
    """Preserve app-authored card annotations without exposing the rest of tool metadata."""
    if history is None or len(history) == 0:
        return MessagesSnapshotEvent(messages=[])
    dumped = PyAGUIAdapter.dump_messages(history, ag_ui_version=AG_UI_PROTOCOL_VERSION)
    groups = source_groups(history)
    changes = _collect_tool_annotations(history)
    for message in dumped:
        if isinstance(message, UserMessage):
            project_user_prompt(message)
        if (
            isinstance(message, AssistantMessage)
            and message.content is not None
            and (answers := groups.get(message.content)) is not None
            and len(answers) > 0
            and (sources := answers.popleft())
        ):
            message.metadata = {**(message.metadata or {}), SOURCES: sources}
        if (
            isinstance(message, ToolMessage)
            and (pending := changes[message.tool_call_id])
            and (annotations := pending.popleft())
        ):
            message.metadata = {**(message.metadata or {}), **annotations}
    return MessagesSnapshotEvent(messages=dumped)


async def build_run_input(request: RunRequest, workspace: Path) -> RunAgentInput:
    prompt = request.prompt
    if request.file_references:
        prompt = await asyncio.to_thread(
            expand_at_file_references, prompt, workspace, references=request.file_references
        )
    run_id = request.run_id if request.run_id is not None else f"run-{uuid4().hex[:12]}"
    return RunAgentInput(
        thread_id=request.thread_id,
        run_id=run_id,
        state=request.state,
        messages=[request.user_message(prompt)],
        tools=[],
        context=[],
        forwarded_props={},
    )


@dataclass(kw_only=True)
class PyAGUIEventStream[AgentDepsT, OutputDataT](AGUIEventStream[AgentDepsT, OutputDataT]):
    """Translates Py internal capability events into AG-UI 1.0 ActivitySnapshotEvents."""

    panel_events: tuple[str, ...] = ()
    interaction: InteractiveTurn | None = None

    _sources: dict[str, WebSource] = field(default_factory=dict, init=False)
    _answers: AnswerEventTracker = field(default_factory=AnswerEventTracker, init=False)

    def _compaction_event(
        self, event: CompactionStartEvent | CompactionEndEvent
    ) -> ActivitySnapshotEvent:
        content: dict[str, object] = {"status": "started"}
        if isinstance(event, CompactionEndEvent):
            content = {"status": "finished", "handler": event.record.handler}
            if (event.record.metadata or {}).get("background"):
                content["background"] = True
        return ActivitySnapshotEvent(
            message_id=self.new_message_id(),
            activity_type="py.compaction",
            content=content,
            timestamp=self._get_timestamp(),
        )

    async def handle_event(self, event: NativeEvent) -> AsyncIterator[BaseEvent]:
        if isinstance(event, (CompactionStartEvent, CompactionEndEvent)):
            yield self._compaction_event(event)
            return
        if (disposition := self._answers.before_event(event)) is not None:
            disposition.timestamp = self._get_timestamp()
            yield disposition
        is_text_start = isinstance(event, PartStartEvent) and isinstance(event.part, TextPart)
        if isinstance(event, PartEndEvent) and isinstance(event.part, TextPart):
            collect_sources(event.part, self._sources)
        async for item in super().handle_event(event):
            if is_text_start and isinstance(item, TextMessageStartEvent):
                self._answers.on_text_start(item)
            if isinstance(item, TextMessageEndEvent) and self._sources:
                item.metadata = {**(item.metadata or {}), SOURCES: list(self._sources.values())}
                self._sources.clear()
            yield item

    async def handle_builtin_tool_return(
        self, part: NativeToolReturnPart
    ) -> AsyncIterator[BaseEvent]:
        """Expose non-success outcomes on built-in tool results for live/replay parity."""
        async for item in super().handle_builtin_tool_return(part):
            if isinstance(item, ToolCallResultEvent) and part.outcome != "success":
                item.metadata = {**(item.metadata or {}), "py.tool_outcome": part.outcome}
            yield item

    async def handle_function_tool_result(
        self, event: FunctionToolResultEvent
    ) -> AsyncIterator[BaseEvent]:
        """Expose the public outcome without forwarding private return metadata."""
        async for item in super().handle_function_tool_result(event):
            if isinstance(item, ToolCallResultEvent) and event.part.outcome != "success":
                item.metadata = {**(item.metadata or {}), "py.tool_outcome": event.part.outcome}
            if isinstance(item, ToolCallResultEvent) and event.part.tool_name == "run_code":
                group = _tool_annotations(event.part).get(CODE_GROUP)
                if group is not None:
                    item.metadata = {**(item.metadata or {}), CODE_GROUP: group}
            yield item

    def _code_mode_activities(
        self, event: CodeModeToolActivityEvent
    ) -> Iterator[ActivitySnapshotEvent]:
        """Emit live-only input or output first, on its own type, then the narrow saved row.

        PartialTurn and history read only the row type, so the live step can never be saved.
        """
        row = event.row
        if event.io is not None:
            yield ActivitySnapshotEvent(
                message_id=self.new_message_id(),
                activity_type=ACTIVITY_CODE_MODE_TOOL_IO,
                content={
                    "toolCallId": row.tool_call_id,
                    "status": row.status,
                    **event.io.model_dump(mode="json", exclude_defaults=True),
                },
            )
        path = row.card_args.get("path")
        yield ActivitySnapshotEvent(
            message_id=self.new_message_id(),
            activity_type=ACTIVITY_CODE_MODE_TOOL,
            content={
                **row.model_dump(exclude_defaults=True),
                "status": row.status,
                "parentCallId": row.parent,
                **({"path": path} if path is not None else {}),
            },
        )

    async def handle_capability_event(self, event: CapabilityEvent) -> AsyncIterator[BaseEvent]:
        """Forward context usage and nested CodeMode tool activity as AG-UI activities."""
        if isinstance(event, AnswerPolicyEvent):
            if (disposition := self._answers.on_policy(provisional=event.provisional)) is not None:
                yield disposition
            return
        if self.interaction is not None and isinstance(event, AskUserRequestedEvent):
            self.interaction.register(event.request)
            value = TypeAdapter(AskUserRequest).dump_python(event.request, mode="json")
            yield CustomEvent(name=EVENT_QUESTION, value=value)
            return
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
            for item in self._code_mode_activities(event):
                yield item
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
    interaction: InteractiveTurn | None = None

    def build_event_stream(
        self,
    ) -> UIEventStream[RunAgentInput, BaseEvent, AgentDepsT, OutputDataT]:
        """Return PyAGUIEventStream configured identically to AGUIAdapter defaults."""
        return PyAGUIEventStream(
            self.run_input,
            accept=self.accept,
            panel_events=self.panel_events,
            interaction=self.interaction,
            ag_ui_version=self.ag_ui_version,
            include_usage=self.include_usage,
            manage_system_prompt=self.manage_system_prompt,
            preserve_file_data=self.preserve_file_data,
        )
