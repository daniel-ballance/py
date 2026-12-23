"""Project one AG-UI stream or saved snapshot onto ACP session updates."""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from acp.experimental.v2 import schema as acp
from ag_ui.core import (
    ActivitySnapshotEvent,
    AssistantMessage,
    BaseEvent,
    DataSource,
    ImagePart,
    MessagesSnapshotEvent,
    ReasoningMessage,
    ReasoningMessageContentEvent,
    ReasoningMessageEndEvent,
    RunErrorEvent,
    RunFinishedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextPart,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
    ToolMessage,
    UserMessage,
)
from pydantic import ValidationError

from py_agent.interfaces.acp import nested
from py_agent.interfaces.acp.code_mode import run_code_result, run_code_title
from py_agent.interfaces.acp.nested import KINDS, result
from py_agent.interfaces.acp.web_search import WEB_TOOLS, web_search_result, web_title
from py_agent.plugins.recall_view import RECALL_TOOLS, without_recall_echoes
from py_agent.plugins.tool_activity import CODE_GROUP, CodeCall, CodeGroup
from py_agent.plugins.tool_io import LiveCall
from py_agent.protocol import (
    ACTIVITY_CODE_MODE_TOOL,
    ACTIVITY_CODE_MODE_TOOL_IO,
    ACTIVITY_CONTEXT_USAGE,
    ACTIVITY_PANEL_CHANGE,
    RECOVERY_METADATA_KEY,
    PanelChange,
)
from py_agent.protocol.sources import source_text

type Update = (
    acp.UserMessageUpdate
    | acp.AgentMessageChunk
    | acp.AgentMessageUpdate
    | acp.AgentThoughtChunk
    | acp.AgentThoughtUpdate
    | acp.SessionToolCallUpdate
    | acp.SessionPlanUpdate
    | acp.SessionPlanRemovedUpdate
    | acp.UsageUpdate
    | acp.SessionCompactionUpdate
    | acp.AvailableCommandsUpdate
    | acp.RunningSessionStateUpdate
    | acp.RequiresActionSessionStateUpdate
    | acp.IdleSessionStateUpdate
    | acp.ConfigOptionUpdate
    | acp.SessionReplayComplete
)


def tool(name: str, call_id: str, args: object, root: Path) -> acp.ToolCallUpdate:
    title = name
    locations: list[acp.ToolCallLocation] = []
    if name in WEB_TOOLS:
        title = web_title(name, args)
    elif name == "run_code":
        title = run_code_title(args)
    elif isinstance(args, dict):
        for key in ("command", "path", "pattern", "query"):
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                title = f"{name} {value.strip().splitlines()[0][:160]}"
                break
        path = args.get("path")
        if isinstance(path, str) and path:
            locations.append(acp.ToolCallLocation(path=str(root / path)))
    return acp.ToolCallUpdate(
        tool_call_id=call_id,
        name=name,
        title=title,
        kind=KINDS.get(name, "other"),
        raw_input=args,
        locations=locations,
    )


def _arguments(raw: str) -> object:
    try:
        return json.loads(raw or "{}")
    except ValueError, RecursionError:
        return raw


def _code_calls(group: object) -> list[CodeCall]:
    if group is None:
        return []
    try:
        return CodeGroup.model_validate(group).calls
    except ValidationError:
        return []


def _plan(change: object) -> Iterator[Update]:
    try:
        steps = PanelChange.model_validate(change).plan
    except ValidationError:
        return
    if steps is None:
        return
    if not steps:
        yield acp.SessionPlanRemovedUpdate(plan_id="py")
        return
    entries = [
        acp.PlanEntry(
            content=f"Blocked: {item.content}" if item.status == "blocked" else item.content,
            priority="medium",
            status="pending" if item.status == "blocked" else item.status,
        )
        for item in steps
    ]
    yield acp.SessionPlanUpdate(plan=acp.PlanUpdateItems(plan_id="py", entries=entries))


def usage(event: RunFinishedEvent | RunErrorEvent) -> acp.Usage | None:
    rows = event.usage
    if rows is None or not rows:
        return None
    inputs = sum(row.input_tokens or 0 for row in rows)
    outputs = sum(row.output_tokens or 0 for row in rows)
    return acp.Usage(
        input_tokens=inputs,
        output_tokens=outputs,
        total_tokens=inputs + outputs,
        thought_tokens=sum(row.reasoning_tokens or 0 for row in rows),
        cached_read_tokens=sum(row.cached_input_tokens or 0 for row in rows),
        cached_write_tokens=sum(row.cache_write_input_tokens or 0 for row in rows),
    )


@dataclass
class Projection:
    root: Path
    pending: dict[str, str] = field(default_factory=dict)
    arguments: dict[str, list[str]] = field(default_factory=dict)
    call_args: dict[str, object] = field(default_factory=dict)
    live: dict[str, LiveCall] = field(default_factory=dict)
    shown_children: set[str] = field(default_factory=set)
    compaction_id: str | None = None

    def event(self, event: BaseEvent) -> Iterator[Update]:
        match event:
            case TextMessageContentEvent(message_id=key, delta=text):
                yield acp.AgentMessageChunk(message_id=key, content=acp.TextContentBlock(text=text))
            case TextMessageEndEvent(message_id=key):
                if sources := source_text(event.metadata):
                    yield acp.AgentMessageChunk(
                        message_id=key, content=acp.TextContentBlock(text=sources)
                    )
                yield acp.AgentMessageUpdate(message_id=key)
            case ReasoningMessageContentEvent(message_id=key, delta=text):
                yield acp.AgentThoughtChunk(message_id=key, content=acp.TextContentBlock(text=text))
            case ReasoningMessageEndEvent(message_id=key):
                yield acp.AgentThoughtUpdate(message_id=key)
            case ActivitySnapshotEvent():
                yield from self.activity(event)
            case _:
                yield from self._tools(event)

    def _tools(self, event: BaseEvent) -> Iterator[Update]:
        match event:
            case ToolCallStartEvent(tool_call_id=key, tool_call_name=name):
                self.pending[key] = name
                self.arguments[key] = []
                self.call_args.pop(key, None)
                yield acp.SessionToolCallUpdate(
                    tool_call_id=key,
                    name=name,
                    title=name,
                    kind=KINDS.get(name, "other"),
                    status="pending",
                )
            case ToolCallArgsEvent(tool_call_id=key, delta=delta) if key in self.arguments:
                self.arguments[key].append(delta)
            case ToolCallEndEvent(tool_call_id=key) if key in self.pending:
                args = _arguments("".join(self.arguments.pop(key, [])))
                self.call_args[key] = args
                call = tool(self.pending[key], key, args, self.root)
                yield acp.SessionToolCallUpdate.model_validate(
                    {**call.model_dump(exclude_none=True), "status": "in_progress"}
                )
            case ToolCallResultEvent(tool_call_id=key):
                name = self.pending.pop(key, None)
                raw_args = self.arguments.pop(key, None)
                args = self.call_args.pop(key, None)
                if args is None and raw_args is not None:
                    args = _arguments("".join(raw_args))
                yield from self._completed(event, name=name, args=args)

    def activity(self, event: ActivitySnapshotEvent) -> Iterator[Update]:
        data = event.content
        match event.activity_type:
            case value if value == ACTIVITY_CONTEXT_USAGE:
                used, size = data.get("usedTokens"), data.get("windowTokens")
                if isinstance(used, int) and used >= 0 and isinstance(size, int) and size > 0:
                    yield acp.UsageUpdate(used=used, size=size)
            case value if value == ACTIVITY_PANEL_CHANGE:
                yield from _plan(data.get("change"))
            case value if value == ACTIVITY_CODE_MODE_TOOL_IO:
                key, live = data.get("toolCallId"), nested.live_call(data)
                if isinstance(key, str) and live is not None:
                    self.live[key] = live
            case value if value == ACTIVITY_CODE_MODE_TOOL:
                yield from self._nested(data)
            case "py.compaction":
                if data.get("status") == "started":
                    self.compaction_id = event.message_id
                    yield acp.SessionCompactionUpdate(
                        compaction_id=event.message_id, status="in_progress"
                    )
                elif self.compaction_id is not None:
                    yield acp.SessionCompactionUpdate(
                        compaction_id=self.compaction_id, status="completed"
                    )
                    self.compaction_id = None

    def _nested(self, data: dict[str, object]) -> Iterator[Update]:
        """Fill a child row with the live-only step that immediately preceded it, if any."""
        key, name, title = data.get("toolCallId"), data.get("toolName"), data.get("summary")
        if not isinstance(key, str) or not isinstance(name, str) or not isinstance(title, str):
            return
        live = self.live.pop(key, None)
        if data.get("status") == "started":
            self.pending[key] = name
            yield nested.started(data, name, title, self.root, live)
        elif data.get("status") in ("finished", "failed"):
            self.pending.pop(key, None)
            update = nested.finished(data, name, title, live)
            if update.raw_output is not None or bool(update.content):
                self.shown_children.add(key)
            yield update

    def _completed(
        self,
        event: ToolMessage | ToolCallResultEvent,
        *,
        name: str | None = None,
        args: object = None,
    ) -> Iterator[Update]:
        meta, content = event.metadata or {}, event.content
        group_calls = _code_calls(meta.get(CODE_GROUP))
        recalls = [row for row in group_calls if row.tool_name in RECALL_TOOLS]
        if isinstance(event, ToolMessage):
            for row in recalls:
                yield from self._nested(row.model_dump())
        error = event.error if isinstance(event, ToolMessage) else None
        recovery = meta.get(RECOVERY_METADATA_KEY)
        failed = recovery != "completed_unavailable" and (
            "py.tool_outcome" in meta or recovery in ("unknown", "failed")
        )
        if name == "web_search":
            yield web_search_result(event.tool_call_id, args, content, error, failed=failed)
            return
        if name == "run_code" or CODE_GROUP in meta:
            dedupe_calls = [
                row
                for row in group_calls
                if row.tool_name in RECALL_TOOLS or row.tool_call_id in self.shown_children
            ]
            for row in group_calls:
                self.shown_children.discard(row.tool_call_id)
            yield run_code_result(
                event.tool_call_id,
                content,
                dedupe_calls,
                error=error,
                failed=failed,
            )
            return
        if isinstance(content, str):
            content = without_recall_echoes(content, recalls)
        yield result(event.tool_call_id, content, error, failed=failed)

    def finish(self, status: str) -> Iterator[Update]:
        self.live.clear()
        self.arguments.clear()
        self.call_args.clear()
        self.shown_children.clear()
        for key in self.pending:
            yield acp.SessionToolCallUpdate(tool_call_id=key, status=status)
        if self.compaction_id is not None:
            yield acp.SessionCompactionUpdate(compaction_id=self.compaction_id, status=status)

    def replay(self, snapshot: MessagesSnapshotEvent) -> Iterator[Update]:
        """Project saved history, then mark its end so a client can tell it is complete."""
        for message in snapshot.messages:
            match message:
                case UserMessage():
                    yield _user_message(message)
                case AssistantMessage():
                    if message.content is not None and message.content:
                        text = message.content + source_text(message.metadata)
                        yield acp.AgentMessageUpdate(
                            message_id=message.id, content=[acp.TextContentBlock(text=text)]
                        )
                    for call in message.tool_calls or ():
                        self.pending[call.id] = call.function.name
                        args = _arguments(call.function.arguments)
                        self.call_args[call.id] = args
                        update = tool(call.function.name, call.id, args, self.root)
                        yield acp.SessionToolCallUpdate.model_validate(
                            {**update.model_dump(exclude_none=True), "status": "in_progress"}
                        )
                case ReasoningMessage():
                    yield acp.AgentThoughtUpdate(
                        message_id=message.id, content=[acp.TextContentBlock(text=message.content)]
                    )
                case ToolMessage():
                    name = self.pending.pop(message.tool_call_id, None)
                    args = self.call_args.pop(message.tool_call_id, None)
                    yield from self._completed(message, name=name, args=args)
                    yield from _plan((message.metadata or {}).get(ACTIVITY_PANEL_CHANGE))
        yield from self.finish("cancelled")
        yield acp.SessionReplayComplete()


def _user_message(message: UserMessage) -> acp.UserMessageUpdate:
    if isinstance(message.content, str):
        return acp.UserMessageUpdate(
            message_id=message.id, content=[acp.TextContentBlock(text=message.content)]
        )
    content = []
    for part in message.content:
        if isinstance(part, TextPart):
            content.append(acp.TextContentBlock(text=part.text))
        if isinstance(part, ImagePart) and isinstance(part.source, DataSource):
            content.append(
                acp.ImageContentBlock(data=part.source.value, mime_type=part.source.mime_type)
            )
    return acp.UserMessageUpdate(message_id=message.id, content=content)
