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

from py_agent.plugins.recall_view import HISTORY, READ, RECALL_TOOLS, SEARCH, without_recall_echoes
from py_agent.plugins.tool_activity import CODE_GROUP, CodeCall, CodeGroup
from py_agent.protocol import (
    ACTIVITY_CODE_MODE_TOOL,
    ACTIVITY_CONTEXT_USAGE,
    ACTIVITY_PANEL_CHANGE,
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
    | acp.SessionNotice
    | acp.AvailableCommandsUpdate
    | acp.RunningSessionStateUpdate
    | acp.RequiresActionSessionStateUpdate
    | acp.IdleSessionStateUpdate
    | acp.ConfigOptionUpdate
)

_KINDS = {
    "read_file": "read",
    "write_file": "edit",
    "edit_file": "edit",
    HISTORY: "search",
    SEARCH: "search",
    READ: "read",
    "grep": "search",
    "list_files": "search",
    "shell": "execute",
    "run_code": "execute",
    "web_search": "search",
    "web_fetch": "fetch",
}


def tool(name: str, call_id: str, args: object, root: Path) -> acp.ToolCallUpdate:
    title = name
    locations = []
    if isinstance(args, dict):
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
        kind=_KINDS.get(name, "other"),
        raw_input=args,
        locations=locations,
    )


def _arguments(raw: str) -> object:
    try:
        return json.loads(raw or "{}")
    except ValueError, RecursionError:
        return raw


def _result(
    call_id: str, content: object, error: str | None = None, *, failed: bool = False
) -> acp.SessionToolCallUpdate:
    text = content if isinstance(content, str) else ""
    if isinstance(content, list):
        text = "\n".join(item.text for item in content if isinstance(item, TextPart))
    return acp.SessionToolCallUpdate(
        tool_call_id=call_id,
        status="failed" if error is not None or failed else "completed",
        raw_output=error or text,
        content=[acp.ContentToolCallContent(content=acp.TextContentBlock(text=error or text))],
    )


def _recalls(group: object) -> list[CodeCall]:
    if group is None:
        return []
    try:
        rows = CodeGroup.model_validate(group).calls
    except ValidationError:
        return []
    return [row for row in rows if row.tool_name in RECALL_TOOLS]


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
                yield acp.SessionToolCallUpdate(
                    tool_call_id=key,
                    name=name,
                    title=name,
                    kind=_KINDS.get(name, "other"),
                    status="pending",
                )
            case ToolCallArgsEvent(tool_call_id=key, delta=delta) if key in self.arguments:
                self.arguments[key].append(delta)
            case ToolCallEndEvent(tool_call_id=key) if key in self.pending:
                args = _arguments("".join(self.arguments.pop(key, [])))
                call = tool(self.pending[key], key, args, self.root)
                yield acp.SessionToolCallUpdate.model_validate(
                    {**call.model_dump(exclude_none=True), "status": "in_progress"}
                )
            case ToolCallResultEvent(tool_call_id=key):
                self.pending.pop(key, None)
                self.arguments.pop(key, None)
                yield from self._completed(event)

    def activity(self, event: ActivitySnapshotEvent) -> Iterator[Update]:
        data = event.content
        match event.activity_type:
            case value if value == ACTIVITY_CONTEXT_USAGE:
                used, size = data.get("usedTokens"), data.get("windowTokens")
                if isinstance(used, int) and used >= 0 and isinstance(size, int) and size > 0:
                    yield acp.UsageUpdate(used=used, size=size)
            case value if value == ACTIVITY_PANEL_CHANGE:
                yield from _plan(data.get("change"))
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
        key, name, title = data.get("toolCallId"), data.get("toolName"), data.get("summary")
        if not isinstance(key, str) or not isinstance(name, str) or not isinstance(title, str):
            return
        if data.get("status") == "started":
            self.pending[key] = name
            path = data.get("path")
            locations = (
                [acp.ToolCallLocation(path=str(self.root / path))] if isinstance(path, str) else []
            )
            yield acp.SessionToolCallUpdate(
                locations=locations,
                tool_call_id=key,
                name=name,
                title=title,
                kind=_KINDS.get(name, "other"),
                status="in_progress",
            )
        elif data.get("status") == "finished":
            self.pending.pop(key, None)
            if name in RECALL_TOOLS:
                update = _result(key, data.get("cardOutput"))
                yield update.model_copy(update={"title": title, "name": name, "kind": _KINDS[name]})
            else:
                yield acp.SessionToolCallUpdate(tool_call_id=key, status="completed")

    def _completed(self, event: ToolMessage | ToolCallResultEvent) -> Iterator[Update]:
        meta, content = event.metadata or {}, event.content
        calls = _recalls(meta.get(CODE_GROUP))
        if isinstance(event, ToolMessage):
            for row in calls:
                yield from self._nested(row.model_dump())
        if isinstance(content, str):
            content = without_recall_echoes(content, calls)
        error = event.error if isinstance(event, ToolMessage) else None
        yield _result(event.tool_call_id, content, error, failed="py.tool_outcome" in meta)

    def finish(self, status: str) -> Iterator[Update]:
        for key in self.pending:
            yield acp.SessionToolCallUpdate(tool_call_id=key, status=status)
        if self.compaction_id is not None:
            yield acp.SessionCompactionUpdate(compaction_id=self.compaction_id, status=status)

    def replay(self, snapshot: MessagesSnapshotEvent) -> Iterator[Update]:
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
                        update = tool(call.function.name, call.id, args, self.root)
                        yield acp.SessionToolCallUpdate.model_validate(
                            {**update.model_dump(exclude_none=True), "status": "in_progress"}
                        )
                case ReasoningMessage():
                    yield acp.AgentThoughtUpdate(
                        message_id=message.id, content=[acp.TextContentBlock(text=message.content)]
                    )
                case ToolMessage():
                    self.pending.pop(message.tool_call_id, None)
                    yield from self._completed(message)
                    yield from _plan((message.metadata or {}).get(ACTIVITY_PANEL_CHANGE))
        yield from self.finish("cancelled")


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
