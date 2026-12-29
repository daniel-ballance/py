"""Keep what a cancelled turn already streamed, so resume and the next turn both see it."""

from dataclasses import dataclass, field, replace
from uuid import uuid4

from ag_ui.core import (
    ActivitySnapshotEvent,
    BaseEvent,
    TextMessageContentEvent,
    ToolCallResultEvent,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
    repair_messages,
)
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, StepStore

from py_agent.core.agent.code_group import Script
from py_agent.core.session.store import load_thread_history
from py_agent.plugins.tool_activity import CODE_GROUP, CodeCall
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL

_META_RUN_KINDS: frozenset[str] = frozenset({"rename", "delete"})


async def _latest_content_run(store: StepStore, thread_id: str) -> RunRecord | None:
    runs = await store.list_runs(conversation_id=thread_id)
    for record in reversed(runs):
        if record.metadata.get("kind") not in _META_RUN_KINDS:
            return record
    return None


async def _resolve_target_run(store: StepStore, thread_id: str, run_id: str | None) -> str | None:
    if run_id is not None:
        return run_id
    latest = await _latest_content_run(store, thread_id)
    return latest.run_id if latest is not None else None


@dataclass
class PartialTurn:
    """Keep the last assistant fragment and only scripts still awaiting results."""

    chunks: list[str] = field(default_factory=list)
    scripts: dict[str, Script] = field(default_factory=dict)
    interrupted: dict[str, dict[str, object]] = field(default_factory=dict)

    def observe(self, event: BaseEvent) -> None:
        if isinstance(event, TextMessageContentEvent):
            self.chunks.append(event.delta)
        elif (
            isinstance(event, ActivitySnapshotEvent)
            and event.activity_type == ACTIVITY_CODE_MODE_TOOL
        ):
            row = CodeCall.model_validate(event.content)
            self.scripts.setdefault(row.parent, Script()).calls[row.tool_call_id] = row
        elif isinstance(event, ToolCallResultEvent):
            self.chunks.clear()
            script = self.scripts.pop(event.tool_call_id, None)
            metadata = event.metadata or {}
            if script is not None and metadata.get("py.tool_outcome") == "interrupted":
                group = script.group(interrupted=True)
                self.interrupted[event.tool_call_id] = group
                event.metadata = {**metadata, CODE_GROUP: group}

    async def save(
        self,
        store: StepStore,
        thread_id: str,
        prompt: str,
        *,
        run_id: str | None = None,
    ) -> None:
        if self.interrupted:
            target = await _resolve_target_run(store, thread_id, run_id)
            snapshot = (
                await store.latest_snapshot(run_id=target, include_interrupted=True)
                if target is not None
                else None
            )
            if snapshot is not None and snapshot.state == "interrupted":
                messages = repair_messages(snapshot.messages)
                matched = [
                    p
                    for p in messages[-1].parts
                    if isinstance(p, ToolReturnPart) and p.tool_call_id in self.interrupted
                ]
                if matched:
                    for part in matched:
                        part.metadata = {CODE_GROUP: self.interrupted[part.tool_call_id]}
                    await store.save_snapshot(
                        replace(snapshot, messages=messages, state="complete", idempotency_key=None)
                    )
        await save_interrupted_reply(store, thread_id, prompt, "".join(self.chunks), run_id=run_id)


async def _save_reply_run(store: StepStore, thread_id: str, history: list[ModelMessage]) -> None:
    run_id = f"py-interrupted-{uuid4().hex[:12]}"
    await store.register_run(
        RunRecord(
            run_id=run_id,
            conversation_id=thread_id,
            agent_name="py",
            metadata={"kind": "interrupted"},
        )
    )
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id=run_id,
            step_index=0,
            messages=history,
            conversation_id=thread_id,
            agent_name="py",
            state="complete",
        )
    )


def _interrupted_text(snapshot: ContinuableSnapshot | None) -> str | None:
    if snapshot is None or snapshot.state != "complete" or len(snapshot.messages) == 0:
        return None
    last = snapshot.messages[-1]
    if not isinstance(last, ModelResponse) or last.state != "interrupted":
        return None
    return "".join(part.content for part in last.parts if isinstance(part, TextPart)).strip()


def _holds_finished_reply(snapshot: ContinuableSnapshot, text: str) -> bool:
    """Tell whether cancellation arrived after the run had already stored its whole reply."""
    last = snapshot.messages[-1] if snapshot.messages else None
    return isinstance(last, ModelResponse) and text == "".join(
        part.content for part in last.parts if isinstance(part, TextPart)
    )


async def save_interrupted_reply(
    store: StepStore,
    thread_id: str,
    prompt: str,
    text: str,
    *,
    run_id: str | None = None,
) -> bool:
    """Checkpoint the partial reply after its prompt when frontier capture did not save it."""
    stripped = text.strip()
    if len(stripped) == 0:
        return False
    target = await _resolve_target_run(store, thread_id, run_id)
    snapshot = (
        await store.latest_snapshot(run_id=target, include_interrupted=True)
        if target is not None
        else None
    )
    if snapshot is not None and snapshot.state == "interrupted":
        return False
    if run_id is not None and snapshot is not None and _holds_finished_reply(snapshot, text):
        return False
    persisted = _interrupted_text(snapshot)
    if persisted == stripped:
        return False
    if persisted is not None and run_id is not None and snapshot is not None:
        history = [*snapshot.messages[:-1], ModelResponse(parts=[TextPart(content=text)])]
        await _save_reply_run(store, thread_id, history)
        return True
    history = list(await load_thread_history(store, thread_id) or [])
    if len(history) == 0 or not isinstance(history[-1], ModelRequest):
        history.append(ModelRequest(parts=[UserPromptPart(content=prompt)]))
    history.append(ModelResponse(parts=[TextPart(content=text)]))
    await _save_reply_run(store, thread_id, history)
    return True
