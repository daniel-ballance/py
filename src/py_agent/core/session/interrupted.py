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

    async def save(self, store: StepStore, thread_id: str, prompt: str) -> None:
        if self.interrupted:
            runs = await store.list_runs(conversation_id=thread_id)
            snapshot = await store.latest_snapshot(run_id=runs[-1].run_id, include_interrupted=True)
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
        await save_interrupted_reply(store, thread_id, prompt, "".join(self.chunks))


async def save_interrupted_reply(store: StepStore, thread_id: str, prompt: str, text: str) -> bool:
    """Checkpoint the partial reply after its prompt.

    Step persistence only checkpoints a run once it has a model response, so a turn cancelled
    mid-stream may have saved its prompt (a later turn) or nothing at all (the first turn).
    """
    if len(text.strip()) == 0:
        return False
    history = list(await load_thread_history(store, thread_id) or [])
    if not history or not isinstance(history[-1], ModelRequest):
        history.append(ModelRequest(parts=[UserPromptPart(content=prompt)]))
    history.append(ModelResponse(parts=[TextPart(content=text)]))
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
    return True
