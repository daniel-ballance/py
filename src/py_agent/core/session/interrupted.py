"""Keep what a cancelled turn already streamed, so resume and the next turn both see it."""

from uuid import uuid4

from ag_ui.core import BaseEvent, EventType, TextMessageContentEvent
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, StepStore

from py_agent.core.session.store import load_thread_history


def track_partial_reply(chunks: list[str], event: BaseEvent) -> None:
    """Hold only the reply text streamed since the last settled tool boundary."""
    if isinstance(event, TextMessageContentEvent):
        chunks.append(event.delta)
    elif event.type in {EventType.RUN_STARTED, EventType.TOOL_CALL_RESULT}:
        chunks.clear()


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
