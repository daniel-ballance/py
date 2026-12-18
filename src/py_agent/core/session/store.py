"""SQLite StepPersistence helpers, history hydration, and manual compaction for Py sessions."""

from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    RunRecord,
    SqliteStepStore,
    StepStore,
    continue_run,
)

from py_agent.config import PySettings
from py_agent.protocol import CompactionSummary, SessionSummary

COMPACTED_TOOL_PLACEHOLDER = "[compacted tool result]"


def create_step_store(settings: PySettings) -> SqliteStepStore:
    """Create the SQLite StepPersistence store, creating parent directories if needed."""
    db_path = settings.resolved_session_db
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteStepStore(database=db_path)


async def load_thread_history(
    store: StepStore,
    thread_id: str,
) -> list[ModelMessage] | None:
    """Load the latest settled message history for a conversation thread."""
    runs = await store.list_runs(conversation_id=thread_id)
    if len(runs) == 0:
        return None
    for record in reversed(runs):
        try:
            return await continue_run(store, run_id=record.run_id)
        except LookupError:
            continue
    return None


def _compact_message_tool_returns(message: ModelMessage) -> tuple[ModelMessage, int]:
    if not isinstance(message, ModelRequest):
        return message, 0
    cleared = 0
    new_parts = []
    for part in message.parts:
        if isinstance(part, ToolReturnPart) and part.content != COMPACTED_TOOL_PLACEHOLDER:
            new_parts.append(replace(part, content=COMPACTED_TOOL_PLACEHOLDER))
            cleared += 1
        else:
            new_parts.append(part)
    if cleared == 0:
        return message, 0
    return replace(message, parts=new_parts), cleared


async def _persist_compacted_snapshot(
    store: StepStore,
    thread_id: str,
    messages: list[ModelMessage],
) -> None:
    run_id = f"py-compact-{uuid4().hex[:12]}"
    await store.register_run(
        RunRecord(
            run_id=run_id,
            conversation_id=thread_id,
            agent_name="py",
            metadata={"kind": "manual_compaction"},
        )
    )
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id=run_id,
            step_index=0,
            messages=messages,
            conversation_id=thread_id,
            agent_name="py",
            state="complete",
        )
    )


async def compact_thread_history(
    store: StepStore,
    thread_id: str,
    *,
    keep_recent_messages: int = 6,
) -> CompactionSummary:
    """Clear older tool return payloads while preserving recent messages and call/return pairs."""
    history = await load_thread_history(store, thread_id)
    if history is None or len(history) == 0:
        return CompactionSummary(
            thread_id=thread_id,
            messages_before=0,
            messages_after=0,
            cleared_tool_returns=0,
            compacted=False,
        )

    cutoff = max(0, len(history) - max(0, keep_recent_messages))
    cleared_total = 0
    compacted_messages: list[ModelMessage] = []
    for idx, msg in enumerate(history):
        if idx < cutoff:
            updated, cleared = _compact_message_tool_returns(msg)
            cleared_total += cleared
            compacted_messages.append(updated)
        else:
            compacted_messages.append(msg)

    if cleared_total == 0:
        return CompactionSummary(
            thread_id=thread_id,
            messages_before=len(history),
            messages_after=len(history),
            cleared_tool_returns=0,
            compacted=False,
        )

    await _persist_compacted_snapshot(store, thread_id, compacted_messages)
    return CompactionSummary(
        thread_id=thread_id,
        messages_before=len(history),
        messages_after=len(compacted_messages),
        cleared_tool_returns=cleared_total,
        compacted=True,
    )


async def summarize_sessions(store: StepStore) -> list[SessionSummary]:
    """Aggregate persisted runs into per-thread summaries sorted newest first."""
    runs = await store.list_runs()
    grouped: dict[str, list[tuple[str, datetime]]] = {}
    for record in runs:
        thread_id = record.conversation_id
        if thread_id is None:
            continue
        grouped.setdefault(thread_id, []).append((record.run_id, record.started_at))

    summaries: list[SessionSummary] = []
    for thread_id, entries in grouped.items():
        entries.sort(key=lambda item: item[1])
        last_run_id, last_started_at = entries[-1]
        summaries.append(
            SessionSummary(
                thread_id=thread_id,
                run_count=len(entries),
                last_run_id=last_run_id,
                last_started_at=last_started_at,
            )
        )
    epoch = datetime.fromtimestamp(0, tz=UTC)
    summaries.sort(
        key=lambda item: item.last_started_at if item.last_started_at is not None else epoch,
        reverse=True,
    )
    return summaries
