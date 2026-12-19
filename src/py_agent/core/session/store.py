"""SQLite StepPersistence helpers, history hydration, compaction, and branching forks."""

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from uuid import uuid4

from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    RunRecord,
    SqliteStepStore,
    StepStore,
    continue_run,
    fork_run,
)

from py_agent.config import PySettings
from py_agent.protocol import CompactionSummary, ForkResult, SessionSummary

COMPACTED_TOOL_PLACEHOLDER = "[compacted tool result]"
PY_GITIGNORE_CONTENT = "sessions.db*\nplans.db*\n*.db-wal\n*.db-shm\n"


def create_step_store(settings: PySettings) -> SqliteStepStore:
    """Create the SQLite StepPersistence store, ensuring .py/.gitignore ignores DB files."""
    db_path = settings.resolved_session_db
    db_path.parent.mkdir(parents=True, exist_ok=True)
    gitignore = db_path.parent / ".gitignore"
    if db_path.parent.name == ".py" and not gitignore.exists():
        gitignore.write_text(PY_GITIGNORE_CONTENT, encoding="utf-8")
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


@dataclass(slots=True, frozen=True)
class _SnapshotWrite:
    run_id: str
    thread_id: str
    messages: list[ModelMessage]
    metadata: dict[str, str]
    parent_run_id: str | None = None


async def _persist_snapshot(store: StepStore, spec: _SnapshotWrite) -> None:
    await store.register_run(
        RunRecord(
            run_id=spec.run_id,
            conversation_id=spec.thread_id,
            parent_run_id=spec.parent_run_id,
            agent_name="py",
            metadata=spec.metadata,
        )
    )
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id=spec.run_id,
            step_index=0,
            messages=spec.messages,
            conversation_id=spec.thread_id,
            parent_run_id=spec.parent_run_id,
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

    await _persist_snapshot(
        store,
        _SnapshotWrite(
            run_id=f"py-compact-{uuid4().hex[:12]}",
            thread_id=thread_id,
            messages=compacted_messages,
            metadata={"kind": "manual_compaction"},
        ),
    )
    return CompactionSummary(
        thread_id=thread_id,
        messages_before=len(history),
        messages_after=len(compacted_messages),
        cleared_tool_returns=cleared_total,
        compacted=True,
    )


async def _resolve_fork_source(
    store: StepStore,
    thread_id: str,
    run_id: str | None,
) -> tuple[str, list[ModelMessage]]:
    if run_id is not None:
        return run_id, await fork_run(store, run_id=run_id)
    runs = await store.list_runs(conversation_id=thread_id)
    for record in reversed(runs):
        try:
            return record.run_id, await fork_run(store, run_id=record.run_id)
        except LookupError:
            continue
    msg = f"No persisted checkpoint found to fork for session '{thread_id}'."
    raise LookupError(msg)


async def fork_thread_history(
    store: StepStore,
    thread_id: str,
    *,
    run_id: str | None = None,
    label: str | None = None,
) -> ForkResult:
    """Fork a persisted thread checkpoint into a new child thread with recorded lineage."""
    source_run_id, messages = await _resolve_fork_source(store, thread_id, run_id)
    new_thread_id = f"py-{uuid4().hex[:12]}"
    cleaned_label = label.strip() if label is not None and len(label.strip()) > 0 else None
    metadata: dict[str, str] = {
        "kind": "fork",
        "parent_thread_id": thread_id,
    }
    if cleaned_label is not None:
        metadata["label"] = cleaned_label

    await _persist_snapshot(
        store,
        _SnapshotWrite(
            run_id=f"py-fork-{uuid4().hex[:12]}",
            thread_id=new_thread_id,
            messages=messages,
            metadata=metadata,
            parent_run_id=source_run_id,
        ),
    )
    return ForkResult(
        thread_id=new_thread_id,
        parent_thread_id=thread_id,
        parent_run_id=source_run_id,
        label=cleaned_label,
        message_count=len(messages),
    )


_META_RUN_KINDS: frozenset[str] = frozenset({"rename", "delete"})


def _extract_lineage(records: list[RunRecord]) -> tuple[str | None, str | None, str | None]:
    parent_thread: str | None = None
    parent_run: str | None = None
    label: str | None = None
    for record in records:
        if parent_thread is None:
            candidate_parent = record.metadata.get("parent_thread_id")
            if candidate_parent is not None:
                parent_thread = candidate_parent
                parent_run = record.parent_run_id
        candidate_label = record.metadata.get("label")
        if candidate_label is not None and len(candidate_label.strip()) > 0:
            label = candidate_label.strip()
    return parent_thread, parent_run, label


def _is_thread_deleted(records: list[RunRecord]) -> bool:
    deleted = False
    for record in records:
        kind = record.metadata.get("kind")
        if kind == "delete":
            deleted = True
        elif kind != "rename":
            deleted = False
    return deleted


async def rename_thread(store: StepStore, thread_id: str, label: str) -> SessionSummary:
    """Persist a display name for a thread via a lightweight metadata RunRecord."""
    cleaned = label.strip()
    if len(cleaned) == 0:
        msg = "Session name must not be empty."
        raise ValueError(msg)
    await store.register_run(
        RunRecord(
            run_id=f"py-rename-{uuid4().hex[:12]}",
            conversation_id=thread_id,
            agent_name="py",
            metadata={"kind": "rename", "label": cleaned},
        )
    )
    for item in await summarize_sessions(store):
        if item.thread_id == thread_id:
            return item
    return SessionSummary(thread_id=thread_id, run_count=0, label=cleaned)


async def delete_thread(store: StepStore, thread_id: str) -> bool:
    """Hide a persisted thread from interactive session listings via a tombstone RunRecord."""
    runs = await store.list_runs(conversation_id=thread_id)
    if len(runs) == 0:
        return False
    await store.register_run(
        RunRecord(
            run_id=f"py-delete-{uuid4().hex[:12]}",
            conversation_id=thread_id,
            agent_name="py",
            metadata={"kind": "delete", "deleted": "true"},
        )
    )
    return True


async def summarize_sessions(store: StepStore) -> list[SessionSummary]:
    """Aggregate persisted runs into per-thread summaries with branch lineage."""
    runs = await store.list_runs()
    grouped: dict[str, list[RunRecord]] = {}
    for record in runs:
        thread_id = record.conversation_id
        if thread_id is None:
            continue
        grouped.setdefault(thread_id, []).append(record)

    summaries: list[SessionSummary] = []
    for thread_id, records in grouped.items():
        records.sort(key=lambda item: item.started_at)
        if _is_thread_deleted(records):
            continue
        content_runs = [r for r in records if r.metadata.get("kind") not in _META_RUN_KINDS]
        last = content_runs[-1] if len(content_runs) > 0 else records[-1]
        parent_thread, parent_run, label = _extract_lineage(records)
        summaries.append(
            SessionSummary(
                thread_id=thread_id,
                run_count=len(content_runs),
                last_run_id=last.run_id,
                last_started_at=last.started_at,
                parent_thread_id=parent_thread,
                parent_run_id=parent_run,
                label=label,
            )
        )
    epoch = datetime.fromtimestamp(0, tz=UTC)
    summaries.sort(
        key=lambda item: item.last_started_at if item.last_started_at is not None else epoch,
        reverse=True,
    )
    return summaries


async def list_persisted_sessions_readonly(settings: PySettings) -> list[SessionSummary]:
    """List persisted sessions without creating .py/ or initializing a new SQLite file."""
    db_path = settings.resolved_session_db
    if not db_path.is_file():
        return []
    store = SqliteStepStore(database=db_path)
    return await summarize_sessions(store)
