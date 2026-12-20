"""SQLite StepPersistence helpers, history hydration, compaction, and branching forks."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TypedDict, Unpack
from uuid import uuid4

from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.models import Model, infer_model
from pydantic_ai_harness.compaction import ClearToolResults, compact_now
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    RunRecord,
    SqliteStepStore,
    StepStore,
    continue_run,
    fork_run,
)

from py_agent.config import PySettings
from py_agent.config.paths import ensure_database_directory
from py_agent.core.agent.context import (
    COMPACTED_TOOL_PLACEHOLDER,
    SessionCompaction,
    build_compaction_capability,
)
from py_agent.core.agent.native_history import restore_history, restore_transcript
from py_agent.core.session.previews import SessionTitles, prompt_titles
from py_agent.plugins.builtin.recall_store import Log, inherit_log
from py_agent.plugins.session import SessionExtension
from py_agent.protocol import CompactionSummary, ForkResult, SessionSummary


def create_step_store(settings: PySettings) -> SqliteStepStore:
    """Create the SQLite StepPersistence store, ensuring .py/.gitignore ignores DB files."""
    db_path = settings.resolved_session_db
    ensure_database_directory(db_path)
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


def _tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]


@dataclass(slots=True, frozen=True)
class _SnapshotWrite:
    run_id: str
    thread_id: str
    messages: list[ModelMessage]
    metadata: dict[str, str]
    parent_run_id: str | None = None
    inherited: list[ModelMessage] | None = None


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
    checkpoints = [spec.messages]
    if spec.inherited is not None and spec.inherited is not spec.messages:
        checkpoints.insert(0, spec.inherited)
    for step, messages in enumerate(checkpoints):
        await store.save_snapshot(
            ContinuableSnapshot(
                run_id=spec.run_id,
                step_index=step,
                messages=messages,
                conversation_id=spec.thread_id,
                parent_run_id=spec.parent_run_id,
                agent_name="py",
                state="complete",
            )
        )


class _CompactionOptions(TypedDict, total=False):
    keep_recent_messages: int | None
    focus: str | None
    extensions: tuple[SessionExtension, ...]


async def compact_thread_history(
    store: StepStore,
    thread_id: str,
    *,
    model: Model | str,
    **options: Unpack[_CompactionOptions],
) -> CompactionSummary:
    """Run the same strategy as automatic compaction and commit only changed histories."""
    history = await load_thread_history(store, thread_id) or []
    if history:
        model = infer_model(model)
        history = await restore_history(store, history, model)
    keep_recent_messages = options.get("keep_recent_messages")
    extensions = options.get("extensions", ())
    strategy = build_compaction_capability()
    if keep_recent_messages is not None:
        recent = history[max(0, len(history) - max(0, keep_recent_messages)) :]
        strategy = ClearToolResults(
            keep_pairs=len(_tool_returns(recent)), placeholder=COMPACTED_TOOL_PLACEHOLDER
        )
    if extensions or keep_recent_messages is None:
        strategy = SessionCompaction(
            wrapped=strategy,
            extensions=extensions,
            store=store if keep_recent_messages is None else None,
        )
    compacted = (
        await compact_now(
            strategy, history, model=model, conversation_id=thread_id, focus=options.get("focus")
        )
        if history
        else history
    )
    if compacted != history:
        await _persist_snapshot(
            store,
            _SnapshotWrite(
                run_id=f"py-compact-{uuid4().hex[:12]}",
                thread_id=thread_id,
                messages=compacted,
                metadata={"kind": "manual_compaction"},
            ),
        )
    cleared = sum(p.content == COMPACTED_TOOL_PLACEHOLDER for p in _tool_returns(compacted))
    previous = sum(p.content == COMPACTED_TOOL_PLACEHOLDER for p in _tool_returns(history))
    return CompactionSummary(
        thread_id=thread_id,
        messages_before=len(history),
        messages_after=len(compacted),
        cleared_tool_returns=max(0, cleared - previous),
        compacted=compacted != history,
    )


async def _resolve_fork_source(
    store: StepStore,
    thread_id: str,
    run_id: str | None,
) -> tuple[str, list[ModelMessage]]:
    if run_id is not None:
        record = await store.get_run(run_id=run_id)
        if record is None or record.conversation_id != thread_id:
            msg = "No matching checkpoint in this conversation."
            raise LookupError(msg)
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
    initialize: Callable[[str, list[ModelMessage]], Awaitable[Log | None]],
) -> ForkResult:
    """Fork a persisted thread checkpoint into a new child thread with recorded lineage."""
    source_run_id, messages = await _resolve_fork_source(store, thread_id, run_id)
    new_thread_id = f"py-{uuid4().hex[:12]}"
    inherited = await restore_transcript(store, messages)
    log = await initialize(new_thread_id, messages)
    if log is not None:
        await inherit_log(log, thread_id, new_thread_id, inherited)
    cleaned_label = label.strip() if label is not None and len(label.strip()) > 0 else None
    metadata: dict[str, str] = {
        "kind": "fork",
        "parent_thread_id": thread_id,
    }
    metadata.update(prompt_titles(inherited))
    if cleaned_label is not None:
        metadata["label"] = cleaned_label

    await _persist_snapshot(
        store,
        _SnapshotWrite(
            run_id=f"py-fork-{uuid4().hex[:12]}",
            thread_id=new_thread_id,
            messages=messages,
            metadata=metadata,
            inherited=inherited if log is not None else None,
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


async def summarize_sessions(
    store: StepStore, *, previews: dict[str, str] | None = None, persist: bool = True
) -> list[SessionSummary]:
    """Aggregate persisted runs into per-thread summaries with branch lineage."""
    runs = await store.list_runs()
    titles = SessionTitles(store, runs, previews if previews is not None else {})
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
        preview, latest = await titles.resolve(content_runs)
        summaries.append(
            SessionSummary(
                thread_id=thread_id,
                run_count=len(content_runs),
                preview=preview,
                latest_prompt=latest,
                last_run_id=last.run_id,
                last_started_at=last.started_at,
                parent_thread_id=parent_thread,
                parent_run_id=parent_run,
                label=label,
            )
        )
    if persist:
        await titles.save()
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
    return await summarize_sessions(store, persist=False)
