"""Settled checkpoint discovery and pinned CheckpointRef resolution."""

import asyncio
from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, StepStore

from py_agent.protocol import CheckpointRef

META_RUN_KINDS: frozenset[str] = frozenset({"rename", "delete"})


def is_thread_deleted(records: list[RunRecord]) -> bool:
    """Return True when the thread's latest lifecycle tombstone marks it deleted."""
    deleted = False
    for record in records:
        kind = record.metadata.get("kind")
        if kind == "delete":
            deleted = True
        elif kind != "rename":
            deleted = False
    return deleted


def checkpoint_ref_from_snapshot(snapshot: ContinuableSnapshot) -> CheckpointRef:
    """Build an immutable CheckpointRef from a persisted complete snapshot."""
    return CheckpointRef(
        run_id=snapshot.run_id,
        step_index=snapshot.step_index,
        timestamp=snapshot.timestamp,
        idempotency_key=snapshot.idempotency_key,
    )


def _matches_checkpoint(snapshot: ContinuableSnapshot, checkpoint: CheckpointRef) -> bool:
    return (
        snapshot.run_id == checkpoint.run_id
        and snapshot.step_index == checkpoint.step_index
        and snapshot.timestamp == checkpoint.timestamp
        and snapshot.idempotency_key == checkpoint.idempotency_key
    )


async def _sorted_live_runs(store: StepStore, thread_id: str) -> list[RunRecord]:
    runs = await store.list_runs(conversation_id=thread_id)
    if not runs:
        return []
    runs.sort(key=lambda item: item.started_at)
    if is_thread_deleted(runs):
        return []
    return [record for record in runs if record.metadata.get("kind") not in META_RUN_KINDS]


def _has_run_response(messages: list[ModelMessage]) -> bool:
    if messages and isinstance(messages[-1], ModelRequest) and messages[-1].run_id is not None:
        run_id = messages[-1].run_id
        return any(isinstance(msg, ModelResponse) and msg.run_id == run_id for msg in messages)
    return any(isinstance(msg, ModelResponse) for msg in messages)


async def latest_settled_snapshot(store: StepStore, thread_id: str) -> ContinuableSnapshot | None:
    """Return the newest settled complete snapshot for a non-deleted thread."""
    for record in reversed(await _sorted_live_runs(store, thread_id)):
        snapshot = await store.latest_snapshot(run_id=record.run_id, include_interrupted=False)
        if snapshot is not None and (
            record.metadata.get("kind") is not None or _has_run_response(snapshot.messages)
        ):
            return snapshot
    return None


async def latest_checkpoint_ref(
    store: StepStore, thread_id: str, *, session_db: str | None = None
) -> CheckpointRef | None:
    """Return the exact CheckpointRef of a thread's latest settled snapshot, if any."""
    if session_db is not None and not await asyncio.to_thread(Path(session_db).is_file):
        return None
    snapshot = await latest_settled_snapshot(store, thread_id)
    return checkpoint_ref_from_snapshot(snapshot) if snapshot is not None else None


async def resolve_run_snapshot(
    store: StepStore, thread_id: str, run_id: str
) -> ContinuableSnapshot:
    """Resolve the latest complete snapshot for a specific run belonging to `thread_id`."""
    runs = await _sorted_live_runs(store, thread_id)
    if not any(record.run_id == run_id for record in runs):
        msg = "No matching checkpoint in this conversation."
        raise LookupError(msg)
    snapshot = await store.latest_snapshot(run_id=run_id, include_interrupted=False)
    if snapshot is None:
        msg = "No matching checkpoint in this conversation."
        raise LookupError(msg)
    return snapshot


async def resolve_checkpoint_snapshot(
    store: StepStore, thread_id: str, checkpoint: CheckpointRef
) -> ContinuableSnapshot:
    """Resolve an exact pinned CheckpointRef without ever falling back to a newer snapshot."""
    runs = await _sorted_live_runs(store, thread_id)
    if not any(record.run_id == checkpoint.run_id for record in runs):
        msg = "The selected checkpoint is no longer available."
        raise LookupError(msg)
    latest = await store.latest_snapshot(run_id=checkpoint.run_id, include_interrupted=False)
    if latest is not None and _matches_checkpoint(latest, checkpoint):
        return latest
    list_snapshots = getattr(store, "list_snapshots", None)
    if callable(list_snapshots):
        snapshots: list[ContinuableSnapshot] = await list_snapshots(
            run_id=checkpoint.run_id, include_interrupted=False
        )
        for candidate in reversed(snapshots):
            if _matches_checkpoint(candidate, checkpoint):
                return candidate
    msg = "The selected checkpoint is no longer available."
    raise LookupError(msg)
