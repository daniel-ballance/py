"""Read-only abandoned-run detection and provider-valid history reconstruction."""

import asyncio
import os
import subprocess
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Literal

from pydantic_ai.messages import (
    SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
    repair_messages,
)
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    RunRecord,
    StepStore,
    ToolEffectRecord,
    is_provider_valid,
)
from pydantic_ai_harness.step_persistence.conversations import process_running

RECOVERY_RUN_ID_KEY = "py.recovery_run_id"
_META_RUN_KINDS: frozenset[str] = frozenset({"rename", "delete"})


@dataclass(frozen=True, slots=True)
class _AbandonedEntry:
    run_id: str
    timestamp: datetime
    tool_names: tuple[str, ...]
    confirmed: bool
    excerpt: str | None = None


@dataclass(frozen=True, slots=True)
class _RunState:
    unresolved: list[ToolEffectRecord]
    latest: ContinuableSnapshot | None


def _has_unanswered_frontier(snapshot: ContinuableSnapshot | None) -> bool:
    return (
        snapshot is not None
        and snapshot.state == "interrupted"
        and not is_provider_valid(snapshot.messages)
    )


async def _writer_status(record: RunRecord) -> Literal["live", "confirmed_dead", "unconfirmed"]:
    raw = record.metadata.get("owner_pid")
    if raw is None or not (raw.isascii() and raw.isdigit()) or int(raw) <= 0:
        return "unconfirmed"
    pid = int(raw)
    if pid == os.getpid():
        return "live"
    try:
        alive = await asyncio.to_thread(process_running, pid, since=record.started_at)
    except OSError, ValueError, subprocess.SubprocessError:
        return "live"
    return "live" if alive else "confirmed_dead"


def _abandoned_summary(label: str, *, confirmed: bool, has_run_code: bool) -> str:
    unconfirmed = (
        "started, but no result was saved. "
        "The earlier writer may still be running or may have been interrupted."
    )
    status = "was interrupted before a result was saved." if confirmed else unconfirmed
    nested = " It is unknown which nested calls inside the script finished." if has_run_code else ""
    note = "Files or workspace state may already have changed; Py did not re-run it."
    return f"{label} {status}{nested} {note}"


def _recovery_response(entry: _AbandonedEntry, *, include_excerpt: bool) -> ModelResponse:
    names = entry.tool_names
    if len(names) == 0:
        label = "A previous tool call"
    elif len(names) == 1:
        label = f"A previous `{names[0]}` call"
    else:
        label = f"Previous tool calls ({', '.join(f'`{name}`' for name in names)})"
    summary = _abandoned_summary(label, confirmed=entry.confirmed, has_run_code="run_code" in names)
    suffix = (
        f" (saved prompt excerpt: {entry.excerpt})"
        if include_excerpt and entry.excerpt is not None
        else ""
    )
    text = f"[Py recovery] {summary} Check the workspace before retrying.{suffix}"
    return ModelResponse(
        parts=[TextPart(content=text)],
        timestamp=entry.timestamp,
        metadata={RECOVERY_RUN_ID_KEY: entry.run_id},
    )


def _rewrite_synthesized_request(
    message: ModelRequest, existing_ids: set[int], *, confirmed: bool
) -> tuple[ModelRequest, list[str]]:
    repaired_names: list[str] = []
    updated_parts: list[ModelRequestPart] = []
    changed = False
    for part in message.parts:
        if (
            isinstance(part, ToolReturnPart)
            and id(part) not in existing_ids
            and isinstance(part.metadata, dict)
            and bool(part.metadata.get(SYNTHESIZED_TOOL_RETURN_METADATA_KEY))
        ):
            repaired_names.append(part.tool_name)
            content = _abandoned_summary(
                f"`{part.tool_name}`",
                confirmed=confirmed,
                has_run_code=part.tool_name == "run_code",
            )
            updated_parts.append(
                replace(
                    part,
                    content=content,
                    outcome="interrupted",
                    metadata={SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True},
                )
            )
            changed = True
        else:
            updated_parts.append(part)
    return (replace(message, parts=updated_parts) if changed else message), repaired_names


def _repair_frontier_snapshot(
    snapshot: ContinuableSnapshot, unresolved: Sequence[ToolEffectRecord], *, confirmed: bool
) -> tuple[list[ModelMessage], tuple[str, ...]] | None:
    existing_ids = {
        id(part)
        for msg in snapshot.messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    }
    messages: list[ModelMessage] = []
    repaired_names: list[str] = []
    for msg in repair_messages(snapshot.messages, repair_last_response=True):
        if isinstance(msg, ModelRequest):
            updated, names = _rewrite_synthesized_request(msg, existing_ids, confirmed=confirmed)
            messages.append(updated)
            repaired_names.extend(names)
        else:
            messages.append(msg)
    if not is_provider_valid(messages):
        return None
    return messages, tuple(dict.fromkeys([*repaired_names, *(e.tool_name for e in unresolved)]))


def _has_run_response(messages: Sequence[ModelMessage]) -> bool:
    if len(messages) == 0:
        return False
    last = messages[-1]
    if isinstance(last, ModelRequest) and last.run_id is not None:
        return any(isinstance(msg, ModelResponse) and msg.run_id == last.run_id for msg in messages)
    return any(isinstance(msg, ModelResponse) for msg in messages)


async def _usable_complete_snapshot(
    store: StepStore, record: RunRecord, latest: ContinuableSnapshot | None
) -> ContinuableSnapshot | None:
    if latest is None:
        return None
    complete = (
        latest if latest.state == "complete" else await store.latest_snapshot(run_id=record.run_id)
    )
    if complete is None:
        return None
    if record.metadata.get("kind") is None and not _has_run_response(complete.messages):
        return None
    return complete


def _has_abandoned_failure(kinds: AbstractSet[str], state: _RunState) -> bool:
    return (
        "run_failed" in kinds
        and len(state.unresolved) > 0
        and _has_unanswered_frontier(state.latest)
    )


def _is_terminal_settled(kinds: AbstractSet[str], state: _RunState) -> bool:
    if "run_completed" in kinds:
        return True
    return "run_failed" in kinds and not _has_abandoned_failure(kinds, state)


async def _inspect_run(store: StepStore, record: RunRecord) -> tuple[bool | None, _RunState]:
    state = _RunState(
        unresolved=await store.list_unresolved_tool_effects(run_id=record.run_id),
        latest=await store.latest_snapshot(run_id=record.run_id, include_interrupted=True),
    )
    if len(state.unresolved) == 0 and not _has_unanswered_frontier(state.latest):
        return None, state
    kinds = {e.kind for e in await store.list_events(run_id=record.run_id)}
    if _is_terminal_settled(kinds, state):
        return None, state
    if _has_abandoned_failure(kinds, state):
        return True, state
    status = await _writer_status(record)
    if status != "confirmed_dead":
        return (None if status == "live" else False), state
    refreshed_kinds = {e.kind for e in await store.list_events(run_id=record.run_id)}
    refreshed = _RunState(
        unresolved=await store.list_unresolved_tool_effects(run_id=record.run_id),
        latest=await store.latest_snapshot(run_id=record.run_id, include_interrupted=True),
    )
    if _is_terminal_settled(refreshed_kinds, refreshed) or (
        len(refreshed.unresolved) == 0 and not _has_unanswered_frontier(refreshed.latest)
    ):
        return None, refreshed
    return True, refreshed


def _entry_for(record: RunRecord, state: _RunState, *, confirmed: bool) -> _AbandonedEntry:
    ts = (
        max(e.started_at for e in state.unresolved)
        if len(state.unresolved) > 0
        else record.started_at
    )
    raw = record.metadata.get("latest_prompt") or record.metadata.get("preview")
    excerpt = raw.strip() if raw is not None and len(raw.strip()) > 0 else None
    names = tuple(dict.fromkeys(e.tool_name for e in state.unresolved))
    return _AbandonedEntry(record.run_id, ts, names, confirmed, excerpt)


async def _recover_abandoned_run(
    store: StepStore, record: RunRecord, state: _RunState, *, confirmed: bool
) -> list[ModelMessage] | None:
    if state.latest is not None and _has_unanswered_frontier(state.latest):
        repaired = _repair_frontier_snapshot(state.latest, state.unresolved, confirmed=confirmed)
        if repaired is not None:
            messages, tool_names = repaired
            entry = _AbandonedEntry(record.run_id, state.latest.timestamp, tool_names, confirmed)
            return [*messages, _recovery_response(entry, include_excerpt=False)]
    complete = await _usable_complete_snapshot(store, record, state.latest)
    if complete is None:
        return None
    entry = _entry_for(record, state, confirmed=confirmed)
    return [*complete.messages, _recovery_response(entry, include_excerpt=False)]


def _with_pending(
    base_run_id: str, messages: list[ModelMessage], pending: Sequence[_AbandonedEntry]
) -> tuple[str, list[ModelMessage]]:
    messages.extend(_recovery_response(entry, include_excerpt=True) for entry in reversed(pending))
    return (pending[0].run_id if len(pending) > 0 else base_run_id), messages


def _anchor_only_history(pending: Sequence[_AbandonedEntry]) -> tuple[str, list[ModelMessage]]:
    ordered = list(reversed(pending))
    first = ordered[0]
    tail = (
        f"saved prompt excerpt: {first.excerpt}"
        if first.excerpt is not None
        else "prompt not saved"
    )
    lead = ModelRequest(
        parts=[UserPromptPart(content=f"[Interrupted turn — {tail}]", timestamp=first.timestamp)],
        timestamp=first.timestamp,
    )
    return ordered[-1].run_id, [
        lead,
        *(_recovery_response(e, include_excerpt=i > 0) for i, e in enumerate(ordered)),
    ]


def _content_runs(runs: Sequence[RunRecord], up_to_run_id: str | None) -> list[RunRecord] | None:
    selected = runs
    if up_to_run_id is not None:
        idx = next((i for i, r in enumerate(runs) if r.run_id == up_to_run_id), None)
        if idx is None:
            return None
        selected = runs[: idx + 1]
    return [r for r in selected if r.metadata.get("kind") not in _META_RUN_KINDS]


async def resolve_thread_history(
    store: StepStore, thread_id: str, *, up_to_run_id: str | None = None
) -> tuple[str, list[ModelMessage]] | None:
    """Resolve provider-valid thread history, recovering abandoned runs without writing."""
    runs = await store.list_runs(conversation_id=thread_id)
    content = _content_runs(runs, up_to_run_id) if len(runs) > 0 else None
    if content is None:
        return None
    pending: list[_AbandonedEntry] = []
    for record in reversed(content):
        confirmed, state = await _inspect_run(store, record)
        if confirmed is None:
            complete = await _usable_complete_snapshot(store, record, state.latest)
            if complete is not None:
                return _with_pending(record.run_id, list(complete.messages), pending)
            continue
        recovered = await _recover_abandoned_run(store, record, state, confirmed=confirmed)
        if recovered is not None:
            return _with_pending(record.run_id, recovered, pending)
        pending.append(_entry_for(record, state, confirmed=confirmed))
    return _anchor_only_history(pending) if len(pending) > 0 else None
