"""Read-only abandoned-run detection and explicit tool-outcome history reconciliation."""

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    UserPromptPart,
)
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    RunRecord,
    StepEvent,
    StepStore,
    ToolEffectRecord,
    is_provider_valid,
)
from pydantic_ai_harness.step_persistence.conversations import process_running

from py_agent.core.agent.ownership import is_active_run, owner_state
from py_agent.core.session.recovery_effects import (
    RECOVERY_RUN_ID_KEY,
    safe_latest_snapshot,
    safe_list_events,
    safe_list_unresolved_effects,
)
from py_agent.core.session.recovery_repair import (
    AbandonedEntry,
    FrontierRecords,
    build_recovery_response,
    collect_unrepresented_candidates,
    prompt_excerpt,
    repair_frontier_snapshot,
    represented_return_ids,
)

_META_RUN_KINDS: frozenset[str] = frozenset(
    {"rename", "delete", "session_titles", "compaction_source"}
)
_SETTLED_RUN_KINDS: frozenset[str] = frozenset({"interrupted", "manual_compaction", "fork"})


@dataclass(frozen=True, slots=True)
class _RunState:
    unresolved: list[ToolEffectRecord]
    latest: ContinuableSnapshot | None
    events: list[StepEvent]
    snapshot_corrupt: bool
    unreadable: bool
    unrepresented: list[tuple[str, str | None]]


def _has_unanswered_frontier(snapshot: ContinuableSnapshot | None) -> bool:
    return (
        snapshot is not None
        and snapshot.state == "interrupted"
        and not is_provider_valid(snapshot.messages)
    )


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
    if latest.state == "complete":
        complete = latest
    else:
        complete, _ = await safe_latest_snapshot(store, record.run_id, include_interrupted=False)
    if complete is None:
        return None
    if record.metadata.get("kind") is None and not _has_run_response(complete.messages):
        return None
    return complete


def _has_abandoned_failure(kinds: AbstractSet[str], state: _RunState) -> bool:
    return "run_failed" in kinds and _has_unanswered_frontier(state.latest)


def _is_terminal_settled(kinds: AbstractSet[str], state: _RunState) -> bool:
    if "run_completed" in kinds:
        return True
    return "run_failed" in kinds and not _has_abandoned_failure(kinds, state)


def _needs_recovery(state: _RunState) -> bool:
    return (
        state.snapshot_corrupt
        or state.unreadable
        or len(state.unresolved) > 0
        or _has_unanswered_frontier(state.latest)
        or len(state.unrepresented) > 0
    )


async def _read_run_state(store: StepStore, run_id: str) -> tuple[_RunState, set[str]]:
    unresolved, unresolved_ok = await safe_list_unresolved_effects(store, run_id)
    latest, snap_corrupt = await safe_latest_snapshot(store, run_id, include_interrupted=True)
    events, events_ok = await safe_list_events(store, run_id)
    if latest is None or _has_unanswered_frontier(latest):
        represented: frozenset[str] = frozenset()
    else:
        represented = represented_return_ids(latest.messages, run_id=run_id)
    unrepresented = (
        []
        if _has_unanswered_frontier(latest)
        else collect_unrepresented_candidates(events, unresolved, represented_ids=represented)
    )
    state = _RunState(
        unresolved=unresolved,
        latest=latest,
        events=events,
        snapshot_corrupt=snap_corrupt,
        unreadable=not events_ok or not unresolved_ok,
        unrepresented=unrepresented,
    )
    return state, {ev.kind for ev in events}


async def _inspect_run(store: StepStore, record: RunRecord) -> tuple[bool | None, _RunState]:
    if record.metadata.get("kind") in _SETTLED_RUN_KINDS:
        latest, snap_corrupt = await safe_latest_snapshot(
            store, record.run_id, include_interrupted=False
        )
        return None, _RunState(
            unresolved=[],
            latest=latest,
            events=[],
            snapshot_corrupt=snap_corrupt,
            unreadable=False,
            unrepresented=[],
        )
    state, kinds = await _read_run_state(store, record.run_id)
    if (
        not _needs_recovery(state)
        or _is_terminal_settled(kinds, state)
        or is_active_run(record.run_id)
    ):
        return None, state
    if _has_abandoned_failure(kinds, state):
        return True, state
    status = await owner_state(record, probe=process_running)
    if status != "gone":
        return (None if status == "active" else False), state
    refreshed, refreshed_kinds = await _read_run_state(store, record.run_id)
    if _is_terminal_settled(refreshed_kinds, refreshed) or not _needs_recovery(refreshed):
        return None, refreshed
    return True, refreshed


def _entry_for(record: RunRecord, state: _RunState, *, confirmed: bool) -> AbandonedEntry:
    ts = (
        max(e.started_at for e in state.unresolved)
        if len(state.unresolved) > 0
        else record.started_at
    )
    names = tuple(
        dict.fromkeys(
            [
                *(e.tool_name for e in state.unresolved),
                *(name for _, name in state.unrepresented if name is not None),
            ]
        )
    )
    return AbandonedEntry(
        run_id=record.run_id,
        timestamp=ts,
        tool_names=names,
        confirmed=confirmed,
        excerpt=prompt_excerpt(record),
        candidates=tuple(state.unrepresented),
        snapshot_corrupt=state.snapshot_corrupt,
        unreadable=state.unreadable,
        recovery_kind="missing_checkpoint",
    )


async def _recover_abandoned_run(
    store: StepStore, record: RunRecord, state: _RunState, *, confirmed: bool
) -> list[ModelMessage] | None:
    if state.latest is not None and _has_unanswered_frontier(state.latest):
        repaired = await repair_frontier_snapshot(
            store,
            record,
            state.latest,
            FrontierRecords(
                events=state.events,
                unresolved=state.unresolved,
                confirmed=confirmed,
            ),
        )
        if repaired is not None:
            messages, tool_names, omitted = repaired
            entry = AbandonedEntry(
                run_id=record.run_id,
                timestamp=state.latest.timestamp,
                tool_names=tool_names,
                confirmed=confirmed,
                unreadable=state.unreadable,
                omitted_calls=omitted,
                recovery_kind="interrupted",
            )
            return [*messages, await build_recovery_response(store, entry, include_excerpt=False)]
    complete = await _usable_complete_snapshot(store, record, state.latest)
    if complete is None:
        return None
    entry = _entry_for(record, state, confirmed=confirmed)
    return [*complete.messages, await build_recovery_response(store, entry, include_excerpt=False)]


async def _with_pending(
    store: StepStore,
    base_run_id: str,
    messages: list[ModelMessage],
    pending: Sequence[AbandonedEntry],
) -> tuple[str, list[ModelMessage]]:
    responses = [
        await build_recovery_response(store, entry, include_excerpt=True)
        for entry in reversed(pending)
    ]
    return (pending[0].run_id if len(pending) > 0 else base_run_id), [*messages, *responses]


async def _anchor_only_history(
    store: StepStore, pending: Sequence[AbandonedEntry]
) -> tuple[str, list[ModelMessage]]:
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
    responses = [
        await build_recovery_response(store, entry, include_excerpt=i > 0)
        for i, entry in enumerate(ordered)
    ]
    return ordered[-1].run_id, [lead, *responses]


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
    pending: list[AbandonedEntry] = []
    for record in reversed(content):
        confirmed, state = await _inspect_run(store, record)
        if confirmed is None:
            complete = await _usable_complete_snapshot(store, record, state.latest)
            if complete is not None:
                return await _with_pending(store, record.run_id, list(complete.messages), pending)
            continue
        recovered = await _recover_abandoned_run(store, record, state, confirmed=confirmed)
        if recovered is not None:
            return await _with_pending(store, record.run_id, recovered, pending)
        pending.append(_entry_for(record, state, confirmed=confirmed))
    return await _anchor_only_history(store, pending) if len(pending) > 0 else None


__all__ = ["RECOVERY_RUN_ID_KEY", "resolve_thread_history"]
