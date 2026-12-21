"""Frontier snapshot repair, unrepresented call discovery, and recovery notice builders."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TypeIs

from pydantic_ai.messages import (
    SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    repair_messages,
)
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    RunRecord,
    StepEvent,
    StepStore,
    ToolEffectRecord,
    is_provider_valid,
)

from py_agent.core.session.recovery_effects import (
    CODE_MODE_CAVEAT,
    MAX_RECOVERED_CALLS,
    RECOVERY_RUN_ID_KEY,
    RunEffectContext,
    classify_recovered_tool,
    is_speculative_call_id,
    lookup_effect,
    nested_parent_id,
    short_effect_status,
)
from py_agent.protocol import RECOVERY_METADATA_KEY


@dataclass(frozen=True, slots=True)
class AbandonedEntry:
    """Summary inputs for building a bounded `[Py recovery]` assistant response."""

    run_id: str
    timestamp: datetime
    tool_names: tuple[str, ...]
    confirmed: bool
    excerpt: str | None = None
    candidates: tuple[tuple[str, str | None], ...] = ()
    snapshot_corrupt: bool = False
    unreadable: bool = False
    omitted_calls: int = 0
    recovery_kind: str = "interrupted"


def _return_ids(messages: Sequence[ModelMessage]) -> frozenset[str]:
    return frozenset(
        part.tool_call_id
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    )


def represented_return_ids(
    messages: Sequence[ModelMessage], *, run_id: str | None = None
) -> frozenset[str]:
    """Return tool call IDs already represented by a ToolReturnPart in the target run."""
    if run_id is not None:
        matched = [
            msg for msg in messages if isinstance(msg, ModelRequest) and msg.run_id == run_id
        ]
        if len(matched) > 0:
            return _return_ids(matched)
    start = 0
    for idx, msg in enumerate(messages):
        if isinstance(msg, ModelRequest) and any(isinstance(p, UserPromptPart) for p in msg.parts):
            start = idx
    return _return_ids(messages[start:])


def collect_unrepresented_candidates(
    events: Sequence[StepEvent],
    unresolved: Sequence[ToolEffectRecord],
    *,
    represented_ids: frozenset[str],
) -> list[tuple[str, str | None]]:
    """Collect non-speculative tool calls not already represented in a complete snapshot."""
    discovered: dict[str, str | None] = {}
    pairs: list[tuple[str, str | None]] = [
        *((ev.tool_call_id, ev.tool_name) for ev in events if ev.tool_call_id is not None),
        *((eff.tool_call_id, eff.tool_name) for eff in unresolved),
    ]
    for cid, name in pairs:
        if is_speculative_call_id(cid) or cid in represented_ids:
            continue
        parsed = nested_parent_id(cid)
        if parsed is not None and parsed[0] in represented_ids:
            continue
        if cid not in discovered or (discovered[cid] is None and name is not None):
            discovered[cid] = name
    return [
        (cid, name)
        for cid, name in discovered.items()
        if (parsed := nested_parent_id(cid)) is None or parsed[0] not in discovered
    ]


def _is_newly_synthesized(part: object, existing_ids: set[int]) -> TypeIs[ToolReturnPart]:
    return (
        isinstance(part, ToolReturnPart)
        and id(part) not in existing_ids
        and isinstance(part.metadata, dict)
        and part.metadata.get(SYNTHESIZED_TOOL_RETURN_METADATA_KEY) is True
    )


def _drop_omitted_calls(
    messages: list[ModelMessage],
    omitted_ids: set[str],
    existing_ids: set[int],
) -> list[ModelMessage]:
    trimmed: list[ModelMessage] = []
    for msg in messages:
        if isinstance(msg, ModelResponse):
            parts = [
                p
                for p in msg.parts
                if not (isinstance(p, ToolCallPart) and p.tool_call_id in omitted_ids)
            ]
            if len(parts) > 0:
                trimmed.append(replace(msg, parts=parts))
        else:
            parts = [
                p
                for p in msg.parts
                if not (_is_newly_synthesized(p, existing_ids) and p.tool_call_id in omitted_ids)
            ]
            if len(parts) > 0:
                trimmed.append(replace(msg, parts=parts))
    return trimmed


@dataclass(frozen=True, slots=True)
class FrontierRecords:
    """Preloaded run records supplied to frontier snapshot repair."""

    events: list[StepEvent]
    unresolved: list[ToolEffectRecord]
    confirmed: bool


async def _build_replacements(
    store: StepStore,
    run_id: str,
    synthesized: list[ToolReturnPart],
    context: RunEffectContext,
    *,
    omitted_count: int,
) -> dict[int, ToolReturnPart]:
    replacements: dict[int, ToolReturnPart] = {}
    for idx, part in enumerate(synthesized):
        classified = await classify_recovered_tool(store, run_id, part, context)
        text = classified.text
        if omitted_count > 0 and idx == len(synthesized) - 1:
            text = f"{text}\n({omitted_count} additional interrupted tool call(s) omitted.)"
        metadata: dict[str, object] = {SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True}
        if classified.recovery != "unknown":
            metadata[RECOVERY_METADATA_KEY] = classified.recovery
        replacements[id(part)] = replace(
            part,
            content=text,
            outcome=classified.outcome,
            answered_by=None,
            retry=None,
            metadata=metadata,
        )
    return replacements


def _snapshot_ids(messages: Sequence[ModelMessage]) -> tuple[set[int], frozenset[str]]:
    existing_ids = {
        id(part)
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    }
    explicit_call_ids = frozenset(
        part.tool_call_id
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    )
    return existing_ids, explicit_call_ids


async def repair_frontier_snapshot(
    store: StepStore,
    record: RunRecord,
    snapshot: ContinuableSnapshot,
    records: FrontierRecords,
) -> tuple[list[ModelMessage], tuple[str, ...], int] | None:
    """Repair an interrupted frontier snapshot with explicit per-call recovery outcomes."""
    existing_ids, explicit_call_ids = _snapshot_ids(snapshot.messages)
    repaired = repair_messages(snapshot.messages, repair_last_response=True)
    synthesized = [
        part
        for msg in repaired
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if _is_newly_synthesized(part, existing_ids)
    ]
    omitted_count = max(0, len(synthesized) - MAX_RECOVERED_CALLS)
    if omitted_count > 0:
        omitted_ids = {part.tool_call_id for part in synthesized[MAX_RECOVERED_CALLS:]}
        repaired = _drop_omitted_calls(repaired, omitted_ids, existing_ids)
        synthesized = synthesized[:MAX_RECOVERED_CALLS]
    context = RunEffectContext(
        events=records.events,
        unresolved=records.unresolved,
        explicit_call_ids=explicit_call_ids,
        confirmed=records.confirmed,
    )
    replacements = await _build_replacements(
        store,
        record.run_id,
        synthesized,
        context,
        omitted_count=omitted_count,
    )
    reconciled: list[ModelMessage] = [
        replace(msg, parts=[replacements.get(id(p), p) for p in msg.parts])
        if isinstance(msg, ModelRequest)
        else msg
        for msg in repaired
    ]
    if not is_provider_valid(reconciled):
        return None
    names = tuple(
        dict.fromkeys(
            [*(p.tool_name for p in synthesized), *(e.tool_name for e in records.unresolved)]
        )
    )
    return reconciled, names, omitted_count


def _entry_label(names: tuple[str, ...]) -> str:
    if len(names) == 0:
        return "A previous tool call"
    if len(names) == 1:
        return f"A previous `{names[0]}` call"
    shown = ", ".join(f"`{name}`" for name in names[:MAX_RECOVERED_CALLS])
    return f"Previous tool calls ({shown})"


async def _candidate_detail_lines(store: StepStore, entry: AbandonedEntry) -> list[str]:
    if len(entry.candidates) == 0:
        return []
    lines: list[str] = []
    shown = entry.candidates[:MAX_RECOVERED_CALLS]
    omitted = len(entry.candidates) - len(shown)
    has_run_code = False
    for cid, tool_name in shown:
        effect = (
            await lookup_effect(store, entry.run_id, cid, expected_tool_name=tool_name)
            if entry.confirmed
            else None
        )
        name = tool_name if tool_name is not None else (effect.tool_name if effect else "tool")
        if name == "run_code":
            has_run_code = True
        lines.append(f"- {name}: {short_effect_status(effect)}")
    if omitted > 0:
        lines.append(f"({omitted} additional recorded tool call(s) omitted.)")
    if has_run_code:
        lines.append(CODE_MODE_CAVEAT)
    return lines


async def build_recovery_response(
    store: StepStore,
    entry: AbandonedEntry,
    *,
    include_excerpt: bool,
) -> ModelResponse:
    """Build a bounded `[Py recovery]` assistant response for an abandoned run."""
    unconfirmed = (
        "started, but no result was saved. "
        "The earlier writer may still be running or may have been interrupted."
    )
    status = "was interrupted before a result was saved." if entry.confirmed else unconfirmed
    nested = (
        " It is unknown which nested calls inside the script finished."
        if "run_code" in entry.tool_names
        else ""
    )
    note = "Files or workspace state may already have changed; Py did not re-run it."
    suffix = (
        f" (saved prompt excerpt: {entry.excerpt})"
        if include_excerpt and entry.excerpt is not None
        else ""
    )
    lead = (
        f"[Py recovery] {_entry_label(entry.tool_names)} {status}{nested} {note} "
        f"Check the workspace before retrying.{suffix}"
    )
    lines = [lead]
    if entry.snapshot_corrupt:
        lines.append("The saved checkpoint could not be read.")
    lines.extend(await _candidate_detail_lines(store, entry))
    if entry.omitted_calls > 0:
        lines.append(f"({entry.omitted_calls} additional interrupted tool call(s) omitted.)")
    if entry.unreadable:
        lines.append("Tool activity could not be fully verified from checkpoint records.")
    return ModelResponse(
        parts=[TextPart(content="\n".join(lines))],
        timestamp=entry.timestamp,
        metadata={
            RECOVERY_RUN_ID_KEY: entry.run_id,
            RECOVERY_METADATA_KEY: entry.recovery_kind,
        },
    )


def prompt_excerpt(record: RunRecord) -> str | None:
    """Extract a non-empty prompt excerpt stored on `record.metadata`, if any."""
    raw = record.metadata.get("latest_prompt") or record.metadata.get("preview")
    return raw.strip() if raw is not None and len(raw.strip()) > 0 else None
