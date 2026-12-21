"""Tool-effect lookup, fail-closed storage readers, and bounded outcome classification."""

import re
import sqlite3
from dataclasses import dataclass
from typing import Literal

from pydantic_ai.messages import ToolReturnPart
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    StepEvent,
    StepStore,
    ToolEffectRecord,
)

RECOVERY_RUN_ID_KEY = "py.recovery_run_id"
MAX_RECOVERED_CALLS = 16
MAX_NESTED_EFFECTS = 8
MAX_FAILURE_DETAIL_CHARS = 160

STORAGE_ERRORS: tuple[type[Exception], ...] = (
    sqlite3.Error,
    OSError,
    ValueError,
    KeyError,
    TypeError,
    RuntimeError,
)

CODE_MODE_CAVEAT = (
    "This is the outer script's recorded outcome. It is unknown which nested calls inside "
    "the script finished; available records are not a complete list of workspace changes."
)

_EXCEPTION_NAME_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Retry|Denied|Failed|Timeout))\b"
)
_CTOR_NAME_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\(")

type RecoveryKind = Literal["completed_unavailable", "failed", "unknown"]
type RecoveryOutcome = Literal["interrupted", "failed"]


@dataclass(frozen=True, slots=True)
class EffectClassification:
    """Verified recovery outcome, metadata tag, and model-visible summary for one tool call."""

    outcome: RecoveryOutcome
    recovery: RecoveryKind
    text: str


@dataclass(frozen=True, slots=True)
class RunEffectContext:
    """Preloaded step events, unresolved effects, and explicit call IDs for one run."""

    events: list[StepEvent]
    unresolved: list[ToolEffectRecord]
    explicit_call_ids: frozenset[str]
    confirmed: bool = True


def is_speculative_call_id(tool_call_id: str) -> bool:
    """Return True for speculative Code Mode tool call identifiers."""
    return "__spec_" in tool_call_id


def nested_parent_id(tool_call_id: str) -> tuple[str, int] | None:
    """Parse `<outer_id>__<positive_decimal_ordinal>` into `(outer_id, ordinal)`."""
    parent, separator, suffix = tool_call_id.rpartition("__")
    if len(separator) == 0 or len(parent) == 0 or not (suffix.isascii() and suffix.isdigit()):
        return None
    ordinal = int(suffix)
    return (parent, ordinal) if ordinal > 0 else None


async def safe_list_events(store: StepStore, run_id: str) -> tuple[list[StepEvent], bool]:
    """Read step events for `run_id`, returning `(events, readable)`."""
    try:
        return list(await store.list_events(run_id=run_id)), True
    except STORAGE_ERRORS:
        return [], False


async def safe_list_unresolved_effects(
    store: StepStore, run_id: str
) -> tuple[list[ToolEffectRecord], bool]:
    """Read unresolved tool effects for `run_id`, returning `(effects, readable)`."""
    try:
        return list(await store.list_unresolved_tool_effects(run_id=run_id)), True
    except STORAGE_ERRORS:
        return [], False


async def safe_latest_snapshot(
    store: StepStore,
    run_id: str,
    *,
    include_interrupted: bool,
) -> tuple[ContinuableSnapshot | None, bool]:
    """Read the latest snapshot for `run_id`, returning `(snapshot, corrupt)`."""
    try:
        return (
            await store.latest_snapshot(run_id=run_id, include_interrupted=include_interrupted),
            False,
        )
    except STORAGE_ERRORS:
        return None, True


async def lookup_effect(
    store: StepStore,
    run_id: str,
    tool_call_id: str,
    expected_tool_name: str | None = None,
) -> ToolEffectRecord | None:
    """Fetch and scope-validate a single tool-effect record, failing closed to None."""
    try:
        effect = await store.get_tool_effect(run_id=run_id, tool_call_id=tool_call_id)
    except STORAGE_ERRORS:
        return None
    if effect is None or effect.run_id != run_id or effect.tool_call_id != tool_call_id:
        return None
    if expected_tool_name is not None and effect.tool_name != expected_tool_name:
        return None
    return effect


def sanitize_failure_detail(summary: str | None, *, ui_visibility: str | None) -> str | None:
    """Extract only a bounded exception class name for public tools."""
    if ui_visibility not in (None, "public") or summary is None:
        return None
    text = summary.strip()
    match = _EXCEPTION_NAME_RE.match(text) or _CTOR_NAME_RE.match(text)
    if match is None:
        return None
    return match.group(1)[:MAX_FAILURE_DETAIL_CHARS]


def short_effect_status(effect: ToolEffectRecord | None) -> str:
    """Return a concise status phrase for one verified or missing tool effect."""
    if effect is not None and effect.status == "completed":
        return "completed (output unavailable)"
    if effect is not None and effect.status == "failed":
        return "failed"
    return "unknown"


def classify_effect(
    effect: ToolEffectRecord | None,
    *,
    ui_visibility: str | None,
    confirmed: bool = True,
) -> EffectClassification:
    """Classify one tool call's verified effect into neutral, bounded wording."""
    if not confirmed:
        return EffectClassification(
            outcome="interrupted",
            recovery="unknown",
            text=(
                "This tool started, but no result was saved. The earlier writer may still be "
                "running or may have been interrupted. Files or workspace state may already have "
                "changed; Py did not re-run it."
            ),
        )
    if effect is not None and effect.status == "completed":
        return EffectClassification(
            outcome="interrupted",
            recovery="completed_unavailable",
            text=(
                "This tool completed before the previous turn stopped, but its output was not "
                "recorded in the checkpoint. Inspect the current state before retrying; "
                "Py did not re-run it."
            ),
        )
    if effect is not None and effect.status == "failed":
        detail = sanitize_failure_detail(effect.effect_summary, ui_visibility=ui_visibility)
        detail_note = f" (Recorded failure: {detail})" if detail is not None else ""
        return EffectClassification(
            outcome="failed",
            recovery="failed",
            text=(
                f"This tool failed before the previous turn stopped{detail_note}. "
                "Inspect the current state before retrying; partial changes may remain "
                "and Py did not re-run it."
            ),
        )
    return EffectClassification(
        outcome="interrupted",
        recovery="unknown",
        text=(
            "This tool was interrupted with an unknown outcome before a result was saved. "
            "Files or workspace state may already have changed; Py did not re-run it. "
            "Inspect the current state before retrying."
        ),
    )


def _discover_nested_ids(outer_id: str, context: RunEffectContext) -> list[tuple[int, str]]:
    found: dict[int, str] = {}
    candidate_ids = [
        *(ev.tool_call_id for ev in context.events if ev.tool_call_id is not None),
        *(eff.tool_call_id for eff in context.unresolved),
    ]
    for cid in candidate_ids:
        if cid in context.explicit_call_ids or is_speculative_call_id(cid):
            continue
        parsed = nested_parent_id(cid)
        if parsed is not None and parsed[0] == outer_id and parsed[1] not in found:
            found[parsed[1]] = cid
    return sorted(found.items())


async def _nested_code_mode_notes(
    store: StepStore,
    run_id: str,
    outer_id: str,
    context: RunEffectContext,
) -> str:
    ordered = _discover_nested_ids(outer_id, context)
    if len(ordered) == 0:
        return ""
    shown = ordered[:MAX_NESTED_EFFECTS]
    omitted = len(ordered) - len(shown)
    notes: list[str] = []
    for ordinal, cid in shown:
        effect = await lookup_effect(store, run_id, cid)
        notes.append(f"step {ordinal}: {short_effect_status(effect)}")
    summary = f"\nRecorded nested steps: {'; '.join(notes)}."
    if omitted > 0:
        summary = f"{summary} ({omitted} additional nested step(s) omitted.)"
    return summary


async def classify_recovered_tool(
    store: StepStore,
    run_id: str,
    part: ToolReturnPart,
    context: RunEffectContext,
) -> EffectClassification:
    """Classify one newly synthesized ToolReturnPart using verified StepStore effects."""
    effect = (
        await lookup_effect(store, run_id, part.tool_call_id, expected_tool_name=part.tool_name)
        if context.confirmed
        else None
    )
    classified = classify_effect(
        effect, ui_visibility=part.ui_visibility, confirmed=context.confirmed
    )
    if part.tool_name != "run_code":
        return classified
    nested_note = (
        await _nested_code_mode_notes(store, run_id, part.tool_call_id, context)
        if context.confirmed
        else ""
    )
    return EffectClassification(
        outcome=classified.outcome,
        recovery=classified.recovery,
        text=f"{classified.text}\n{CODE_MODE_CAVEAT}{nested_note}",
    )
