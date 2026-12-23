"""Idempotent crash reconciliation for abandoned session runs without re-executing tools."""

import copy
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart, repair_messages
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    RunRecord,
    StepStore,
    is_provider_valid,
)
from pydantic_ai_harness.step_persistence.recovery import RecoveryInspection, inspect_recovery

from py_agent.core.session.checkpoints import META_RUN_KINDS
from py_agent.core.session.writers import (
    AbandonedOwner,
    ClaimOutcome,
    PendingRecovery,
    WriterCoordinator,
    is_owner_live,
)
from py_agent.plugins.builtin.plan_session import PlanSession
from py_agent.plugins.session import SessionExtension
from py_agent.plugins.session_write import bind_write_permit
from py_agent.protocol import ConcurrentRunError

_OUTCOME_UNKNOWN_MESSAGE = "Tool execution was interrupted (outcome unknown after crash)."
_CLOCK_MARGIN = timedelta(seconds=5)


@dataclass(frozen=True, slots=True)
class RecoveryContext:
    """Stores, coordinator, and session extensions used during crash reconciliation."""

    fenced_store: StepStore
    raw_store: StepStore
    writers: WriterCoordinator
    instance_id: str
    extensions: tuple[SessionExtension, ...] = ()
    on_claim: Callable[[ClaimOutcome], None] | None = None


def _aware_utc(ts: datetime) -> datetime:
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)


def _candidate_runs(runs: list[RunRecord], abandoned: AbandonedOwner | None) -> list[RunRecord]:
    content = [record for record in runs if record.metadata.get("kind") not in META_RUN_KINDS]
    if not content:
        return []
    content.sort(key=lambda item: _aware_utc(item.started_at))
    if abandoned is not None and abandoned.claimed_at is not None:
        cutoff = _aware_utc(abandoned.claimed_at) - _CLOCK_MARGIN
        recent = [record for record in content if _aware_utc(record.started_at) >= cutoff]
        return recent or content[-1:]
    return content[-3:]


def _snapshot_to_repair(info: RecoveryInspection) -> ContinuableSnapshot | None:
    latest = info.latest
    if latest is None or latest.state != "interrupted":
        return None
    if info.settled is None:
        return latest
    latest_key = (latest.step_index, _aware_utc(latest.timestamp))
    settled_key = (info.settled.step_index, _aware_utc(info.settled.timestamp))
    return latest if latest_key > settled_key else None


def _annotate_synthesized_returns(messages: list[ModelMessage]) -> None:
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if not isinstance(part, ToolReturnPart):
                continue
            meta = part.metadata if isinstance(part.metadata, dict) else {}
            if meta.get("pydantic_ai_synthesized_tool_return") is True:
                part.content = _OUTCOME_UNKNOWN_MESSAGE
                part.outcome = "interrupted"
                part.metadata = {
                    **meta,
                    "py.tool_outcome": "interrupted",
                    "py.outcome_unknown_after_crash": True,
                }


async def reconcile_interrupted_thread(
    ctx: RecoveryContext,
    thread_id: str,
    *,
    abandoned: AbandonedOwner | None,
    pending: PendingRecovery | None,
) -> int:
    """Repair interrupted snapshots left by an abandoned writer without invoking tools or models."""
    _ = pending
    runs = await ctx.raw_store.list_runs(conversation_id=thread_id)
    repaired_count = 0
    for run in _candidate_runs(runs, abandoned):
        info = await inspect_recovery(store=ctx.raw_store, run_id=run.run_id)
        latest = _snapshot_to_repair(info)
        if latest is None:
            continue
        repaired = repair_messages(copy.deepcopy(latest.messages), repair_last_response=True)
        if not is_provider_valid(repaired):
            msg = f"Recovered history for run '{run.run_id}' is not provider-valid."
            raise RuntimeError(msg)
        _annotate_synthesized_returns(repaired)
        for extension in ctx.extensions:
            if isinstance(extension, PlanSession):
                await extension.stamp_current_plan(thread_id, repaired)
        key = f"py-recover:{run.run_id}:{latest.step_index}:{latest.timestamp.isoformat()}"
        await ctx.fenced_store.save_snapshot(
            ContinuableSnapshot(
                run_id=run.run_id,
                step_index=latest.step_index,
                messages=repaired,
                conversation_id=thread_id,
                parent_run_id=latest.parent_run_id,
                agent_name=latest.agent_name or "py",
                state="complete",
                idempotency_key=key,
            )
        )
        repaired_count += 1
    return repaired_count


async def recover_if_abandoned(ctx: RecoveryContext, thread_id: str) -> None:
    """Reconcile an idle thread with an abandoned owner or pending recovery marker."""
    owner = await ctx.writers.inspect_owner(thread_id)
    if owner is not None and owner.is_active:
        if await is_owner_live(owner):
            return
    elif not await ctx.writers.has_pending_recovery(thread_id):
        return
    try:
        outcome = await ctx.writers.claim(thread_id, instance_id=ctx.instance_id, kind="recovery")
    except ConcurrentRunError:
        return
    permit = outcome.permit
    try:
        if ctx.on_claim is not None:
            ctx.on_claim(outcome)
        if outcome.needs_recovery:
            with bind_write_permit(permit):
                await reconcile_interrupted_thread(
                    ctx,
                    thread_id,
                    abandoned=outcome.abandoned,
                    pending=outcome.pending_recovery,
                )
            await ctx.writers.clear_pending_recovery(permit)
    finally:
        await ctx.writers.release(permit, clear_pending=True)
