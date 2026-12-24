"""Write-order fork publication with busy-vs-idle checkpoint and plan-state consistency."""

import copy
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, StepStore

from py_agent.core.agent.native_history import restore_transcript
from py_agent.core.session.checkpoints import (
    latest_settled_snapshot,
    resolve_checkpoint_snapshot,
    resolve_run_snapshot,
)
from py_agent.core.session.previews import prompt_titles
from py_agent.core.session.writers import WriterCoordinator, WriterOwner, is_owner_live
from py_agent.plugins.builtin.recall_store import Log, discard_log, inherit_log
from py_agent.plugins.session import SessionExtension
from py_agent.plugins.session_write import bind_write_permit
from py_agent.protocol import CheckpointRef, ConcurrentRunError, ForkResult

_log = logging.getLogger(__name__)
_CLEANUP_ERRORS = (OSError, RuntimeError, ValueError, sqlite3.Error, ConcurrentRunError)


@dataclass(frozen=True, slots=True)
class ForkContext:
    """Collaborators required to fork a settled checkpoint into a new child thread."""

    fenced_store: StepStore
    raw_store: StepStore
    coordinator: WriterCoordinator
    instance_id: str
    extensions: tuple[SessionExtension, ...]
    work_log: Log | None
    local_busy: Callable[[str], bool]
    discard_repl: Callable[[str], object] | None = None


@dataclass(frozen=True, slots=True)
class _PublishSpec:
    child_id: str
    parent_run_id: str
    messages: list[ModelMessage]
    inherited: list[ModelMessage] | None
    metadata: dict[str, str]


async def _resolve_source_snapshot(
    store: StepStore,
    thread_id: str,
    *,
    run_id: str | None,
    checkpoint: CheckpointRef | None,
) -> ContinuableSnapshot:
    if checkpoint is not None:
        return await resolve_checkpoint_snapshot(store, thread_id, checkpoint)
    if run_id is not None:
        return await resolve_run_snapshot(store, thread_id, run_id)
    snapshot = await latest_settled_snapshot(store, thread_id)
    if snapshot is None:
        msg = f"No persisted checkpoint found to fork for session '{thread_id}'."
        raise LookupError(msg)
    return snapshot


async def _should_use_current(
    ctx: ForkContext,
    thread_id: str,
    *,
    explicit_pin: bool,
) -> tuple[bool, int]:
    if explicit_pin or ctx.local_busy(thread_id):
        return False, 0
    owner = await ctx.coordinator.inspect_owner(thread_id)
    if owner is not None and await is_owner_live(owner):
        return False, 0
    return True, owner.generation if owner is not None else 0


async def _owner_changed(ctx: ForkContext, thread_id: str, expected_generation: int) -> bool:
    if ctx.local_busy(thread_id):
        return True
    owner: WriterOwner | None = await ctx.coordinator.inspect_owner(thread_id)
    if owner is not None and await is_owner_live(owner):
        return True
    return (owner.generation if owner is not None else 0) != expected_generation


async def _cleanup_child(ctx: ForkContext, child_id: str) -> None:
    if ctx.discard_repl is not None:
        ctx.discard_repl(child_id)
    if ctx.work_log is not None:
        try:
            await discard_log(ctx.work_log, child_id)
        except _CLEANUP_ERRORS:
            _log.debug("Failed to discard child recall log for %s", child_id, exc_info=True)
    for extension in ctx.extensions:
        try:
            await extension.delete_session(child_id)
        except _CLEANUP_ERRORS:
            _log.debug("Failed to clean up child extension for %s", child_id, exc_info=True)


async def _publish_fork(store: StepStore, spec: _PublishSpec) -> None:
    """Save snapshots first and register_run last so crashes leave no half-initialized forks."""
    fork_run_id = f"py-fork-{uuid4().hex[:12]}"
    checkpoints = [spec.messages]
    if spec.inherited is not None:
        checkpoints.insert(0, spec.inherited)
    for step, items in enumerate(checkpoints):
        await store.save_snapshot(
            ContinuableSnapshot(
                run_id=fork_run_id,
                step_index=step,
                messages=items,
                conversation_id=spec.child_id,
                parent_run_id=spec.parent_run_id,
                agent_name="py",
                state="complete",
            )
        )
    await store.register_run(
        RunRecord(
            run_id=fork_run_id,
            conversation_id=spec.child_id,
            parent_run_id=spec.parent_run_id,
            agent_name="py",
            metadata=spec.metadata,
        )
    )


async def _initialize_child_extensions(
    ctx: ForkContext,
    thread_id: str,
    child_id: str,
    snapshot: ContinuableSnapshot,
    live_state: tuple[bool, int],
) -> list[ModelMessage]:
    use_current, gen_before = live_state
    messages = copy.deepcopy(snapshot.messages)
    for extension in ctx.extensions:
        await extension.fork_session(thread_id, child_id, messages, current=use_current)
    if use_current and await _owner_changed(ctx, thread_id, gen_before):
        messages = copy.deepcopy(snapshot.messages)
        for extension in ctx.extensions:
            await extension.delete_session(child_id)
            await extension.fork_session(thread_id, child_id, messages, current=False)
    return messages


async def fork_session_checkpoint(
    ctx: ForkContext,
    thread_id: str,
    *,
    run_id: str | None = None,
    checkpoint: CheckpointRef | None = None,
    label: str | None = None,
) -> ForkResult:
    """Fork a settled checkpoint into a new child thread with atomic write-order publication."""
    snapshot = await _resolve_source_snapshot(
        ctx.raw_store, thread_id, run_id=run_id, checkpoint=checkpoint
    )
    use_current, gen_before = await _should_use_current(
        ctx, thread_id, explicit_pin=run_id is not None or checkpoint is not None
    )
    raw_messages = copy.deepcopy(snapshot.messages)
    inherited = await restore_transcript(ctx.raw_store, raw_messages)
    has_expanded = inherited is not raw_messages
    child_id = f"py-{uuid4().hex[:12]}"
    cleaned_label = label.strip() if label is not None and len(label.strip()) > 0 else None
    metadata: dict[str, str] = {"kind": "fork", "parent_thread_id": thread_id}
    metadata.update(prompt_titles(inherited))
    if cleaned_label is not None:
        metadata["label"] = cleaned_label

    outcome = await ctx.coordinator.claim(child_id, instance_id=ctx.instance_id, kind="fork")
    permit = outcome.permit
    try:
        if ctx.discard_repl is not None:
            ctx.discard_repl(child_id)
        with bind_write_permit(permit):
            messages = await _initialize_child_extensions(
                ctx, thread_id, child_id, snapshot, (use_current, gen_before)
            )
            if ctx.work_log is not None:
                await inherit_log(ctx.work_log, thread_id, child_id, inherited)
            await _publish_fork(
                ctx.fenced_store,
                _PublishSpec(
                    child_id=child_id,
                    parent_run_id=snapshot.run_id,
                    messages=messages,
                    inherited=inherited if ctx.work_log is not None and has_expanded else None,
                    metadata=metadata,
                ),
            )
    except BaseException:
        with bind_write_permit(permit):
            await _cleanup_child(ctx, child_id)
        raise
    finally:
        await ctx.coordinator.release(permit)
    return ForkResult(
        thread_id=child_id,
        parent_thread_id=thread_id,
        parent_run_id=snapshot.run_id,
        label=cleaned_label,
        message_count=len(messages),
    )
