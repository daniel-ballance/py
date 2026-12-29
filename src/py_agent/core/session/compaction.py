"""Manual thread compaction with LLM summarization outside commit gates."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Unpack
from uuid import uuid4

from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, StepStore

from py_agent.core.agent.builder import AgentBindings
from py_agent.core.session.manual_compaction import ManualOptions, prepare_manual_compaction
from py_agent.core.session.recovery import resolve_thread_history
from py_agent.core.session.turn_models import TurnModels
from py_agent.plugins.session_write import WritePermit, bind_write_permit
from py_agent.protocol import CompactionSummary


@dataclass(slots=True, frozen=True)
class SnapshotWrite:
    """Parameters for persisting a complete snapshot run."""

    run_id: str
    thread_id: str
    messages: list[ModelMessage]
    metadata: dict[str, str]
    parent_run_id: str | None = None
    inherited: list[ModelMessage] | None = None


async def persist_snapshot(store: StepStore, spec: SnapshotWrite) -> None:
    """Save snapshots first and register the run record last through `store`."""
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
    await store.register_run(
        RunRecord(
            run_id=spec.run_id,
            conversation_id=spec.thread_id,
            parent_run_id=spec.parent_run_id,
            agent_name="py",
            metadata=spec.metadata,
        )
    )


@dataclass(frozen=True, slots=True)
class CompactionRunOptions:
    """Caller options passed to LocalRuntime.compact_session."""

    keep_recent_messages: int | None = None
    focus: str | None = None
    model_override: str | None = None
    fast_mode: bool | None = None


async def compact_thread_history(
    store: StepStore,
    thread_id: str,
    *,
    model: Model | str,
    **options: Unpack[ManualOptions],
) -> CompactionSummary:
    """Run the same strategy as automatic compaction and commit only shrinking histories."""
    resolved = await resolve_thread_history(store, thread_id)
    checkpoint = resolved[1] if resolved is not None else []
    decision = await prepare_manual_compaction(store, thread_id, checkpoint, model=model, **options)
    if not decision.summary.compacted:
        return decision.summary
    if decision.archive is not None:
        await decision.archive.save(store)
    await persist_snapshot(
        store,
        SnapshotWrite(
            run_id=f"py-compact-{uuid4().hex[:12]}",
            thread_id=thread_id,
            messages=decision.messages,
            metadata={"kind": "manual_compaction"},
        ),
    )
    return decision.summary


@dataclass(frozen=True, slots=True)
class CompactionRequestEnv:
    """Runtime collaborators needed to run fenced manual compaction."""

    fenced_store: StepStore
    bindings: AgentBindings
    override_models: TurnModels
    default_model: str
    agent_model: Model | str | None
    compact_fn: Callable[..., Awaitable[CompactionSummary]] = compact_thread_history


async def run_fenced_compaction(
    env: CompactionRequestEnv,
    thread_id: str,
    permit: WritePermit,
    *,
    options: CompactionRunOptions,
) -> CompactionSummary:
    """Discard pending background compaction and run manual compaction under `permit`."""
    env.bindings.discard_compaction(thread_id)
    override = options.model_override if options.model_override != env.default_model else None
    model = await env.override_models.acquire(override, fast_mode=options.fast_mode)
    with bind_write_permit(permit):
        return await env.compact_fn(
            env.fenced_store,
            thread_id,
            model=model or env.agent_model or env.default_model,
            keep_recent_messages=options.keep_recent_messages,
            focus=options.focus,
            extensions=env.bindings.sessions,
            request_hooks=env.bindings.request_hooks,
        )
