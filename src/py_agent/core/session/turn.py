"""Turn execution and exclusive writer scopes with recovery and per-step permit binding."""

from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from ag_ui.core import BaseEvent, EventType
from pydantic_ai import Agent, ModelMessage, UsageLimits
from pydantic_ai_harness.step_persistence import StepStore

from py_agent.config import PySettings
from py_agent.core.agent.builder import AgentBindings
from py_agent.core.session.agui import AG_UI_PROTOCOL_VERSION, PyAGUIAdapter, build_run_input
from py_agent.core.session.costs import SessionCosts
from py_agent.core.session.interrupted import PartialTurn
from py_agent.core.session.previews import index_steer
from py_agent.core.session.reload import InteractiveTurns, SelfReloadQueue
from py_agent.core.session.steering import Steering
from py_agent.core.session.store import load_thread_history
from py_agent.core.session.turn_models import TurnModels
from py_agent.core.session.writer_recovery import RecoveryContext, reconcile_interrupted_thread
from py_agent.core.session.writers import WriterCoordinator, WriterLease
from py_agent.plugins import PluginRegistry
from py_agent.plugins.registry import panel_specs
from py_agent.plugins.session_write import bind_write_permit
from py_agent.protocol import ModelCatalogEntry, RunRequest


@dataclass(slots=True)
class TurnContext:
    """Collaborators required to execute one fenced conversation turn."""

    settings: PySettings
    plugins: PluginRegistry
    bindings: AgentBindings
    agent: Agent[None, str]
    fenced_store: StepStore
    raw_store: StepStore
    writers: WriterCoordinator
    instance_id: str
    override_models: TurnModels
    reload_queue: SelfReloadQueue
    interactions: InteractiveTurns
    costs: SessionCosts
    turns: dict[str, Steering]
    active_permits: dict[str, WriterLease]
    catalog_entries: Mapping[str, ModelCatalogEntry]
    load_history: Callable[[StepStore, str], Awaitable[list[ModelMessage] | None]] = (
        load_thread_history
    )


@dataclass(frozen=True, slots=True)
class ExclusiveClaimEnv:
    """Shared stores and permit table for claiming exclusive thread ownership."""

    recovery: RecoveryContext
    active_permits: dict[str, WriterLease]


async def claim_and_recover(
    env: ExclusiveClaimEnv,
    thread_id: str,
    *,
    kind: str,
    client_run_id: str | None = None,
) -> WriterLease:
    """Claim durable ownership, run crash recovery if needed, and mark pending recovery."""
    ctx = env.recovery
    outcome = await ctx.writers.claim(
        thread_id,
        instance_id=ctx.instance_id,
        kind=kind,
        client_run_id=client_run_id,
    )
    permit = outcome.permit
    env.active_permits[thread_id] = permit
    try:
        if outcome.needs_recovery:
            with bind_write_permit(permit):
                await reconcile_interrupted_thread(
                    ctx,
                    thread_id,
                    abandoned=outcome.abandoned,
                    pending=outcome.pending_recovery,
                )
            await ctx.writers.clear_pending_recovery(permit)
        await ctx.writers.mark_pending_recovery(permit, kind=kind)
    except BaseException:
        if env.active_permits.get(thread_id) is permit:
            env.active_permits.pop(thread_id, None)
        await ctx.writers.release(permit, clear_pending=False)
        raise
    return permit


@asynccontextmanager
async def compaction_write_scope(
    env: ExclusiveClaimEnv,
    thread_id: str,
    compacting: set[str],
    permit_var: ContextVar[WriterLease | None],
) -> AsyncGenerator[WriterLease]:
    """Claim compaction ownership, reconcile crashes, bind ContextVar, and release on exit."""
    compacting.add(thread_id)
    permit: WriterLease | None = None
    token = None
    try:
        permit = await claim_and_recover(env, thread_id, kind="compaction")
        token = permit_var.set(permit)
        yield permit
    finally:
        if token is not None:
            permit_var.reset(token)
        try:
            if permit is not None:
                if env.active_permits.get(thread_id) is permit:
                    env.active_permits.pop(thread_id, None)
                await env.recovery.writers.release(permit, clear_pending=True)
        finally:
            compacting.discard(thread_id)


@asynccontextmanager
async def exclusive_write_scope(
    env: ExclusiveClaimEnv,
    thread_id: str,
    *,
    kind: str,
    clear_pending: bool,
) -> AsyncGenerator[WriterLease]:
    """Acquire and bind a short-lived exclusive writer permit (panel clear, delete)."""
    ctx = env.recovery
    outcome = await ctx.writers.claim(thread_id, instance_id=ctx.instance_id, kind=kind)
    permit = outcome.permit
    env.active_permits[thread_id] = permit
    try:
        with bind_write_permit(permit):
            yield permit
    finally:
        if env.active_permits.get(thread_id) is permit:
            env.active_permits.pop(thread_id, None)
        await ctx.writers.release(permit, clear_pending=clear_pending)


async def _iter_bound_turn[T](
    thread_id: str,
    permit: WriterLease,
    reload_queue: SelfReloadQueue,
    stream: AsyncIterator[T],
) -> AsyncGenerator[T]:
    """Bind both reload context and write permit around each step and stream close."""
    try:
        while True:
            with reload_queue.bind_thread(thread_id), bind_write_permit(permit):
                try:
                    item = await anext(stream)
                except StopAsyncIteration:
                    return
            yield item
    finally:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            with reload_queue.bind_thread(thread_id), bind_write_permit(permit):
                await aclose()


async def _build_raw_stream(
    ctx: TurnContext,
    request: RunRequest,
    steering: Steering,
    history: list[ModelMessage],
) -> AsyncIterator[BaseEvent]:
    thread = request.thread_id
    turn = ctx.interactions.start(thread) if request.interactive else None
    panels = tuple(p.events for p in panel_specs(ctx.plugins).values() if p.events)
    adapter = PyAGUIAdapter(
        interaction=turn,
        agent=ctx.agent,
        run_input=await build_run_input(request, ctx.settings.resolved_workspace),
        ag_ui_version=AG_UI_PROTOCOL_VERSION,
        include_usage=True,
        panel_events=panels,
    )
    resolved = await ctx.override_models.for_turn(
        request, default_model=ctx.agent.model, catalog=ctx.catalog_entries
    )
    turn_caps = turn.capabilities(ctx.plugins, ctx.settings) if turn else ()
    capabilities = [*turn_caps, steering]
    raw_stream = adapter.run_stream(
        conversation_id=thread,
        message_history=history,
        model=resolved.model,
        model_settings=resolved.model_settings,
        usage_limits=UsageLimits(request_limit=ctx.settings.request_limit),
        cancellation_token=steering.token,
        capabilities=capabilities,
    )
    if turn is not None and ctx.bindings.interactive_approvals:
        raw_stream = turn.with_approvals(raw_stream)
    return raw_stream


async def _finish_turn(
    ctx: TurnContext,
    request: RunRequest,
    steering: Steering,
    partial: PartialTurn,
    permit: WriterLease,
) -> None:
    thread = request.thread_id
    try:
        if steering.token.cancelled:
            with bind_write_permit(permit):
                await partial.save(
                    ctx.fenced_store,
                    thread,
                    request.prompt,
                    run_id=ctx.bindings.owners.run_id(thread) or permit.last_recorded_run_id,
                )
    finally:
        ctx.interactions.end(thread)
        ctx.reload_queue.discard(thread)
        ctx.turns.pop(thread, None)
        with bind_write_permit(permit):
            await ctx.costs.refresh(ctx.raw_store, thread, turn_ended=True)


async def _record_delivered_steer(
    ctx: TurnContext, thread: str, permit: WriterLease, prompt: str
) -> None:
    with bind_write_permit(permit):
        await index_steer(
            ctx.fenced_store,
            thread,
            prompt,
            run_id=ctx.bindings.owners.run_id(thread) or permit.last_recorded_run_id,
        )


async def _stream_turn_events(
    ctx: TurnContext,
    request: RunRequest,
    steering: Steering,
    permit: WriterLease,
) -> AsyncGenerator[BaseEvent]:
    thread = request.thread_id
    finished, partial = False, PartialTurn()
    async with AsyncExitStack() as resources:
        resources.enter_context(ctx.bindings.owners.turn(thread))
        try:
            async with ctx.bindings.wal.initial_read():
                history = await ctx.load_history(ctx.raw_store, thread)
            await resources.enter_async_context(ctx.bindings.wal.hold())
            raw_stream = await _build_raw_stream(ctx, request, steering, history or [])
            bound = await resources.enter_async_context(
                aclosing(_iter_bound_turn(thread, permit, ctx.reload_queue, raw_stream))
            )
            async for event in bound:
                partial.observe(event)
                finished = event.type == EventType.RUN_FINISHED and not steering.token.cancelled
                if ev := ctx.reload_queue.event_for(thread, event, steering.token):
                    yield ev
                if finished and steering.delivered is not None:
                    await _record_delivered_steer(ctx, thread, permit, steering.delivered)
                yield steering.project(event)
        finally:
            if not finished:
                ctx.bindings.discard_compaction(thread)
            await _finish_turn(ctx, request, steering, partial, permit)


async def execute_turn(
    ctx: TurnContext,
    request: RunRequest,
    steering: Steering,
) -> AsyncGenerator[BaseEvent]:
    """Claim ownership, reconcile crashes, stream turn events, and release cleanly."""
    thread = request.thread_id
    env = ExclusiveClaimEnv(
        RecoveryContext(
            ctx.fenced_store, ctx.raw_store, ctx.writers, ctx.instance_id, ctx.bindings.sessions
        ),
        ctx.active_permits,
    )
    permit: WriterLease | None = None
    try:
        permit = await claim_and_recover(env, thread, kind="turn", client_run_id=request.run_id)
        async with aclosing(_stream_turn_events(ctx, request, steering, permit)) as events:
            async for event in events:
                yield event
    finally:
        try:
            if permit is not None:
                if ctx.active_permits.get(thread) is permit:
                    ctx.active_permits.pop(thread, None)
                await ctx.writers.release(permit, clear_pending=True)
        finally:
            ctx.turns.pop(thread, None)
