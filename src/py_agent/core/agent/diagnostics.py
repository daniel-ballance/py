"""Per-session prompt-cache and speculative-read diagnostic collection."""

import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, on_event
from pydantic_ai.messages import CompactionEndEvent, ModelResponse
from pydantic_ai.models import ModelRequestContext
from pydantic_ai_harness.code_mode import (
    SpeculativeCallClaimedEvent,
    SpeculativeCallEvictedEvent,
    SpeculativeCallMissedEvent,
)
from pydantic_ai_harness.sub_agents import DelegationTasks

from py_agent.core.agent.cache_health import (
    MAX_TRACKED_THREADS,
    CacheHealthTracker,
    CacheStatsRecord,
)

type WorkScope = Literal["parent", "delegated"]
_SCOPES: tuple[WorkScope, ...] = ("parent", "delegated")


@dataclass(frozen=True, slots=True)
class ScopeDiagnosticsRecord:
    """Aggregate cache and speculative-read counts for one thread scope."""

    scope: WorkScope
    cache: tuple[CacheStatsRecord, ...] = ()
    claimed: int = 0
    ready_at_claim: int = 0
    misses: int = 0
    evictions: int = 0


@dataclass(slots=True)
class _SpeculationCounts:
    claimed: int = 0
    ready_at_claim: int = 0
    misses: int = 0
    evictions: int = 0

    @property
    def active(self) -> bool:
        return self.claimed > 0 or self.misses > 0 or self.evictions > 0


class SessionDiagnosticsStore:
    """Thread-safe aggregate store for cache health and speculative-read outcomes."""

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        max_threads: int = MAX_TRACKED_THREADS,
    ) -> None:
        self._lock = threading.Lock()
        self._max_threads = max_threads
        self._cache = (
            CacheHealthTracker(clock=clock, max_threads=max_threads)
            if clock is not None
            else CacheHealthTracker(max_threads=max_threads)
        )
        self._spec: OrderedDict[str, dict[WorkScope, _SpeculationCounts]] = OrderedDict()

    def _counts(self, thread_id: str, scope: WorkScope) -> _SpeculationCounts:
        by_scope = self._spec.get(thread_id)
        if by_scope is None:
            fresh: dict[WorkScope, _SpeculationCounts] = {
                "parent": _SpeculationCounts(),
                "delegated": _SpeculationCounts(),
            }
            self._spec[thread_id] = fresh
            by_scope = fresh
        self._spec.move_to_end(thread_id)
        while len(self._spec) > self._max_threads:
            self._spec.popitem(last=False)
        return by_scope[scope]

    def observe_response(
        self,
        thread_id: str,
        scope: WorkScope,
        baseline_id: str,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> CacheStatsRecord:
        """Record prompt-cache usage for one completed model response."""
        with self._lock:
            return self._cache.observe(thread_id, scope, baseline_id, request_context, response)

    def mark_compacted(
        self, thread_id: str, scope: WorkScope = "parent", baseline_id: str | None = None
    ) -> None:
        """Record that history compaction occurred for the given thread and scope."""
        with self._lock:
            self._cache.mark_compacted(thread_id, scope=scope, baseline_id=baseline_id)

    def record_claimed(self, thread_id: str, scope: WorkScope, *, ready_at_claim: bool) -> None:
        """Increment speculative claimed count and optional ready-at-claim count."""
        with self._lock:
            counts = self._counts(thread_id, scope)
            counts.claimed += 1
            if ready_at_claim:
                counts.ready_at_claim += 1

    def record_missed(self, thread_id: str, scope: WorkScope) -> None:
        """Increment speculative eligible-miss count."""
        with self._lock:
            self._counts(thread_id, scope).misses += 1

    def record_evicted(self, thread_id: str, scope: WorkScope) -> None:
        """Increment speculative eviction count."""
        with self._lock:
            self._counts(thread_id, scope).evictions += 1

    def snapshot(self, thread_id: str) -> tuple[ScopeDiagnosticsRecord, ...]:
        """Return aggregate diagnostics for every active scope in a session."""
        with self._lock:
            rows: list[ScopeDiagnosticsRecord] = []
            by_scope = self._spec.get(thread_id)
            for scope in _SCOPES:
                cache = self._cache.snapshot(thread_id, scope)
                counts = by_scope[scope] if by_scope is not None else _SpeculationCounts()
                if len(cache) == 0 and not counts.active:
                    continue
                rows.append(
                    ScopeDiagnosticsRecord(
                        scope=scope,
                        cache=cache,
                        claimed=counts.claimed,
                        ready_at_claim=counts.ready_at_claim,
                        misses=counts.misses,
                        evictions=counts.evictions,
                    )
                )
            return tuple(rows)

    def discard(self, thread_id: str) -> None:
        """Drop all stored diagnostics for a deleted thread."""
        with self._lock:
            self._cache.discard(thread_id)
            self._spec.pop(thread_id, None)


def _root_thread_id(owner: DelegationTasks, task_id: str, fallback: str) -> str:
    task = owner.records.get(task_id)
    if task is None:
        return fallback
    seen = {task.id}
    while task.parent_id is not None and task.parent_id not in seen:
        parent = owner.records.get(task.parent_id)
        if parent is None:
            break
        seen.add(parent.id)
        task = parent
    return task.conversation_id


def _resolve_target(ctx: RunContext[None]) -> tuple[str, WorkScope, str] | None:
    child_id = DelegationTasks.child_id()
    if child_id is not None:
        owner = DelegationTasks.current()
        task = (
            owner.delegation_of(ctx.run_id) or owner.records.get(child_id)
            if owner is not None
            else None
        )
        if owner is None or task is None:
            return None
        thread_id = _root_thread_id(owner, task.id, task.conversation_id)
        return (thread_id, "delegated", task.id) if len(thread_id) > 0 else None
    thread_id = ctx.conversation_id or ""
    return (thread_id, "parent", thread_id) if len(thread_id) > 0 else None


@dataclass(kw_only=True)
class SessionDiagnosticsCapability(AbstractCapability[None]):
    """Observe model cache reuse, compaction, and speculative reads for parent and child runs."""

    store: SessionDiagnosticsStore
    id: str | None = "py_session_diagnostics"
    _seen_launches: set[str] = field(default_factory=set, init=False, repr=False, compare=False)
    _seen_misses: set[str] = field(default_factory=set, init=False, repr=False, compare=False)

    async def for_run(self, ctx: RunContext[None]) -> SessionDiagnosticsCapability:
        _ = ctx
        return SessionDiagnosticsCapability(store=self.store)

    async def after_model_request(
        self,
        ctx: RunContext[None],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        target = _resolve_target(ctx)
        if target is not None:
            thread_id, scope, baseline_id = target
            self.store.observe_response(thread_id, scope, baseline_id, request_context, response)
        return response

    @on_event(CompactionEndEvent)
    async def on_compaction_end(self, ctx: RunContext[None], event: CompactionEndEvent) -> None:
        _ = event
        target = _resolve_target(ctx)
        if target is not None:
            thread_id, scope, baseline_id = target
            self.store.mark_compacted(thread_id, scope=scope, baseline_id=baseline_id)

    @on_event(SpeculativeCallClaimedEvent)
    async def on_speculative_claimed(
        self, ctx: RunContext[None], event: SpeculativeCallClaimedEvent
    ) -> None:
        target = _resolve_target(ctx)
        if target is None or event.launch_id in self._seen_launches:
            return
        self._seen_launches.add(event.launch_id)
        thread_id, scope, _ = target
        self.store.record_claimed(thread_id, scope, ready_at_claim=event.ready_at_claim)

    @on_event(SpeculativeCallMissedEvent)
    async def on_speculative_missed(
        self, ctx: RunContext[None], event: SpeculativeCallMissedEvent
    ) -> None:
        target = _resolve_target(ctx)
        if target is None or event.nested_tool_call_id in self._seen_misses:
            return
        self._seen_misses.add(event.nested_tool_call_id)
        thread_id, scope, _ = target
        self.store.record_missed(thread_id, scope)

    @on_event(SpeculativeCallEvictedEvent)
    async def on_speculative_evicted(
        self, ctx: RunContext[None], event: SpeculativeCallEvictedEvent
    ) -> None:
        target = _resolve_target(ctx)
        if target is None or event.launch_id in self._seen_launches:
            return
        self._seen_launches.add(event.launch_id)
        thread_id, scope, _ = target
        self.store.record_evicted(thread_id, scope)
