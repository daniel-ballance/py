"""Runtime-owned Harness tasks and per-child model settings."""

import asyncio
from contextlib import AsyncExitStack
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from pydantic_ai import AgentRunResult, ModelSettings, RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler, on_event
from pydantic_ai.messages import EnqueuedMessagesEvent
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.models.instrumented import InstrumentedModel
from pydantic_ai_harness.sub_agents import DelegationReports, DelegationTasks

from py_agent.plugins.builtin.subagent_view import CostCache
from py_agent.plugins.contracts import IndependentSessions
from py_agent.plugins.session import SessionExtension
from py_agent.plugins.specs import DEFAULT_SUBAGENT_MAX_DEPTH

_PARENT_SETTINGS: ContextVar[ModelSettings | None] = ContextVar("py_parent_settings", default=None)


@dataclass(kw_only=True)
class DelegationSession(SessionExtension):
    """Open the shared owner on first access, including an idle /subagents request."""

    directory: Path
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _stack: AsyncExitStack = field(default_factory=AsyncExitStack)
    _owner: DelegationTasks | None = None
    costs: CostCache = field(default_factory=dict)

    async def tasks(self) -> DelegationTasks:
        async with self._lock:
            if self._owner is None:
                owner = DelegationTasks(
                    directory=self.directory, max_depth=DEFAULT_SUBAGENT_MAX_DEPTH
                )
                self._owner = await self._stack.enter_async_context(owner.opened())
            return self._owner

    async def close(self) -> None:
        async with self._lock:
            await self._stack.aclose()
            self._owner = None

    async def delete_session(self, thread_id: str) -> None:
        await (await self.tasks()).delete(thread_id)

    async def wrap_run(
        self, ctx: RunContext[None], *, handler: WrapRunHandler
    ) -> AgentRunResult[object]:
        if DelegationTasks.child_id() is not None:
            return await handler()
        owner = await self.tasks()
        thread = ctx.conversation_id or ctx.run_id or ""
        reports = DelegationReports(owner, conversation_id=thread, priority="asap")
        with (
            owner.bind(),
            owner.publishing(conversation_id=thread, parent_id=None, emit=ctx.emit),
            _PARENT_SETTINGS.set(ModelSettings()),
        ):
            return await reports.wrap_run(ctx, handler=handler)

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Remember the active effort after all settings layers have been applied."""
        _ = ctx
        current = _PARENT_SETTINGS.get()
        settings = request_context.model_settings or ModelSettings()
        if current is not None and DelegationTasks.child_id() is None:
            if "thinking" in settings:
                current["thinking"] = settings["thinking"]
            if "thinking_summary" in settings:
                current["thinking_summary"] = settings["thinking_summary"]
        return request_context

    @on_event(EnqueuedMessagesEvent)
    async def delivered(self, ctx: RunContext[None], event: EnqueuedMessagesEvent) -> None:
        _ = ctx
        if DelegationTasks.child_id() is None and self._owner is not None:
            await self._owner.acknowledge(event.enqueue_id)


@dataclass(kw_only=True)
class ChildRun(AbstractCapability[None]):
    """Keep a child's stateful provider isolated and carry across live reasoning overrides."""

    inherit: frozenset[str]
    _model: Model | None = None

    async def for_run(self, ctx: RunContext[None]) -> ChildRun:
        _ = ctx
        return ChildRun(inherit=self.inherit)

    async def wrap_run(
        self, ctx: RunContext[None], *, handler: WrapRunHandler
    ) -> AgentRunResult[object]:
        model = ctx.model.wrapped if isinstance(ctx.model, InstrumentedModel) else ctx.model
        if not isinstance(model, IndependentSessions):
            return await handler()
        async with model.independent_session() as independent:
            self._model = independent
            return await handler()

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if self._model is not None:
            request_context.model = self._model
        owner = DelegationTasks.current()
        child = owner.delegation_of(ctx.run_id) if owner is not None else None
        if child is not None and child.model is None and child.agent_name in self.inherit:
            request_context.model_settings = {
                **(request_context.model_settings or {}),
                **(_PARENT_SETTINGS.get() or {}),
            }
        return request_context
