"""Speculatively summarize settled history without writing to the conversation store."""

import asyncio
from contextlib import nullcontext
from contextvars import Context
from copy import deepcopy
from dataclasses import dataclass
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult
from pydantic_ai.messages import CompactionPart, ModelMessage, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.models.instrumented import InstrumentedModel
from pydantic_ai.usage import RunUsage

from py_agent.plugins.contracts import IndependentSessions, PluginContext, PyPlugin
from py_agent.protocol.models import BackgroundCompactionStats


def _identity(model: Model) -> Model:
    return model.wrapped if isinstance(model, InstrumentedModel) else model


class BackgroundOptions(BaseModel):
    """Thresholds are percentages of the serving model's context window."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    clear_at: int = Field(default=75, gt=0)
    prepare_at: int = 80
    compact_at: int = Field(default=90, lt=100)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if not self.clear_at < self.prepare_at < self.compact_at:
            msg = "Expected 0 < clear_at < prepare_at < compact_at < 100."
            raise ValueError(msg)
        return self


class BackgroundCompactionPlugin(PyPlugin):
    name = "background_compaction"
    description = "Prepare native or portable summaries during a run and between turns."

    def build(self, ctx: PluginContext, strategy: AbstractCapability[None]) -> BackgroundCompaction:
        return BackgroundCompaction(BackgroundOptions.model_validate(ctx.config), strategy)


@dataclass
class _Prepared:
    source: list[ModelMessage]
    replacement: list[ModelMessage]
    part: CompactionPart
    handler: str

    def splice(self, messages: list[ModelMessage]) -> CompactionResult | None:
        cut = len(self.source)
        if not cut or cut >= len(messages) or messages[:cut] != self.source:
            return None
        tail = messages[cut:]
        if any(isinstance(p, CompactionPart) for message in tail for p in message.parts):
            return None
        return CompactionResult(
            messages=[*self.replacement, *tail],
            kept_from=len(self.replacement),
            part=self.part,
            handler=self.handler,
            metadata={"background": True},
        )


@dataclass
class _Job:
    model: Model
    task: asyncio.Task[_Prepared | None]


class BackgroundCompaction:
    """One isolated, non-blocking candidate per conversation, owned by the agent runtime."""

    def __init__(
        self,
        options: BackgroundOptions,
        strategy: AbstractCapability[None],
    ) -> None:
        self.options = options
        self._strategy = strategy
        self._jobs: dict[str, _Job] = {}
        self._draining: dict[str, asyncio.Task[_Prepared | None]] = {}
        self._stats: dict[str, BackgroundCompactionStats] = {}

    def stats(self, thread: str) -> BackgroundCompactionStats:
        return self._stats.get(thread, BackgroundCompactionStats()).model_copy()

    def discard(self, thread: str) -> None:
        job = self._jobs.pop(thread, None)
        if job is None:
            return
        if not job.task.done():
            self._draining[thread] = job.task
            job.task.cancel()
        stats = self._stats[thread]
        stats.discarded += 1
        stats.state = "idle"

    async def close(self) -> None:
        for thread in list(self._jobs):
            self.discard(thread)
        if self._draining:
            await asyncio.gather(*self._draining.values(), return_exceptions=True)

    def check_model(self, thread: str, model: Model) -> None:
        job = self._jobs.get(thread)
        if job is not None and job.model is not _identity(model):
            self.discard(thread)

    def offer(self, thread: str, model: Model, messages: list[ModelMessage]) -> None:
        """Start work only on a settled prefix supplied by the caller."""
        if not messages or thread in self._jobs or thread in self._draining:
            return
        last = messages[-1]
        if isinstance(last, ModelResponse) and (last.tool_calls or last.state != "complete"):
            return
        model = _identity(model)
        stats = self._stats.setdefault(thread, BackgroundCompactionStats())
        stats.state = "preparing"
        task = asyncio.create_task(self._prepare(thread, model, list(messages)), context=Context())
        self._jobs[thread] = _Job(model, task)
        task.add_done_callback(lambda done: self._settle(thread, done), context=Context())

    async def _prepare(
        self, thread: str, model: Model, snapshot: list[ModelMessage]
    ) -> _Prepared | None:
        usage = RunUsage()
        try:
            session = (
                model.independent_session()
                if isinstance(model, IndependentSessions)
                else nullcontext(model)
            )
            async with session as serving:
                agent = Agent(serving, capabilities=[self._strategy])
                result = await agent.compact_history(
                    deepcopy(snapshot), reason="threshold", conversation_id=thread, usage=usage
                )
            if not result.compactions:
                return None
            record = result.compactions[-1]
            source = record.summarized
            if source is None or len(source) == 0 or len(source) > len(snapshot):
                return None
            return _Prepared(
                source,
                result.all_messages()[: record.kept_from],
                record.part,
                record.handler,
            )
        finally:
            stats = self._stats[thread]
            stats.input_tokens += usage.input_tokens
            stats.output_tokens += usage.output_tokens

    def _settle(self, thread: str, task: asyncio.Task[_Prepared | None]) -> None:
        if self._draining.get(thread) is task:
            del self._draining[thread]
        error = None if task.cancelled() else task.exception()
        job = self._jobs.get(thread)
        if job is None or job.task is not task:
            return
        stats = self._stats[thread]
        if error or task.cancelled() or task.result() is None:
            stats.state = "failed" if error else "idle"
            del self._jobs[thread]
        else:
            stats.state = "ready"

    def take(self, thread: str, request: CompactionRequest) -> CompactionResult | None:
        """Only reuse a finished, compatible candidate. A miss costs no wait."""
        job = self._jobs.get(thread)
        if job is None:
            return None
        if (
            request.focus is not None
            or request.reason not in {"threshold", "context_overflow"}
            or job.model is not _identity(request.conversation_request.model)
            or not job.task.done()
            or job.task.cancelled()
            or job.task.exception() is not None
        ):
            self.discard(thread)
            return None
        prepared = job.task.result()
        result = prepared.splice(request.messages) if prepared else None
        if result is None:
            self.discard(thread)
            return None
        del self._jobs[thread]
        stats = self._stats[thread]
        stats.state = "idle"
        stats.applied += 1
        return result
