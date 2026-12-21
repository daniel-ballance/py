"""Per-run steering through Pydantic AI's live pending-message queue."""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from ag_ui.core import ActivitySnapshotEvent, BaseEvent, CustomEvent
from pydantic_ai import CancellationToken, RunContext, UserError
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelResponse, UserPromptPart
from pydantic_ai.models import ModelRequestContext

from py_agent.config import DeliveryMode, PySettings
from py_agent.config.providers import canonical_model_spec
from py_agent.core.session.reload import InteractiveTurns
from py_agent.core.session.writers import WriterLease
from py_agent.plugins.workspace_files import expand_at_file_references
from py_agent.protocol import EVENT_STEERED, ConcurrentRunError, RunRequest, SteerRequest


@dataclass(kw_only=True)
class Steering(AbstractCapability[None]):
    """Match native delivery receipts to the client IDs that submitted them."""

    model: str
    run_id: str | None
    workspace: Path
    mode: DeliveryMode = "one-at-a-time"
    token: CancellationToken = field(default_factory=CancellationToken)
    context: RunContext[None] | None = None
    delivered: str | None = None
    pending: dict[str, SteerRequest] = field(default_factory=dict)
    held: dict[str, tuple[SteerRequest, str]] = field(default_factory=dict)
    scheduled: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.context = ctx

    async def after_model_request(
        self,
        ctx: RunContext[None],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        """Wait past both request drains, including the one after before_model_request hooks."""
        _ = request_context
        if self.scheduled is not None and not any(
            message.enqueue_id == self.scheduled for message in ctx.pending_messages or ()
        ):
            self._advance(ctx)
        return response

    def _advance(self, ctx: RunContext[None]) -> None:
        self.scheduled = None
        if self.held:
            request, prompt = self.held.pop(next(iter(self.held)))
            self._schedule(ctx, request, prompt)

    async def submit(self, request: SteerRequest) -> bool:
        async with self.lock:
            return await self._submit(request)

    async def _submit(self, request: SteerRequest) -> bool:
        ctx = self.context
        if ctx is None or self.token.cancelled or request.run_id not in (None, self.run_id):
            return False
        if request.id in self.held:
            return self._update_held(request)
        for key, item in self.pending.items():
            if item.id == request.id:
                if request.prompt is None and ctx.dequeue(key):
                    del self.pending[key]
                    if key == self.scheduled:
                        self._advance(ctx)
                    return True
                return request == item
        return await self._new(ctx, request)

    async def _new(self, ctx: RunContext[None], request: SteerRequest) -> bool:
        if request.prompt is None:
            return False
        if canonical_model_spec(self.model).partition(":")[0] in ("claude", "google-ai"):
            self.token.cancel()
            return False
        prompt = request.prompt
        if request.file_references:
            prompt = await asyncio.to_thread(
                expand_at_file_references,
                prompt,
                self.workspace,
                references=request.file_references,
            )
        if self.scheduled is not None:
            self.held[request.id] = request, prompt
            return True
        return self._schedule(ctx, request, prompt)

    def _update_held(self, request: SteerRequest) -> bool:
        if request.prompt is None:
            del self.held[request.id]
            return True
        return request == self.held[request.id][0]

    def _schedule(self, ctx: RunContext[None], request: SteerRequest, prompt: str) -> bool:
        try:
            key = ctx.enqueue(UserPromptPart(content=prompt))
        except UserError:
            return False
        if self.mode == "one-at-a-time":
            self.scheduled = key
        self.pending[str(key)] = request
        return True

    def project(self, event: BaseEvent) -> BaseEvent:
        if isinstance(event, ActivitySnapshotEvent):
            item = self.pending.pop(event.message_id, None)
            if item is not None:
                self.delivered = item.prompt
                return CustomEvent(name=EVENT_STEERED, value={"id": item.id, "prompt": item.prompt})
        return event


class LocalTurnControl:
    """One live cancellation token and steering inbox per conversation."""

    _interactions: InteractiveTurns

    def __init__(self) -> None:
        self._turns: dict[str, Steering] = {}
        self._compacting: set[str] = set()
        self._active_permits: dict[str, WriterLease] = {}
        self._reloading: bool = False

    def _is_local_busy(self, thread_id: str) -> bool:
        return (
            thread_id in self._turns
            or thread_id in self._compacting
            or thread_id in self._active_permits
        )

    def _require_idle(self, thread_id: str, *, run: bool = False) -> None:
        if self._reloading:
            msg = "Runtime is reloading."
            raise ConcurrentRunError(msg)
        if self._is_local_busy(thread_id):
            msg = (
                f"Thread '{thread_id}' is busy (already has an active run)."
                if run
                else f"Thread '{thread_id}' is busy."
            )
            raise ConcurrentRunError(msg)

    def _open_turn(self, request: RunRequest, settings: PySettings) -> Steering:
        steering = Steering(
            mode=settings.steering_mode,
            model=request.model_override or settings.model,
            run_id=request.run_id,
            workspace=settings.resolved_workspace,
        )
        self._turns[request.thread_id] = steering
        return steering

    async def steer(self, thread_id: str, request: SteerRequest) -> bool:
        return (turn := self._turns.get(thread_id)) is not None and await turn.submit(request)

    def cancel(self, thread_id: str) -> bool:
        """Cancel the active run on the thread if one is running."""
        if (turn := self._turns.get(thread_id)) is None:
            return False
        turn.token.cancel()
        self._interactions.end(thread_id)
        return True
