"""Per-run steering through Pydantic AI's live pending-message queue."""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from ag_ui.core import ActivitySnapshotEvent, BaseEvent, CustomEvent
from pydantic_ai import CancellationToken, RunContext, UserError
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import UserPromptPart

from py_agent.config.providers import canonical_model_spec
from py_agent.core.session.reload import LocalRuntimeCatalog
from py_agent.plugins.workspace_files import expand_at_file_references
from py_agent.protocol import EVENT_STEERED, ConcurrentRunError, SteerRequest


@dataclass(kw_only=True)
class Steering(AbstractCapability[None]):
    """Match native delivery receipts to the client IDs that submitted them."""

    model: str
    run_id: str | None
    workspace: Path
    token: CancellationToken = field(default_factory=CancellationToken)
    context: RunContext[None] | None = None
    delivered: str | None = None
    pending: dict[str, SteerRequest] = field(default_factory=dict)

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.context = ctx

    async def submit(self, request: SteerRequest) -> bool:
        ctx = self.context
        if ctx is None or self.token.cancelled or request.run_id not in (None, self.run_id):
            return False
        for key, item in self.pending.items():
            if item.id == request.id:
                if request.prompt is None and ctx.dequeue(key):
                    del self.pending[key]
                    return True
                return request == item
        if request.prompt is None:
            return False
        if canonical_model_spec(self.model).partition(":")[0] in ("claude", "google-ai"):
            self.token.cancel()
            return False
        return await self._enqueue(ctx, request, request.prompt)

    async def _enqueue(self, ctx: RunContext[None], request: SteerRequest, prompt: str) -> bool:
        if request.file_references:
            prompt = await asyncio.to_thread(
                expand_at_file_references,
                prompt,
                self.workspace,
                references=request.file_references,
            )
        try:
            key = ctx.enqueue(UserPromptPart(content=prompt))
        except UserError:
            return False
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

    _catalog: LocalRuntimeCatalog

    def __init__(self) -> None:
        self._turns: dict[str, Steering] = {}
        self._compacting: set[str] = set()

    def _require_idle(self, thread_id: str) -> None:
        if thread_id in self._turns or thread_id in self._compacting:
            msg = f"Thread '{thread_id}' is busy."
            raise ConcurrentRunError(msg)

    async def steer(self, thread_id: str, request: SteerRequest) -> bool:
        return (turn := self._turns.get(thread_id)) is not None and await turn.submit(request)

    def cancel(self, thread_id: str) -> bool:
        """Cancel the active run on the thread if one is running."""
        if (turn := self._turns.get(thread_id)) is None:
            return False
        turn.token.cancel()
        self._catalog.end_interaction(thread_id)
        return True
