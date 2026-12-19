"""Connect interactive plugin tools to the client consuming this turn."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass

from ag_ui.core import BaseEvent, CustomEvent
from pydantic_ai.capabilities import AbstractCapability
lazy from pydantic_ai_harness.ask_user import (
    AskUserAnswer,
    AskUserRequest,
    AskUserResponse,
    check_response,
)

from py_agent.config import PySettings
from py_agent.core.agent.builder import InteractiveCapability
from py_agent.plugins import PluginRegistry
from py_agent.protocol import EVENT_APPROVAL, ApprovalReply, ApprovalRequest, QuestionReply
lazy from py_agent.plugins.builtin.approvals import current_approver


@dataclass
class _Pending:
    request: AskUserRequest
    future: asyncio.Future[AskUserResponse]


class InteractiveTurn:
    """Match a response to its open question and conversation exactly once."""

    def __init__(self) -> None:
        self._pending: dict[str, _Pending] = {}
        self._approvals: dict[str, tuple[ApprovalRequest, asyncio.Future[ApprovalReply]]] = {}
        self._closed = False
        self._events: asyncio.Queue[BaseEvent] = asyncio.Queue(maxsize=1)

    def capabilities(
        self, registry: PluginRegistry, settings: PySettings
    ) -> list[AbstractCapability[None]]:
        result: list[AbstractCapability[None]] = []
        for plugin in registry.plugins:
            ctx = registry.context_for(plugin, settings)
            if (cap := plugin.interactive_capability(ctx, self.ask)) is not None:
                result.append(InteractiveCapability(cap))
        return result

    def register(self, request: AskUserRequest) -> asyncio.Future[AskUserResponse]:
        """Either the stream or the answerer may reach this request first."""
        if request.id not in self._pending:
            self._pending[request.id] = _Pending(
                request, asyncio.get_running_loop().create_future()
            )
        return self._pending[request.id].future

    async def ask(self, request: AskUserRequest) -> AskUserResponse:
        try:
            return await self.register(request)
        finally:
            self._pending.pop(request.id, None)

    def answer(self, reply: QuestionReply) -> None:
        pending = self._pending.get(reply.id)
        if pending is None or pending.future.done():
            msg = "No matching question is waiting in this conversation."
            raise LookupError(msg)
        answers = tuple(
            AskUserAnswer(header=header, custom_answer=value)
            if isinstance(value, str)
            else AskUserAnswer(header=header, selected=tuple(value))
            for header, value in (reply.answers or {}).items()
        )
        response = AskUserResponse(answers=answers, cancelled=reply.answers is None)
        check_response(pending.request, response)
        pending.future.set_result(response)

    async def with_approvals(self, stream: AsyncIterator[BaseEvent]) -> AsyncIterator[BaseEvent]:
        """Deliver approvals even when a deferred outer call blocks the agent event stream."""

        async def forward() -> None:
            with current_approver.set(self.approve):
                try:
                    async for event in stream:
                        await self._events.put(event)
                finally:
                    self._events.shutdown()

        producer = asyncio.create_task(forward())
        try:
            while True:
                yield await self._events.get()
        except asyncio.QueueShutDown:
            await producer
        finally:
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)

    async def approve(self, request: ApprovalRequest) -> ApprovalReply:
        if self._closed:
            return ApprovalReply(id=request.id, decision="deny")
        future = asyncio.get_running_loop().create_future()
        self._approvals[request.id] = (request, future)
        try:
            await self._events.put(
                CustomEvent(name=EVENT_APPROVAL, value=request.model_dump(mode="json"))
            )
            return await future
        finally:
            self._approvals.pop(request.id, None)

    def decide(self, reply: ApprovalReply) -> None:
        pending = self._approvals.get(reply.id)
        if pending is None or pending[1].done():
            msg = "No matching approval is waiting in this conversation."
            raise LookupError(msg)
        request, future = pending
        if reply.decision == "remember" and request.remember_subject is None:
            msg = "This call can only be approved once."
            raise ValueError(msg)
        if reply.feedback and reply.decision != "deny":
            msg = "Only denials accept feedback."
            raise ValueError(msg)
        future.set_result(reply)

    def cancel(self) -> None:
        self._closed = True
        for _, future in self._approvals.values():
            future.cancel()
        self._approvals.clear()
        for pending in self._pending.values():
            pending.future.cancel()
        self._pending.clear()
