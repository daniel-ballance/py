"""Connect interactive plugin tools to the client consuming this turn."""

import asyncio
from dataclasses import dataclass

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
from py_agent.protocol import QuestionReply


@dataclass
class _Pending:
    request: AskUserRequest
    future: asyncio.Future[AskUserResponse]


class InteractiveTurn:
    """Match a response to its open question and conversation exactly once."""

    def __init__(self) -> None:
        self._pending: dict[str, _Pending] = {}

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

    def cancel(self) -> None:
        for pending in self._pending.values():
            pending.future.cancel()
        self._pending.clear()
