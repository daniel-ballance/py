"""Run plugin request hooks on model calls made outside the main agent's own turn."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapModelRequestHandler
from pydantic_ai.capabilities.abstract import leaf_capabilities
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import ModelRequestContext


def _edits_requests(cap: AbstractCapability[None]) -> bool:
    cls = type(cap)
    return (
        cls.process_history is not AbstractCapability.process_history
        or cls.before_model_request is not AbstractCapability.before_model_request
        or cls.prepare_model_request is not AbstractCapability.prepare_model_request
        or cls.wrap_model_request is not AbstractCapability.wrap_model_request
    )


def _detached(ctx: RunContext[None]) -> RunContext[None]:
    """Drop messages a hook queues. They belong to the main turn, where the hook also runs."""
    return replace(ctx, pending_messages=[])


@dataclass
class RequestHooks(AbstractCapability[None]):
    """Only the request hooks of `source`, without its tools, instructions or run hooks."""

    source: AbstractCapability[None]

    async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
        if ctx.agent is not None and any(
            leaf is self.source for leaf in leaf_capabilities(ctx.agent.root_capability)
        ):
            return AbstractCapability()
        return RequestHooks(await self.source.for_run(ctx))

    async def process_history(
        self, ctx: RunContext[None], messages: list[ModelMessage]
    ) -> list[ModelMessage]:
        return await self.source.process_history(_detached(ctx), messages)

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        return await self.source.before_model_request(_detached(ctx), request_context)

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        return await self.source.prepare_model_request(_detached(ctx), request_context)

    async def wrap_model_request(
        self,
        ctx: RunContext[None],
        *,
        request_context: ModelRequestContext,
        handler: WrapModelRequestHandler,
    ) -> ModelResponse:
        return await self.source.wrap_model_request(
            _detached(ctx), request_context=request_context, handler=handler
        )


def request_hooks(caps: Sequence[AbstractCapability[None]]) -> tuple[RequestHooks, ...]:
    """Select the capabilities that can change what a model receives."""
    leaves = (leaf for cap in caps for leaf in leaf_capabilities(cap))
    return tuple(RequestHooks(leaf) for leaf in leaves if _edits_requests(leaf))
