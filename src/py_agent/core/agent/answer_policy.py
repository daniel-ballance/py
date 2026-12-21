"""Per-request provisional answer policy capability for plugin redirect guards."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai.capabilities.abstract import leaf_capabilities
from pydantic_ai.messages import CapabilityEvent, ModelMessage, ModelRequest, ModelResponse
from pydantic_ai.models import ModelRequestContext
from pydantic_ai_harness.refine_output import RefineOutput
from pydantic_ai_harness.require_verification import RequireVerification
from pydantic_ai_harness.wrap_up_at_limits import WrapUpPart

from py_agent._shims.pydantic_ai_harness.verification_state import verification_may_redirect


@dataclass(kw_only=True)
class AnswerPolicyEvent(CapabilityEvent, namespace="py_answer_policy"):
    """Internal capability event announcing whether the next text answer is provisional."""

    provisional: bool


def _iter_leaves[DepsT](cap: AbstractCapability[DepsT]) -> Iterator[AbstractCapability[DepsT]]:
    """Yield unwrapped leaf capabilities in application order."""
    if isinstance(cap, WrapperCapability):
        yield from _iter_leaves(cap.wrapped)
        return
    for item in leaf_capabilities(cap):
        if isinstance(item, WrapperCapability):
            yield from _iter_leaves(item.wrapped)
        else:
            yield item


def _overrides_response_hooks[DepsT](cap: AbstractCapability[DepsT]) -> bool:
    cls = type(cap)
    return (
        cls.after_node_run is not AbstractCapability.after_node_run
        or cls.after_model_request is not AbstractCapability.after_model_request
    )


def capability_may_redirect[DepsT](
    cap: AbstractCapability[DepsT],
    ctx: RunContext[DepsT] | None = None,
    *,
    wrapped_up: bool,
) -> bool:
    """Return whether a live capability instance can still redirect or reject a text response."""
    if isinstance(cap, RequireVerification):
        return verification_may_redirect(cap, ctx, wrapped_up=wrapped_up)
    if isinstance(cap, RefineOutput):
        return cap.rounds > 0
    return _overrides_response_hooks(cap)


def redirect_capability_types[DepsT](
    plugin_caps: Sequence[AbstractCapability[DepsT]],
) -> tuple[type[AbstractCapability[DepsT]], ...]:
    """Collect unique leaf plugin capability types that may redirect or reject text responses."""
    seen: dict[type[AbstractCapability[DepsT]], None] = {}
    for cap in plugin_caps:
        for leaf in _iter_leaves(cap):
            if isinstance(leaf, (RequireVerification, RefineOutput)) or _overrides_response_hooks(
                leaf
            ):
                seen[type(leaf)] = None
    return tuple(seen)


def _messages_have_wrap_up(messages: Sequence[ModelMessage]) -> bool:
    return any(
        isinstance(part, WrapUpPart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


def _has_wrap_up(ctx: RunContext[None], messages: Sequence[ModelMessage]) -> bool:
    pending = ctx.pending_messages
    if pending is not None and any(_messages_have_wrap_up(item.messages) for item in pending):
        return True
    last_response = max(
        (idx for idx, message in enumerate(messages) if isinstance(message, ModelResponse)),
        default=-1,
    )
    return _messages_have_wrap_up(messages[last_response + 1 :])


@dataclass(kw_only=True)
class AnswerPolicyCapability(AbstractCapability[None]):
    """Emits an `AnswerPolicyEvent` before each model request when redirect plugins are active."""

    tracked_types: tuple[type[AbstractCapability[None]], ...]
    id: str | None = "py_answer_policy"

    async def before_model_request(
        self,
        ctx: RunContext[None],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Inspect live per-run redirect capabilities and announce provisional text status."""
        wrapped_up = _has_wrap_up(ctx, request_context.messages)
        matched = [
            leaf
            for cap in ctx.capabilities.values()
            for leaf in _iter_leaves(cap)
            if isinstance(leaf, self.tracked_types)
        ]
        provisional = any(
            capability_may_redirect(leaf, ctx, wrapped_up=wrapped_up) for leaf in matched
        )
        await ctx.emit(AnswerPolicyEvent(provisional=provisional))
        return request_context
