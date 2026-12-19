"""A deferred tool handler can opt into the active turn's human approval channel."""

from collections.abc import Awaitable, Callable
from contextvars import ContextVar

from pydantic_ai.capabilities import HandleDeferredToolCalls

from py_agent.protocol import ApprovalReply, ApprovalRequest

type Approver = Callable[[ApprovalRequest], Awaitable[ApprovalReply]]
current_approver: ContextVar[Approver | None] = ContextVar("py_approver", default=None)


class InteractiveApprovals(HandleDeferredToolCalls[None]):
    """Bind current_approver while an interactive client consumes this agent's stream."""
