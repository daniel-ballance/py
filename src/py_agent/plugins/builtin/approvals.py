"""Relay Harness approvals to the parent turn, including foreground delegations."""

from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from uuid import uuid4

from pydantic_ai import RunContext
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolApproved, ToolDenied
from pydantic_ai_harness.permissions import approval_metadata, denial_message, permission_requests
from pydantic_ai_harness.sub_agents import DelegationTasks

from py_agent.protocol import ApprovalReply, ApprovalRequest

type Approver = Callable[[ApprovalRequest], Awaitable[ApprovalReply]]
current_approver: ContextVar[Approver | None] = ContextVar("py_approver", default=None)


async def handle_approvals(
    ctx: RunContext[None], requests: DeferredToolRequests
) -> DeferredToolResults | None:
    """Leave unattended calls to DenyUnanswered. Only a live reply can approve a call."""
    ask = current_approver.get()
    tasks = DelegationTasks.current()
    child = tasks.delegation_of(ctx.run_id) if tasks is not None else None
    if ask is None or not requests.approvals or (child is not None and child.background):
        return None
    parent = ctx.agent.name if ctx.agent is not None else None
    details = {item.call.tool_call_id: item for item in permission_requests(requests)}
    results = DeferredToolResults()
    for call in requests.approvals:
        key = call.tool_call_id
        item = details.get(key)
        reason = requests.metadata.get(key, {}).get("reason")
        request = ApprovalRequest(
            id=uuid4().hex,
            agent=child.agent_name if child else parent or "py",
            child_id=DelegationTasks.child_id(),
            tool=call.tool_name,
            arguments=call.args_as_dict(),
            reason=item.reason if item else str(reason or "This tool requires approval."),
            remember_subject=item.subject if item and not item.person_only else None,
        )
        reply = await ask(request)
        if reply.decision == "deny":
            message = (
                denial_message(item, reason=reply.feedback or None)
                if item
                else (reply.feedback or "The user denied this tool call.")
            )
            results.approvals[key] = ToolDenied(message)
        else:
            results.approvals[key] = ToolApproved()
            results.metadata[key] = approval_metadata(
                "person", remember=reply.decision == "remember"
            )
    return results
