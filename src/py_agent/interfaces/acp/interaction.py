"""Resolve only the live AG-UI requests belonging to this session."""

from pathlib import Path
from typing import Protocol

from acp import RequestError
from acp.experimental.v2 import schema as acp
from acp.experimental.v2.interfaces import CreateElicitationResponse
from ag_ui.core import CustomEvent
from pydantic import TypeAdapter, ValidationError
from pydantic_ai_harness.ask_user import AskUserRequest

from py_agent.interfaces.acp.events import Update, tool
from py_agent.protocol import (
    EVENT_APPROVAL,
    EVENT_QUESTION,
    AgentRuntime,
    ApprovalReply,
    ApprovalRequest,
    QuestionReply,
    SessionApprovals,
    SessionQuestions,
)


class Peer(Protocol):
    async def session_update(self, session_id: str, update: Update) -> None: ...

    async def request_permission(
        self,
        session_id: str,
        title: str,
        options: list[acp.PermissionOption],
        description: str,
        subject: acp.ToolCallPermissionSubjectVariant,
    ) -> acp.RequestPermissionResponse: ...

    async def create_elicitation(
        self,
        message: str,
        mode: str,
        *,
        session_id: str,
        requested_schema: acp.ElicitationSchema,
    ) -> CreateElicitationResponse: ...


async def _approve(
    client: Peer, thread: str, root: Path, request: ApprovalRequest
) -> ApprovalReply:
    options = [
        acp.PermissionOption(option_id="allow", name="Allow once", kind="allow_once"),
        acp.PermissionOption(option_id="deny", name="Deny", kind="reject_once"),
    ]
    if request.remember_subject is not None:
        options.append(
            acp.PermissionOption(
                option_id="remember",
                name=f"Allow this session: {request.remember_subject}",
                kind="allow_always",
            )
        )
    call = tool(request.tool, request.tool_call_id or request.id, request.arguments, root)
    denied = ApprovalReply(id=request.id, decision="deny")
    try:
        response = await client.request_permission(
            thread,
            f"{request.agent} · {call.title}",
            options,
            request.reason,
            acp.ToolCallPermissionSubjectVariant(tool_call=call),
        )
    except RequestError, ValidationError:
        return denied
    outcome = response.outcome
    if isinstance(outcome, acp.SelectedPermissionOutcomeVariant):
        if outcome.option_id == "allow":
            return ApprovalReply(id=request.id, decision="allow")
        if outcome.option_id == "remember" and request.remember_subject is not None:
            return ApprovalReply(id=request.id, decision="remember")
    return denied


def _form(request: AskUserRequest) -> acp.ElicitationSchema:
    fields = {}
    for question in request.questions:
        options = [
            acp.EnumOption(const=item.label, title=item.label, description=item.description)
            for item in question.options
        ]
        if question.multi_select:
            fields[question.header] = acp.ElicitationMultiSelectPropertySchema(
                title=question.header,
                description=question.question,
                min_items=1,
                items=acp.TitledMultiSelectItems(any_of=options),
            )
        else:
            fields[question.header] = acp.ElicitationStringPropertySchema(
                title=question.header,
                description=question.question,
                one_of=options,
            )
    return acp.ElicitationSchema(type="object", properties=fields, required=list(fields))


async def _ask(client: Peer, thread: str, request: AskUserRequest) -> QuestionReply:
    declined = QuestionReply(id=request.id, answers=None)
    try:
        reply = await client.create_elicitation(
            "Py has a question", "form", session_id=thread, requested_schema=_form(request)
        )
    except RequestError, ValidationError:
        return declined
    if not isinstance(reply, acp.AcceptElicitationResponse) or reply.content is None:
        return declined
    answers = {}
    for question in request.questions:
        value = reply.content.get(question.header)
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return declined
        answers[question.header] = value
    return QuestionReply(id=request.id, answers=answers)


async def interact(
    client: Peer, runtime: AgentRuntime, thread: str, event: CustomEvent, *, forms: bool
) -> None:
    catalog = runtime.catalog
    if event.name == EVENT_APPROVAL and isinstance(catalog, SessionApprovals):
        request = ApprovalRequest.model_validate(event.value)
        await client.session_update(thread, acp.RequiresActionSessionStateUpdate())
        reply = await _approve(
            client, thread, Path(runtime.session_info(thread).workspace), request
        )
        await catalog.answer_approval(thread, reply)
    elif event.name == EVENT_QUESTION and isinstance(catalog, SessionQuestions):
        question = TypeAdapter(AskUserRequest).validate_python(event.value)
        declined = QuestionReply(id=question.id, answers=None)
        if forms:
            await client.session_update(thread, acp.RequiresActionSessionStateUpdate())
        answer = await _ask(client, thread, question) if forms else declined
        try:
            await catalog.answer_question(thread, answer)
        except ValueError:
            await catalog.answer_question(thread, declined)
    elif event.name in (EVENT_APPROVAL, EVENT_QUESTION):
        msg = "No interactive reply channel for this session."
        raise RuntimeError(msg)
    else:
        return
    await client.session_update(thread, acp.RunningSessionStateUpdate())
