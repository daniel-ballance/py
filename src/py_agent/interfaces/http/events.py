"""Stream AG-UI events and keep a quiet connection alive while the user decides."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from functools import partial
from http import HTTPStatus

from ag_ui.core import BaseEvent, CustomEvent
from ag_ui.encoder import EventEncoder
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from py_agent.protocol import (
    EVENT_APPROVAL,
    EVENT_QUESTION,
    AgentRuntime,
    ApprovalReply,
    QuestionReply,
    SessionApprovals,
    SessionQuestions,
    SteerRequest,
)

KEEPALIVE_SECONDS = 15.0


async def _wait_with_keepalive(
    stream: AsyncIterator[BaseEvent],
) -> AsyncGenerator[str | BaseEvent | None]:
    pending = asyncio.ensure_future(anext(stream, None))
    try:
        while not pending.done():
            done, _ = await asyncio.wait({pending}, timeout=KEEPALIVE_SECONDS)
            if not done:
                yield ": waiting for answer\n\n"
        yield pending.result()
    finally:
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


async def _stream_encoded(
    stream: AsyncIterator[BaseEvent], event: BaseEvent | None, encoder: EventEncoder
) -> AsyncGenerator[str]:
    while event is not None:
        yield encoder.encode(event)
        if not isinstance(event, CustomEvent) or event.name not in (
            EVENT_QUESTION,
            EVENT_APPROVAL,
        ):
            event = await anext(stream, None)
            continue
        next_event: BaseEvent | None = None
        async with aclosing(_wait_with_keepalive(stream)) as wait_stream:
            async for item in wait_stream:
                if isinstance(item, str):
                    yield item
                else:
                    next_event = item
        event = next_event


async def encode_events(
    stream: AsyncIterator[BaseEvent], event: BaseEvent | None, encoder: EventEncoder
) -> AsyncGenerator[str]:
    """Send SSE comments during a user wait and always close the runtime stream on exit."""
    try:
        async with aclosing(_stream_encoded(stream, event, encoder)) as encoded:
            async for chunk in encoded:
                yield chunk
    finally:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            await aclose()


def reply_routes(runtime: AgentRuntime) -> list[Route]:
    """Validate replies against the type of interaction and the original conversation."""

    async def reply(request: Request, *, approval: bool) -> JSONResponse:
        catalog = runtime.catalog
        thread = request.path_params["thread_id"]
        try:
            body = await request.body()
            if approval and isinstance(catalog, SessionApprovals):
                await catalog.answer_approval(thread, ApprovalReply.model_validate_json(body))
            elif not approval and isinstance(catalog, SessionQuestions):
                await catalog.answer_question(thread, QuestionReply.model_validate_json(body))
            else:
                return JSONResponse(
                    {"error": "No reply channel."}, status_code=HTTPStatus.NOT_FOUND
                )
        except LookupError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTPStatus.BAD_REQUEST)
        return JSONResponse({"ok": True})

    async def steer(request: Request) -> JSONResponse:
        try:
            body = SteerRequest.model_validate_json(await request.body())
            accepted = await runtime.steer(request.path_params["thread_id"], body)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTPStatus.BAD_REQUEST)
        return JSONResponse({"accepted": accepted})

    return [
        Route("/sessions/{thread_id}/steer", steer, methods=["POST"]),
        Route("/sessions/{thread_id}/answers", partial(reply, approval=False), methods=["POST"]),
        Route("/sessions/{thread_id}/approvals", partial(reply, approval=True), methods=["POST"]),
    ]
