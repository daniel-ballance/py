"""Rename and delete persisted sessions over HTTP, reporting a busy thread as a conflict."""

from http import HTTPStatus

from pydantic import BaseModel, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from py_agent.protocol import AgentRuntime, ConcurrentRunError


class _RenameBody(BaseModel):
    label: str


def session_mutation_routes(runtime: AgentRuntime) -> list[Route]:
    async def rename_session(request: Request) -> JSONResponse:
        thread_id = request.path_params["thread_id"]
        raw = await request.body()
        try:
            body = _RenameBody.model_validate_json(raw)
            summary = await runtime.catalog.rename_session(thread_id, body.label)
        except (ValidationError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTPStatus.BAD_REQUEST)
        return JSONResponse(summary.model_dump(mode="json"))

    async def delete_session(request: Request) -> JSONResponse:
        thread_id = request.path_params["thread_id"]
        try:
            deleted = await runtime.catalog.delete_session(thread_id)
        except ConcurrentRunError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTPStatus.CONFLICT)
        return JSONResponse({"deleted": deleted})

    return [
        Route("/sessions/{thread_id}", rename_session, methods=["PATCH"]),
        Route("/sessions/{thread_id}", delete_session, methods=["DELETE"]),
    ]
