"""Session mutation, checkpoint discovery, and fork routes over HTTP."""

from http import HTTPStatus

from pydantic import BaseModel, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from py_agent.protocol import (
    AgentRuntime,
    CheckpointRef,
    ConcurrentRunError,
    SessionCheckpoints,
)


class _RenameBody(BaseModel):
    label: str


class _ForkBody(BaseModel):
    run_id: str | None = None
    checkpoint: CheckpointRef | None = None
    label: str | None = None


async def _handle_checkpoint(runtime: AgentRuntime, request: Request) -> JSONResponse:
    catalog = runtime.catalog
    if not isinstance(catalog, SessionCheckpoints):
        return JSONResponse({"error": "Checkpoints unavailable."}, status_code=HTTPStatus.NOT_FOUND)
    checkpoint = await catalog.latest_checkpoint(request.path_params["thread_id"])
    return JSONResponse(
        {"checkpoint": checkpoint.model_dump(mode="json") if checkpoint is not None else None}
    )


async def _handle_fork(runtime: AgentRuntime, request: Request) -> JSONResponse:
    thread_id = request.path_params["thread_id"]
    raw = await request.body()
    try:
        body = _ForkBody.model_validate_json(raw) if len(raw.strip()) > 0 else _ForkBody()
    except ValidationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=HTTPStatus.BAD_REQUEST)
    if body.run_id is not None and body.checkpoint is not None:
        return JSONResponse(
            {"error": "Specify either run_id or checkpoint, not both."},
            status_code=HTTPStatus.BAD_REQUEST,
        )
    try:
        if body.checkpoint is not None:
            catalog = runtime.catalog
            if not isinstance(catalog, SessionCheckpoints):
                return JSONResponse(
                    {"error": "Checkpoint fork unavailable."}, status_code=HTTPStatus.NOT_FOUND
                )
            result = await catalog.fork_checkpoint(thread_id, body.checkpoint, label=body.label)
        else:
            result = await runtime.fork_session(thread_id, run_id=body.run_id, label=body.label)
    except ConcurrentRunError as exc:
        return JSONResponse({"error": str(exc)}, status_code=HTTPStatus.CONFLICT)
    except LookupError as exc:
        return JSONResponse({"error": str(exc)}, status_code=HTTPStatus.NOT_FOUND)
    return JSONResponse(result.model_dump(mode="json"), status_code=HTTPStatus.CREATED)


def session_mutation_routes(runtime: AgentRuntime) -> list[Route]:
    """Return HTTP routes for session rename, delete, checkpoint lookup, and fork."""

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

    async def get_checkpoint(request: Request) -> JSONResponse:
        return await _handle_checkpoint(runtime, request)

    async def fork_session(request: Request) -> JSONResponse:
        return await _handle_fork(runtime, request)

    return [
        Route("/sessions/{thread_id}", rename_session, methods=["PATCH"]),
        Route("/sessions/{thread_id}", delete_session, methods=["DELETE"]),
        Route("/sessions/{thread_id}/checkpoint", get_checkpoint, methods=["GET"]),
        Route("/sessions/{thread_id}/fork", fork_session, methods=["POST"]),
    ]
