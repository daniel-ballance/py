"""Starlette HTTP/SSE server exposing any AgentRuntime over AG-UI 1.0."""

import json
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager

from ag_ui.core import ContentPart, DataSource, ImagePart, RunAgentInput, TextPart, UserMessage
from ag_ui.encoder import EventEncoder
from pydantic import BaseModel, TypeAdapter, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from py_agent.interfaces.http.events import encode_events, reply_routes
from py_agent.protocol import (
    AgentRuntime,
    ConcurrentRunError,
    JsonValue,
    ReasoningLevel,
    RunRequest,
    SessionPanels,
    SessionWorkspace,
    parse_reasoning_level,
)
from py_agent.protocol.runtime import CompactionOptions

HTTP_CREATED = 201
HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404
HTTP_CONFLICT = 409


class _ArgumentsBody(BaseModel):
    arguments: str = ""


_COMPACT_OPTIONS = TypeAdapter(CompactionOptions)


class _ForkBody(BaseModel):
    run_id: str | None = None
    label: str | None = None


class _RenameBody(BaseModel):
    label: str


def _extract_user_content(content: str | Sequence[ContentPart]) -> str:
    if isinstance(content, str):
        return content
    parts = [part.text for part in content if isinstance(part, TextPart)]
    return "\n".join(parts)


def _run_request_from_ag_ui_input(run_input: RunAgentInput) -> RunRequest:
    prompt = ""
    images = ()
    message_id = None
    for message in reversed(run_input.messages):
        if isinstance(message, UserMessage):
            prompt = _extract_user_content(message.content)
            message_id = message.id
            if isinstance(message.content, list):
                images = tuple(
                    part.source
                    for part in message.content
                    if isinstance(part, ImagePart) and isinstance(part.source, DataSource)
                )
            break
    if not images and len(prompt.strip()) == 0:
        msg = "AG-UI RunAgentInput must include a non-empty user message."
        raise ValueError(msg)
    if len(run_input.thread_id.strip()) == 0:
        msg = "threadId must be non-empty."
        raise ValueError(msg)

    model_override: str | None = None
    reasoning_effort: ReasoningLevel | None = None
    interactive = False
    fast_mode = None
    references: tuple[str, ...] = ()
    if isinstance(run_input.forwarded_props, dict):
        interactive = run_input.forwarded_props.get("interactive") is True
        references = run_input.forwarded_props.get("fileReferences", ())
        fast_mode = run_input.forwarded_props.get("fastMode")
        if fast_mode is not None and not isinstance(fast_mode, bool):
            msg = "fastMode must be a boolean"
            raise ValueError(msg)
        raw_override = run_input.forwarded_props.get("modelOverride")
        if isinstance(raw_override, str) and len(raw_override.strip()) > 0:
            model_override = raw_override
        reasoning_effort = parse_reasoning_level(run_input.forwarded_props.get("reasoningEffort"))

    state: dict[str, JsonValue] = run_input.state if isinstance(run_input.state, dict) else {}
    return RunRequest(
        thread_id=run_input.thread_id.strip(),
        run_id=run_input.run_id,
        prompt=prompt,
        user_message_id=message_id,
        images=images,
        interactive=interactive,
        file_references=references,
        model_override=model_override,
        fast_mode=fast_mode,
        reasoning_effort=reasoning_effort,
        state=state,
    )


def parse_agent_payload(raw_body: bytes) -> RunRequest:
    """Parse either a standard AG-UI 1.0 RunAgentInput or a Py RunRequest payload."""
    try:
        parsed_json = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        msg = f"Invalid JSON payload: {exc}"
        raise ValueError(msg) from exc

    if isinstance(parsed_json, dict) and "prompt" in parsed_json:
        req = RunRequest.model_validate(parsed_json)
        if not req.thread_id.strip() or (not req.prompt.strip() and not req.images):
            msg = "A thread_id and either prompt text or images are required."
            raise ValueError(msg)
        return req.model_copy(update={"thread_id": req.thread_id.strip()})
    run_input = RunAgentInput.model_validate(parsed_json)
    return _run_request_from_ag_ui_input(run_input)


def _build_agent_routes(runtime: AgentRuntime) -> list[Route]:
    async def workspace_paths(request: Request) -> JSONResponse:
        if not isinstance(catalog := runtime.catalog, SessionWorkspace):
            return JSONResponse([], status_code=HTTP_NOT_FOUND)
        return JSONResponse(await catalog.workspace_paths(request.query_params.get("token")))

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "service": "py", "protocol": "ag-ui/1.0"})

    async def info(request: Request) -> JSONResponse:
        thread_id = request.query_params.get("thread_id", "")
        payload = runtime.session_info(thread_id).model_dump(mode="json")
        return JSONResponse(payload)

    async def run_agent(request: Request) -> Response:
        raw_body = await request.body()
        try:
            run_req = parse_agent_payload(raw_body)
        except (ValueError, ValidationError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_BAD_REQUEST)

        stream = runtime.run_stream(run_req)
        try:
            first_event = await anext(stream, None)
        except ConcurrentRunError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_CONFLICT)

        accept_header = request.headers.get("accept") or "text/event-stream"
        encoder = EventEncoder(accept=accept_header)

        return StreamingResponse(
            encode_events(stream, first_event, encoder),
            media_type=encoder.get_content_type(),
            headers={"Cache-Control": "no-cache"},
        )

    return [
        Route("/health", health, methods=["GET"]),
        Route("/workspace/paths", workspace_paths, methods=["GET"]),
        Route("/info", info, methods=["GET"]),
        Route("/agent", run_agent, methods=["POST"]),
    ]


def _build_model_routes(runtime: AgentRuntime) -> list[Route]:
    async def list_models(_request: Request) -> JSONResponse:
        models = await runtime.catalog.list_models()
        return JSONResponse([item.model_dump(mode="json") for item in models])

    async def reload_runtime(_request: Request) -> JSONResponse:
        try:
            summary = await runtime.catalog.reload()
        except ConcurrentRunError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_CONFLICT)
        except (ValueError, RuntimeError, ImportError, SyntaxError, TypeError, OSError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_BAD_REQUEST)
        return JSONResponse(summary.model_dump(mode="json"))

    return [
        Route("/models", list_models, methods=["GET"]),
        Route("/reload", reload_runtime, methods=["POST"]),
    ]


def _compact_route(runtime: AgentRuntime) -> Route:
    async def compact_session(request: Request) -> JSONResponse:
        thread_id = request.path_params["thread_id"]
        raw = await request.body()
        try:
            options = _COMPACT_OPTIONS.validate_json(raw.strip() or b"{}")
        except ValidationError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_BAD_REQUEST)
        try:
            summary = await runtime.compact_session(thread_id, **options)
        except ConcurrentRunError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_CONFLICT)
        except (ValueError, RuntimeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_BAD_REQUEST)
        return JSONResponse(summary.model_dump(mode="json"))

    return Route("/sessions/{thread_id}/compact", compact_session, methods=["POST"])


def _build_session_routes(runtime: AgentRuntime) -> list[Route]:
    async def list_sessions(_request: Request) -> JSONResponse:
        sessions = await runtime.list_sessions()
        return JSONResponse([item.model_dump(mode="json") for item in sessions])

    async def create_session(_request: Request) -> JSONResponse:
        thread_id = await runtime.new_session()
        return JSONResponse({"threadId": thread_id}, status_code=HTTP_CREATED)

    async def get_messages(request: Request) -> JSONResponse:
        thread_id = request.path_params["thread_id"]
        snapshot = await runtime.load_messages_snapshot(thread_id)
        return JSONResponse(snapshot.model_dump(by_alias=True, mode="json"))

    async def fork_session(request: Request) -> JSONResponse:
        thread_id = request.path_params["thread_id"]
        raw = await request.body()
        try:
            body = _ForkBody.model_validate_json(raw) if len(raw.strip()) > 0 else _ForkBody()
        except ValidationError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_BAD_REQUEST)
        try:
            result = await runtime.fork_session(
                thread_id,
                run_id=body.run_id,
                label=body.label,
            )
        except LookupError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_NOT_FOUND)
        return JSONResponse(result.model_dump(mode="json"), status_code=HTTP_CREATED)

    async def cancel_session(request: Request) -> JSONResponse:
        thread_id = request.path_params["thread_id"]
        return JSONResponse({"cancelled": runtime.cancel(thread_id)})

    return [
        Route("/sessions", list_sessions, methods=["GET"]),
        Route("/sessions", create_session, methods=["POST"]),
        Route("/sessions/{thread_id}/messages", get_messages, methods=["GET"]),
        _compact_route(runtime),
        Route("/sessions/{thread_id}/fork", fork_session, methods=["POST"]),
        Route("/sessions/{thread_id}/cancel", cancel_session, methods=["POST"]),
    ]


def _build_interaction_routes(runtime: AgentRuntime) -> list[Route]:
    async def session_panel(request: Request) -> JSONResponse:
        catalog = runtime.catalog
        if not isinstance(catalog, SessionPanels):
            return JSONResponse({"error": "No panels available."}, status_code=HTTP_NOT_FOUND)
        try:
            body = _ArgumentsBody.model_validate_json(await request.body())
            view = await catalog.session_panel(
                request.path_params["plugin"], request.path_params["thread_id"], body.arguments
            )
        except ConcurrentRunError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_CONFLICT)
        except LookupError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_NOT_FOUND)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_BAD_REQUEST)
        return JSONResponse(view.model_dump(mode="json"))

    return [
        Route("/sessions/{thread_id}/panels/{plugin}", session_panel, methods=["POST"]),
        *reply_routes(runtime),
    ]


def _build_session_mutation_routes(runtime: AgentRuntime) -> list[Route]:
    async def rename_session(request: Request) -> JSONResponse:
        thread_id = request.path_params["thread_id"]
        raw = await request.body()
        try:
            body = _RenameBody.model_validate_json(raw)
            summary = await runtime.catalog.rename_session(thread_id, body.label)
        except (ValidationError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_BAD_REQUEST)
        return JSONResponse(summary.model_dump(mode="json"))

    async def delete_session(request: Request) -> JSONResponse:
        thread_id = request.path_params["thread_id"]
        return JSONResponse({"deleted": await runtime.catalog.delete_session(thread_id)})

    return [
        Route("/sessions/{thread_id}", rename_session, methods=["PATCH"]),
        Route("/sessions/{thread_id}", delete_session, methods=["DELETE"]),
    ]


def _build_skill_routes(runtime: AgentRuntime) -> list[Route]:
    async def list_skills(_request: Request) -> JSONResponse:
        summaries = await runtime.list_skill_summaries()
        return JSONResponse([item.model_dump(mode="json") for item in summaries])

    async def render_skill(request: Request) -> JSONResponse:
        skill_name = request.path_params["skill_name"]
        raw = await request.body()
        try:
            body = (
                _ArgumentsBody.model_validate_json(raw)
                if len(raw.strip()) > 0
                else _ArgumentsBody()
            )
        except ValidationError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_BAD_REQUEST)
        try:
            rendered = await runtime.render_skill_prompt(skill_name, body.arguments)
        except LookupError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_NOT_FOUND)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=HTTP_BAD_REQUEST)
        return JSONResponse({"prompt": rendered})

    return [
        Route("/skills", list_skills, methods=["GET"]),
        Route("/skills/{skill_name}/render", render_skill, methods=["POST"]),
    ]


def create_http_app(runtime: AgentRuntime) -> Starlette:
    """Create the AG-UI 1.0 Starlette ASGI app wrapping the given AgentRuntime."""

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncGenerator[None]:
        async with runtime:
            yield

    routes = [
        *_build_agent_routes(runtime),
        *_build_model_routes(runtime),
        *_build_session_routes(runtime),
        *_build_session_mutation_routes(runtime),
        *_build_interaction_routes(runtime),
        *_build_skill_routes(runtime),
    ]
    return Starlette(routes=routes, lifespan=lifespan)
