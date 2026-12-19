"""Remote AG-UI 1.0 HTTP/SSE client implementing AgentRuntime over httpx2."""

import asyncio
from collections.abc import AsyncIterator, Callable
from types import TracebackType
from typing import Self
from urllib.parse import quote
from uuid import uuid4

import httpx2
from ag_ui.core import (
    BaseEvent,
    Event,
    MessagesSnapshotEvent,
    RunAgentInput,
    UserMessage,
)
from pydantic import TypeAdapter

from py_agent.protocol import (
    CompactionSummary,
    ConcurrentRunError,
    ForkResult,
    ModelCatalogEntry,
    ReloadSummary,
    RunRequest,
    SessionInfo,
    SessionSummary,
    SkillSummary,
)

EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)
SESSION_LIST_ADAPTER: TypeAdapter[list[SessionSummary]] = TypeAdapter(list[SessionSummary])
SKILL_LIST_ADAPTER: TypeAdapter[list[SkillSummary]] = TypeAdapter(list[SkillSummary])
MODEL_LIST_ADAPTER: TypeAdapter[list[ModelCatalogEntry]] = TypeAdapter(list[ModelCatalogEntry])

DEFAULT_HTTP_TIMEOUT_SECONDS = 120.0
HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404
HTTP_CONFLICT = 409


def _quote_segment(segment: str) -> str:
    return quote(segment, safe="")


def _error_detail(resp: httpx2.Response, fallback: str) -> str:
    try:
        parsed = resp.json()
    except ValueError:
        text = resp.text.strip()
        return text if len(text) > 0 else fallback
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
        return parsed["error"]
    return fallback


class _RemoteRuntimeCatalog:
    """HTTP-backed model discovery and session metadata collaborator."""

    def __init__(self, require_client: Callable[[], httpx2.AsyncClient]) -> None:
        self._require_client = require_client

    async def list_models(self) -> list[ModelCatalogEntry]:
        """Fetch selectable models from the remote server."""
        client = self._require_client()
        resp = await client.get("/models")
        resp.raise_for_status()
        return MODEL_LIST_ADAPTER.validate_python(resp.json())

    async def rename_session(self, thread_id: str, label: str) -> SessionSummary:
        """Persist a display name for a remote session thread."""
        client = self._require_client()
        resp = await client.patch(
            f"/sessions/{_quote_segment(thread_id)}",
            json={"label": label},
        )
        if resp.status_code >= HTTP_BAD_REQUEST:
            raise ValueError(_error_detail(resp, f"Failed to rename session '{thread_id}'."))
        return SessionSummary.model_validate(resp.json())

    async def delete_session(self, thread_id: str) -> bool:
        """Hide/delete a remote persisted session thread."""
        client = self._require_client()
        resp = await client.delete(f"/sessions/{_quote_segment(thread_id)}")
        resp.raise_for_status()
        return bool(resp.json().get("deleted", False))

    async def reload(self) -> ReloadSummary:
        """Trigger a remote runtime reload and return the refreshed summary."""
        client = self._require_client()
        resp = await client.post("/reload")
        if resp.status_code == HTTP_CONFLICT:
            raise ConcurrentRunError(_error_detail(resp, "Cannot reload while a run is active."))
        resp.raise_for_status()
        return ReloadSummary.model_validate(resp.json())


class RemoteHttpRuntime:
    """AgentRuntime client talking to a remote Py AG-UI 1.0 HTTP/SSE server."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._transport = transport
        self._client: httpx2.AsyncClient | None = None
        self._cached_info = SessionInfo(
            thread_id="",
            model="remote",
            workspace=self._base_url,
            skills_count=0,
            tool_names=[],
        )
        self._cached_skills: list[str] = []
        self._cancel_flags: dict[str, asyncio.Event] = {}
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._catalog = _RemoteRuntimeCatalog(self._require_client)

    async def __aenter__(self) -> Self:
        """Open the httpx2 client and hydrate initial remote server metadata."""
        client = httpx2.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout,
            transport=self._transport,
        )
        self._client = client
        try:
            await self._refresh_metadata()
        except BaseException:
            await client.aclose()
            self._client = None
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
        /,
    ) -> None:
        """Close the underlying httpx2 client cleanly."""
        _ = (exc_type, exc_val, exc_tb)
        for task in list(self._background_tasks):
            task.cancel()
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _require_client(self) -> httpx2.AsyncClient:
        if self._client is None:
            msg = "RemoteHttpRuntime must be entered with `async with` before use."
            raise RuntimeError(msg)
        return self._client

    async def _refresh_metadata(self) -> None:
        client = self._require_client()
        info_resp = await client.get("/info")
        info_resp.raise_for_status()
        self._cached_info = SessionInfo.model_validate(info_resp.json())
        skills = await self.list_skill_summaries()
        self._cached_skills = [item.name for item in skills if item.user_invocable]

    def session_info(self, thread_id: str) -> SessionInfo:
        """Return cached remote session info scoped to the given thread ID."""
        return self._cached_info.model_copy(
            update={"thread_id": thread_id, "skills_count": len(self._cached_skills)}
        )

    async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        """POST an AG-UI 1.0 RunAgentInput and stream parsed BaseEvent instances over SSE."""
        client = self._require_client()
        run_id = request.run_id if request.run_id is not None else f"run-{uuid4().hex[:12]}"
        forwarded: dict[str, str] = {}
        if request.model_override is not None:
            forwarded["modelOverride"] = request.model_override
        if request.reasoning_effort is not None:
            forwarded["reasoningEffort"] = (
                "off" if request.reasoning_effort is False else request.reasoning_effort
            )
        payload = RunAgentInput(
            thread_id=request.thread_id,
            run_id=run_id,
            state=request.state,
            messages=[UserMessage(id=f"user-{uuid4().hex[:12]}", content=request.prompt)],
            tools=[],
            context=[],
            forwarded_props=forwarded,
        ).model_dump(by_alias=True, mode="json")

        cancel_event = asyncio.Event()
        self._cancel_flags[request.thread_id] = cancel_event
        try:
            async with client.stream(
                "POST",
                "/agent",
                json=payload,
                headers={"Accept": "text/event-stream"},
            ) as response:
                if response.status_code == HTTP_CONFLICT:
                    await response.aread()
                    raise ConcurrentRunError(
                        _error_detail(response, f"Active run conflict on '{request.thread_id}'.")
                    )
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if cancel_event.is_set():
                        break
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if len(data) == 0:
                        continue
                    yield EVENT_ADAPTER.validate_json(data)
        except httpx2.HTTPError as exc:
            msg = f"Remote server request failed: {exc}"
            raise RuntimeError(msg) from exc
        finally:
            self._cancel_flags.pop(request.thread_id, None)

    def cancel(self, thread_id: str) -> bool:
        """Signal local stream abort and fire a safe async cancel request to the server."""
        flag = self._cancel_flags.get(thread_id)
        if flag is None:
            return False
        flag.set()
        if self._client is not None:
            task = asyncio.create_task(self._post_cancel(thread_id))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        return True

    async def _post_cancel(self, thread_id: str) -> None:
        if self._client is None:
            return
        try:
            await self._client.post(f"/sessions/{_quote_segment(thread_id)}/cancel")
        except httpx2.HTTPError:
            return

    async def list_sessions(self) -> list[SessionSummary]:
        """Fetch persisted session summaries from the remote server."""
        client = self._require_client()
        resp = await client.get("/sessions")
        resp.raise_for_status()
        return SESSION_LIST_ADAPTER.validate_python(resp.json())

    async def new_session(self) -> str:
        """Allocate a new session thread ID on the remote server."""
        client = self._require_client()
        resp = await client.post("/sessions")
        resp.raise_for_status()
        data = resp.json()
        return str(data["threadId"])

    async def load_messages_snapshot(self, thread_id: str) -> MessagesSnapshotEvent:
        """Fetch a persisted thread's AG-UI 1.0 MessagesSnapshotEvent."""
        client = self._require_client()
        resp = await client.get(f"/sessions/{_quote_segment(thread_id)}/messages")
        resp.raise_for_status()
        return MessagesSnapshotEvent.model_validate(resp.json())

    async def compact_session(
        self,
        thread_id: str,
        *,
        keep_recent_messages: int = 6,
    ) -> CompactionSummary:
        """Request explicit history compaction on the remote server."""
        client = self._require_client()
        resp = await client.post(
            f"/sessions/{_quote_segment(thread_id)}/compact",
            json={"keep_recent_messages": keep_recent_messages},
        )
        resp.raise_for_status()
        return CompactionSummary.model_validate(resp.json())

    async def fork_session(
        self,
        thread_id: str,
        *,
        run_id: str | None = None,
        label: str | None = None,
    ) -> ForkResult:
        """Fork a remote session branch from a persisted checkpoint."""
        client = self._require_client()
        resp = await client.post(
            f"/sessions/{_quote_segment(thread_id)}/fork",
            json={"run_id": run_id, "label": label},
        )
        if resp.status_code == HTTP_NOT_FOUND:
            raise LookupError(_error_detail(resp, f"No checkpoint found for '{thread_id}'."))
        resp.raise_for_status()
        return ForkResult.model_validate(resp.json())

    def list_skills(self) -> list[str]:
        """Return cached user-invocable skill names fetched from the remote server."""
        return list(self._cached_skills)

    async def list_skill_summaries(self) -> list[SkillSummary]:
        """Fetch discovered skill summaries from the remote server."""
        client = self._require_client()
        resp = await client.get("/skills")
        resp.raise_for_status()
        summaries = SKILL_LIST_ADAPTER.validate_python(resp.json())
        self._cached_skills = [item.name for item in summaries if item.user_invocable]
        return summaries

    async def render_skill_prompt(self, skill_name: str, arguments: str = "") -> str:
        """Render a remote user-invocable skill with optional arguments."""
        if len(skill_name.strip()) == 0:
            msg = "Unknown skill: "
            raise LookupError(msg)
        client = self._require_client()
        resp = await client.post(
            f"/skills/{_quote_segment(skill_name)}/render",
            json={"arguments": arguments},
        )
        if resp.status_code == HTTP_NOT_FOUND:
            raise LookupError(_error_detail(resp, f"Unknown skill: {skill_name}"))
        if resp.status_code >= HTTP_BAD_REQUEST:
            raise ValueError(_error_detail(resp, f"Failed to render skill '{skill_name}'."))
        return str(resp.json()["prompt"])

    @property
    def catalog(self) -> _RemoteRuntimeCatalog:
        """Return the remote model-discovery and session-metadata collaborator."""
        return self._catalog
