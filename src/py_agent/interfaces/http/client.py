"""Remote AG-UI 1.0 HTTP/SSE client implementing AgentRuntime over httpx2."""

import asyncio
from collections.abc import AsyncIterator, Callable
from types import TracebackType
from typing import Self, Unpack
from uuid import uuid4

import httpx2
from ag_ui.core import (
    BaseEvent,
    Event,
    MessagesSnapshotEvent,
    RunAgentInput,
)
from pydantic import TypeAdapter

from py_agent.interfaces.http.catalog import (
    HTTP_BAD_REQUEST,
    HTTP_CONFLICT,
    HTTP_NOT_FOUND,
    RemoteRuntimeCatalog,
    error_detail,
    quote_segment,
)
from py_agent.protocol import (
    CompactionSummary,
    ConcurrentRunError,
    ForkResult,
    RunRequest,
    SessionInfo,
    SessionSummary,
    SkillSummary,
    SteerRequest,
)
from py_agent.protocol.runtime import CompactionOptions

EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)
SESSION_LIST_ADAPTER: TypeAdapter[list[SessionSummary]] = TypeAdapter(list[SessionSummary])
SKILL_LIST_ADAPTER: TypeAdapter[list[SkillSummary]] = TypeAdapter(list[SkillSummary])
DEFAULT_HTTP_TIMEOUT_SECONDS = 120.0


def _forwarded_props(request: RunRequest) -> dict[str, str | int | bool | list[str]]:
    forwarded: dict[str, str | int | bool | list[str]] = {
        "interactive": request.interactive,
        "fileReferences": list(request.file_references),
    }
    if request.model_override is not None:
        forwarded["modelOverride"] = request.model_override
    if request.fast_mode is not None:
        forwarded["fastMode"] = request.fast_mode
    if request.reasoning_effort is not None:
        forwarded["reasoningEffort"] = (
            "off" if request.reasoning_effort is False else request.reasoning_effort
        )
    if request.context_window is not None:
        forwarded["contextWindow"] = request.context_window
    return forwarded


async def _check_stream_response(response: httpx2.Response, thread_id: str) -> None:
    if response.status_code == HTTP_CONFLICT:
        await response.aread()
        raise ConcurrentRunError(error_detail(response, f"Active run conflict on '{thread_id}'."))
    if response.status_code == HTTP_BAD_REQUEST:
        await response.aread()
        raise ValueError(error_detail(response, "Invalid turn settings."))
    response.raise_for_status()


class RemoteTurnControl:
    """Address a running HTTP stream without replacing the request or its connection."""

    def __init__(self) -> None:
        self._client: httpx2.AsyncClient | None = None
        self._cancel_flags: dict[str, asyncio.Event] = {}
        self._background_tasks: set[asyncio.Task[None]] = set()

    def _require_client(self) -> httpx2.AsyncClient:
        if self._client is None:
            msg = "RemoteHttpRuntime must be entered with `async with` before use."
            raise RuntimeError(msg)
        return self._client

    async def steer(self, thread_id: str, request: SteerRequest) -> bool:
        try:
            response = await self._require_client().post(
                f"/sessions/{quote_segment(thread_id)}/steer", json=request.model_dump(mode="json")
            )
            response.raise_for_status()
            return response.json()["accepted"] is True
        except httpx2.HTTPError as exc:
            msg = f"Could not steer the remote turn: {exc}"
            raise RuntimeError(msg) from exc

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
            await self._client.post(f"/sessions/{quote_segment(thread_id)}/cancel")
        except httpx2.HTTPError:
            return


class RemoteHttpRuntime(RemoteTurnControl):
    """AgentRuntime client talking to a remote Py AG-UI 1.0 HTTP/SSE server."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
        transport: httpx2.AsyncBaseTransport | None = None,
        on_reload: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._transport = transport
        self._cached_info = SessionInfo(
            thread_id="",
            model="remote",
            workspace=self._base_url,
            skills_count=0,
            tool_names=[],
        )
        self._cached_skills: list[str] = []
        self._catalog = RemoteRuntimeCatalog(
            self._require_client, self._refresh_metadata, on_reload
        )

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

    async def _refresh_metadata(self) -> None:
        client = self._require_client()
        info_resp = await client.get("/info")
        info_resp.raise_for_status()
        self._catalog.thread_info.clear()
        self._cached_info = SessionInfo.model_validate(info_resp.json())
        skills = await self.list_skill_summaries()
        self._cached_skills = [item.name for item in skills if item.user_invocable]

    def session_info(self, thread_id: str) -> SessionInfo:
        """Return cached remote session info scoped to the given thread ID."""
        return self._catalog.thread_info.get(thread_id, self._cached_info).model_copy(
            update={"thread_id": thread_id, "skills_count": len(self._cached_skills)}
        )

    async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        """POST an AG-UI 1.0 RunAgentInput and stream parsed BaseEvent instances over SSE."""
        client = self._require_client()
        run_id = request.run_id if request.run_id is not None else f"run-{uuid4().hex[:12]}"
        payload = RunAgentInput(
            thread_id=request.thread_id,
            run_id=run_id,
            state=request.state,
            messages=[request.user_message(request.prompt)],
            tools=[],
            context=[],
            forwarded_props=_forwarded_props(request),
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
                await _check_stream_response(response, request.thread_id)
                async for line in response.aiter_lines():
                    if cancel_event.is_set():
                        break
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if len(data) == 0:
                        continue
                    yield EVENT_ADAPTER.validate_json(data)
            if not cancel_event.is_set():
                await self._catalog.refresh_session_info(request.thread_id)
        except httpx2.HTTPError as exc:
            msg = f"Remote server request failed: {exc}"
            raise RuntimeError(msg) from exc
        finally:
            self._cancel_flags.pop(request.thread_id, None)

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
        resp = await client.get(f"/sessions/{quote_segment(thread_id)}/messages")
        resp.raise_for_status()
        return MessagesSnapshotEvent.model_validate(resp.json())

    async def compact_session(
        self, thread_id: str, **options: Unpack[CompactionOptions]
    ) -> CompactionSummary:
        """Request explicit history compaction on the remote server."""
        client = self._require_client()
        resp = await client.post(
            f"/sessions/{quote_segment(thread_id)}/compact",
            json=options,
        )
        if resp.status_code == HTTP_CONFLICT:
            raise ConcurrentRunError(error_detail(resp, "Session busy."))
        if resp.status_code >= HTTP_BAD_REQUEST:
            raise ValueError(error_detail(resp, "Compaction failed."))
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
            f"/sessions/{quote_segment(thread_id)}/fork",
            json={"run_id": run_id, "label": label},
        )
        if resp.status_code == HTTP_CONFLICT:
            raise ConcurrentRunError(error_detail(resp, "Session busy."))
        if resp.status_code == HTTP_NOT_FOUND:
            raise LookupError(error_detail(resp, f"No checkpoint found for '{thread_id}'."))
        if resp.status_code >= HTTP_BAD_REQUEST:
            raise ValueError(error_detail(resp, f"Failed to fork session '{thread_id}'."))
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
            f"/skills/{quote_segment(skill_name)}/render",
            json={"arguments": arguments},
        )
        if resp.status_code == HTTP_NOT_FOUND:
            raise LookupError(error_detail(resp, f"Unknown skill: {skill_name}"))
        if resp.status_code >= HTTP_BAD_REQUEST:
            raise ValueError(error_detail(resp, f"Failed to render skill '{skill_name}'."))
        return str(resp.json()["prompt"])

    @property
    def catalog(self) -> RemoteRuntimeCatalog:
        """Return the remote model-discovery and session-metadata collaborator."""
        return self._catalog
