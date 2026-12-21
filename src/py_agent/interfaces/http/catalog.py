"""Remote model and session catalog and shared HTTP helpers."""

from collections.abc import Awaitable, Callable
from urllib.parse import quote

import httpx2
from pydantic import TypeAdapter

from py_agent.protocol import (
    ApprovalReply,
    CheckpointRef,
    ConcurrentRunError,
    ForkResult,
    ModelCatalogEntry,
    PanelView,
    QuestionReply,
    ReloadSummary,
    SessionInfo,
    SessionSummary,
)

MODEL_LIST_ADAPTER: TypeAdapter[list[ModelCatalogEntry]] = TypeAdapter(list[ModelCatalogEntry])


HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404

HTTP_CONFLICT = 409


def quote_segment(segment: str) -> str:
    return quote(segment, safe="")


def error_detail(resp: httpx2.Response, fallback: str) -> str:
    try:
        parsed = resp.json()
    except ValueError:
        text = resp.text.strip()
        return text if len(text) > 0 else fallback
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
        return parsed["error"]
    return fallback


class RemoteRuntimeCatalog:
    """HTTP-backed model discovery and session metadata collaborator."""

    def __init__(
        self,
        require_client: Callable[[], httpx2.AsyncClient],
        refresh: Callable[[], Awaitable[None]],
        on_reload: Callable[[], None] | None = None,
    ) -> None:
        self._refresh = refresh
        self._on_reload = on_reload
        self._require_client = require_client
        self.thread_info: dict[str, SessionInfo] = {}

    async def refresh_session_info(self, thread_id: str) -> None:
        """Keep the last known inventory when a metadata refresh fails after a settled turn."""
        try:
            info = await self._require_client().get("/info", params={"thread_id": thread_id})
            info.raise_for_status()
            self.thread_info[thread_id] = SessionInfo.model_validate(info.json())
        except httpx2.HTTPError, ValueError:
            return

    async def answer_question(self, thread_id: str, reply: QuestionReply) -> None:
        await self._reply(thread_id, "answers", reply)

    async def answer_approval(self, thread_id: str, reply: ApprovalReply) -> None:
        await self._reply(thread_id, "approvals", reply)

    async def _reply(
        self, thread_id: str, route: str, reply: ApprovalReply | QuestionReply
    ) -> None:
        path = f"/sessions/{quote_segment(thread_id)}/{route}"
        try:
            resp = await self._require_client().post(path, json=reply.model_dump(mode="json"))
        except httpx2.HTTPError as exc:
            msg = f"Could not send the answer: {exc}"
            raise RuntimeError(msg) from exc
        if resp.status_code == HTTP_NOT_FOUND:
            raise LookupError(error_detail(resp, "Request no longer active."))
        if resp.status_code >= HTTP_BAD_REQUEST:
            raise ValueError(error_detail(resp, "Invalid answer."))

    async def workspace_paths(self, token: str | None = None) -> list[str]:
        params = {} if token is None else {"token": token}
        try:
            response = await self._require_client().get("/workspace/paths", params=params)
            if response.status_code == HTTP_NOT_FOUND:
                return []
            response.raise_for_status()
        except httpx2.HTTPError as exc:
            msg = "Could not load runtime workspace paths."
            raise RuntimeError(msg) from exc
        return TypeAdapter(list[str]).validate_json(response.content)

    async def session_panel(self, plugin: str, thread_id: str, argument: str = "") -> PanelView:
        path = f"/sessions/{quote_segment(thread_id)}/panels/{quote_segment(plugin)}"
        try:
            resp = await self._require_client().post(path, json={"arguments": argument})
        except httpx2.HTTPError as exc:
            msg = f"Cannot load panel: {exc}"
            raise RuntimeError(msg) from exc
        if resp.status_code == HTTP_CONFLICT:
            raise ConcurrentRunError(error_detail(resp, "Session busy."))
        if resp.status_code >= HTTP_BAD_REQUEST:
            raise ValueError(error_detail(resp, "Cannot load panel."))
        return PanelView.model_validate(resp.json())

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
            f"/sessions/{quote_segment(thread_id)}",
            json={"label": label},
        )
        if resp.status_code >= HTTP_BAD_REQUEST:
            raise ValueError(error_detail(resp, f"Failed to rename session '{thread_id}'."))
        return SessionSummary.model_validate(resp.json())

    async def delete_session(self, thread_id: str) -> bool:
        """Hide/delete a remote persisted session thread."""
        client = self._require_client()
        resp = await client.delete(f"/sessions/{quote_segment(thread_id)}")
        if resp.status_code == HTTP_CONFLICT:
            raise ConcurrentRunError(error_detail(resp, "Session busy."))
        resp.raise_for_status()
        return bool(resp.json().get("deleted", False))

    async def latest_checkpoint(self, thread_id: str) -> CheckpointRef | None:
        """Fetch the latest settled checkpoint for a remote session thread."""
        client = self._require_client()
        resp = await client.get(f"/sessions/{quote_segment(thread_id)}/checkpoint")
        if resp.status_code == HTTP_NOT_FOUND:
            return None
        resp.raise_for_status()
        raw = resp.json().get("checkpoint")
        return CheckpointRef.model_validate(raw) if raw is not None else None

    async def fork_checkpoint(
        self,
        thread_id: str,
        checkpoint: CheckpointRef,
        *,
        label: str | None = None,
    ) -> ForkResult:
        """Fork a remote session thread from an exact settled CheckpointRef."""
        client = self._require_client()
        resp = await client.post(
            f"/sessions/{quote_segment(thread_id)}/fork",
            json={"checkpoint": checkpoint.model_dump(mode="json"), "label": label},
        )
        if resp.status_code == HTTP_CONFLICT:
            raise ConcurrentRunError(error_detail(resp, "Session busy."))
        if resp.status_code == HTTP_NOT_FOUND:
            raise LookupError(error_detail(resp, f"No checkpoint found for '{thread_id}'."))
        if resp.status_code >= HTTP_BAD_REQUEST:
            raise ValueError(error_detail(resp, f"Failed to fork session '{thread_id}'."))
        return ForkResult.model_validate(resp.json())

    async def reload(self) -> ReloadSummary:
        """Trigger a remote runtime reload and return the refreshed summary."""
        client = self._require_client()
        resp = await client.post("/reload")
        if resp.status_code == HTTP_CONFLICT:
            raise ConcurrentRunError(error_detail(resp, "Cannot reload while a run is active."))
        if resp.status_code >= HTTP_BAD_REQUEST:
            raise ValueError(error_detail(resp, "Cannot reload."))
        await self._refresh()
        if self._on_reload is not None:
            try:
                self._on_reload()
            except (RuntimeError, OSError, ValueError, ImportError, SyntaxError, TypeError) as exc:
                msg = f"Server reloaded, but local client plugins could not reload: {exc}"
                raise RuntimeError(msg) from exc
        return ReloadSummary.model_validate(resp.json())
