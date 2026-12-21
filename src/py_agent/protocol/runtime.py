"""Transport-agnostic AG-UI 1.0 runtime contract for all Py interfaces."""

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from types import TracebackType
from typing import Protocol, Self, TypedDict, runtime_checkable

from ag_ui.core import BaseEvent, MessagesSnapshotEvent
from pydantic import BaseModel, ConfigDict, StrictBool

from py_agent.protocol.models import (
    ApprovalReply,
    CompactionSummary,
    ForkResult,
    ModelCatalogEntry,
    PanelView,
    QuestionReply,
    ReloadSummary,
    RunRequest,
    SessionInfo,
    SessionSummary,
    SkillSummary,
    SteerRequest,
)


@runtime_checkable
class CachedModels(Protocol):
    """Optional fast path for local catalogs that also support live refresh."""

    def cached_models(self) -> list[ModelCatalogEntry] | None: ...


@runtime_checkable
class CachedSessionInfo(Protocol):
    """A client whose cached session details can change between turns."""

    async def refresh_session_info(self, thread_id: str) -> None: ...


@runtime_checkable
class SessionApprovals(Protocol):
    """Dedicated reply channel for live tool approvals."""

    async def answer_approval(self, thread_id: str, reply: ApprovalReply) -> None: ...


@runtime_checkable
class SessionQuestions(Protocol):
    """Optional reply channel for interactive turns."""

    async def answer_question(self, thread_id: str, reply: QuestionReply) -> None: ...


@runtime_checkable
class SessionWorkspace(Protocol):
    """Optional runtime-owned file suggestions. File contents travel only with a turn."""

    async def workspace_paths(self, token: str | None = None) -> list[str]: ...


@runtime_checkable
class SessionPanels(Protocol):
    """Optional session actions exposed by local and HTTP catalogs."""

    async def session_panel(self, plugin: str, thread_id: str, argument: str = "") -> PanelView: ...


class CheckpointRef(BaseModel):
    """Exact identity of a settled persisted checkpoint."""

    model_config = ConfigDict(frozen=True)
    run_id: str
    step_index: int
    timestamp: datetime
    idempotency_key: str | None = None


@runtime_checkable
class SessionCheckpoints(Protocol):
    """Optional settled-checkpoint discovery and pinned fork operations."""

    async def latest_checkpoint(self, thread_id: str) -> CheckpointRef | None: ...

    async def fork_checkpoint(
        self,
        thread_id: str,
        checkpoint: CheckpointRef,
        *,
        label: str | None = None,
    ) -> ForkResult: ...


@runtime_checkable
class CompactionAdmission(Protocol):
    """Optional exclusive admission context for pre-checking compaction ownership."""

    def enter_compaction(self, thread_id: str) -> AbstractAsyncContextManager[None]: ...


class RuntimeCatalog(Protocol):
    """Collaborator contract for model discovery and session metadata management."""

    async def list_models(self) -> list[ModelCatalogEntry]:
        """Return selectable models across authenticated subscription and API providers."""
        ...

    async def rename_session(self, thread_id: str, label: str) -> SessionSummary:
        """Persist a human-readable display name for the given session thread."""
        ...

    async def delete_session(self, thread_id: str) -> bool:
        """Archive/hide a persisted session thread from interactive session lists."""
        ...

    async def reload(self) -> ReloadSummary:
        """Reload settings, skills, agents, plugins, and rebuild the agent in place."""
        ...


class CompactionOptions(TypedDict, total=False):
    """Optional parameters shared by the local and HTTP compaction interfaces."""

    keep_recent_messages: int | None
    focus: str | None
    model_override: str | None
    fast_mode: StrictBool | None


class TurnControl(Protocol):
    """Operations addressing an existing turn, including over HTTP."""

    async def steer(self, thread_id: str, request: SteerRequest) -> bool:
        """Accept or withdraw a steer. Submit declined input as a separate turn once idle."""
        ...

    def cancel(self, thread_id: str) -> bool:
        """Cancel an in-flight run for the given thread, if active."""
        ...


class AgentRuntime(TurnControl, Protocol):
    """Abstract runtime boundary producing AG-UI 1.0 events for any interface."""

    async def __aenter__(self) -> Self:
        """Acquire runtime resources."""
        ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
        /,
    ) -> None:
        """Release runtime resources."""
        ...

    def session_info(self, thread_id: str) -> SessionInfo:
        """Return runtime status for display in interface chrome."""
        ...

    def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        """Execute a turn and stream AG-UI 1.0 events."""
        ...

    async def list_sessions(self) -> list[SessionSummary]:
        """List persisted conversation threads."""
        ...

    async def new_session(self) -> str:
        """Allocate and return a new thread identifier."""
        ...

    async def load_messages_snapshot(self, thread_id: str) -> MessagesSnapshotEvent:
        """Load persisted thread messages as an AG-UI 1.0 MessagesSnapshotEvent."""
        ...

    async def compact_session(
        self,
        thread_id: str,
        *,
        keep_recent_messages: int | None = None,
        focus: str | None = None,
        model_override: str | None = None,
        fast_mode: bool | None = None,
    ) -> CompactionSummary:
        """Compact idle history with the active model and optional focus."""
        ...

    async def fork_session(
        self,
        thread_id: str,
        *,
        run_id: str | None = None,
        label: str | None = None,
    ) -> ForkResult:
        """Fork a persisted session into a new child branch thread."""
        ...

    def list_skills(self) -> list[str]:
        """Return discovered skill names available to the runtime."""
        ...

    async def list_skill_summaries(self) -> list[SkillSummary]:
        """Return metadata for all discovered skills."""
        ...

    async def render_skill_prompt(self, skill_name: str, arguments: str = "") -> str:
        """Render a user-invocable skill body with optional arguments."""
        ...

    @property
    def catalog(self) -> RuntimeCatalog:
        """Return the model-discovery and session-metadata collaborator."""
        ...
