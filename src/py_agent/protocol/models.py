"""Boundary models and activity constants for Py's AG-UI 1.0 runtime protocol."""

from datetime import datetime

from pydantic import BaseModel, Field

type JsonValue = str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None

ACTIVITY_CONTEXT_USAGE = "py.context_usage"
ACTIVITY_CODE_MODE_TOOL = "py.code_mode_tool"


class RunRequest(BaseModel):
    """Input for a single agent turn over the AG-UI protocol boundary."""

    thread_id: str
    prompt: str
    run_id: str | None = None
    model_override: str | None = None
    state: dict[str, JsonValue] = Field(default_factory=dict)


class SessionSummary(BaseModel):
    """Summary and tree-lineage metadata for a persisted conversation thread."""

    thread_id: str
    run_count: int
    last_run_id: str | None = None
    last_started_at: datetime | None = None
    parent_thread_id: str | None = None
    parent_run_id: str | None = None
    label: str | None = None


class ForkResult(BaseModel):
    """Result of forking a session branch from a persisted checkpoint."""

    thread_id: str
    parent_thread_id: str
    parent_run_id: str
    label: str | None = None
    message_count: int


class SessionInfo(BaseModel):
    """Read-only runtime status surfaced to interfaces."""

    thread_id: str
    model: str
    workspace: str
    skills_count: int
    tool_names: list[str] = Field(default_factory=list)


class SkillSummary(BaseModel):
    """Metadata for a discovered Agent Skill."""

    name: str
    description: str
    user_invocable: bool = True


class CompactionSummary(BaseModel):
    """Outcome summary returned by an explicit session compaction pass."""

    thread_id: str
    messages_before: int
    messages_after: int
    cleared_tool_returns: int
    compacted: bool
