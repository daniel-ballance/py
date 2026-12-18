"""Boundary models for Py's AG-UI 1.0 runtime protocol."""

from datetime import datetime

from pydantic import BaseModel, Field

type JsonValue = str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None


class RunRequest(BaseModel):
    """Input for a single agent turn over the AG-UI protocol boundary."""

    thread_id: str
    prompt: str
    run_id: str | None = None
    model_override: str | None = None
    state: dict[str, JsonValue] = Field(default_factory=dict)


class SessionSummary(BaseModel):
    """Summary metadata for a persisted conversation thread."""

    thread_id: str
    run_count: int
    last_run_id: str | None = None
    last_started_at: datetime | None = None


class SessionInfo(BaseModel):
    """Read-only runtime status surfaced to interfaces."""

    thread_id: str
    model: str
    workspace: str
    skills_count: int
    tool_names: list[str] = Field(default_factory=list)
