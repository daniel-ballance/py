"""Boundary models and activity constants for Py's AG-UI 1.0 runtime protocol."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import uuid4

from ag_ui.core import DataSource, ImagePart, TextPart, UserMessage
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, StrictBool

type JsonValue = str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
type ReasoningLevel = Literal["minimal", "low", "medium", "high", "xhigh", "max", False]

_REASONING_LABEL_MAP: dict[str, ReasoningLevel] = {
    "off": False,
    "false": False,
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}


def parse_reasoning_level(raw: object) -> ReasoningLevel | None:
    """Parse a wire or CLI reasoning effort value into a typed ReasoningLevel."""
    if isinstance(raw, bool):
        return False if not raw else "low"
    if isinstance(raw, str):
        return _REASONING_LABEL_MAP.get(raw.strip().lower())
    return None


ACTIVITY_CONTEXT_USAGE = "py.context_usage"
ACTIVITY_CODE_MODE_TOOL = "py.code_mode_tool"
ACTIVITY_CODE_MODE_TOOL_IO = "py.code_mode_tool_io"
ACTIVITY_PANEL_CHANGE = "py.panel_change"
EVENT_APPROVAL = "py.approval"
EVENT_STEERED = "py.steered"
EVENT_QUESTION = "py.question"
EVENT_RELOAD_REQUESTED = "py.reload_requested"
RECOVERY_METADATA_KEY = "py.recovery"


class ReloadRequest(BaseModel):
    """Structured self-reload handoff emitted when the agent invokes `self_reload`."""

    continuation: str
    reason: str | None = None
    expected_tools: list[str] = Field(default_factory=list)
    mode: Literal["reload", "restart"] = "reload"


type PluginSource = Literal["builtin", "global", "project", "entrypoint", "embedded", "external"]


class PluginInfo(BaseModel):
    """Display metadata only. Never include plugin configuration or absolute paths."""

    model_config = ConfigDict(frozen=True)
    name: str
    source: PluginSource
    origin: str = ""
    description: str = ""
    state: Literal["enabled", "disabled", "skipped", "overridden", "failed", "missing"] = "enabled"
    detail: str = ""

    @property
    def location(self) -> str:
        return f"{self.source} · {self.origin}" if self.origin else self.source


class PluginChanges(BaseModel):
    """Changes to registered plugins since the preceding successful load."""

    added: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    changed: list[str] = Field(default_factory=list)


class ReloadSummary(BaseModel):
    """Summary returned after reloading config, skills, agents, plugins, and the Agent."""

    skills_count: int
    agents_count: int
    models_count: int
    plugins: list[str] = Field(default_factory=list)
    plugin_changes: PluginChanges = Field(default_factory=PluginChanges)
    tool_names: list[str] = Field(default_factory=list)
    nested_tool_names: list[str] = Field(default_factory=list)
    deferred_capabilities: list[str] = Field(default_factory=list)
    native_tool_names: list[str] = Field(default_factory=list)
    model: str
    theme: str = "tokyo-night"
    scoped_models: list[str] = Field(default_factory=list)


class ApprovalRequest(BaseModel):
    """One concrete tool invocation awaiting a human decision."""

    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    agent: str
    child_id: str | None = None
    tool: str
    tool_call_id: str | None = None
    arguments: dict[str, JsonValue]
    reason: str
    remember_subject: str | None = None


class ApprovalReply(BaseModel):
    """Only this request may be answered, never an arbitrary tool call."""

    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1, max_length=128)
    decision: Literal["allow", "remember", "deny"]
    feedback: str = Field(default="", max_length=4096)


class QuestionReply(BaseModel):
    """One reply to a live request. Null answers decline the entire batch."""

    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1, max_length=128)
    answers: dict[str, list[str] | Annotated[str, Field(max_length=4096)]] | None


MAX_REFERENCE_PATH = 4096
MAX_REFERENCES = 64


class SteerRequest(BaseModel):
    """Submit a user instruction to one run, or withdraw it by ID with a null prompt."""

    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1, max_length=128)
    run_id: str | None = None
    prompt: str | None = Field(min_length=1)
    file_references: tuple[Annotated[str, Field(max_length=MAX_REFERENCE_PATH)], ...] = Field(
        default=(), max_length=MAX_REFERENCES
    )


class RunRequest(BaseModel):
    """Input for a single agent turn over the AG-UI protocol boundary."""

    thread_id: str
    prompt: str
    user_message_id: str | None = None
    images: tuple[DataSource, ...] = ()
    file_references: tuple[Annotated[str, Field(max_length=MAX_REFERENCE_PATH)], ...] = Field(
        default=(), max_length=MAX_REFERENCES
    )
    interactive: StrictBool = False
    run_id: str | None = None
    model_override: str | None = None
    fast_mode: StrictBool | None = None
    reasoning_effort: ReasoningLevel | None = None
    state: dict[str, JsonValue] = Field(default_factory=dict)

    def user_message(self, prompt: str) -> UserMessage:
        message_id = self.user_message_id or f"user-{uuid4().hex[:12]}"
        if not self.images:
            return UserMessage(id=message_id, content=prompt)
        return UserMessage(
            id=message_id,
            content=[TextPart(text=prompt), *(ImagePart(source=image) for image in self.images)],
        )


class SessionSummary(BaseModel):
    """Summary and tree-lineage metadata for a persisted conversation thread."""

    thread_id: str
    run_count: int
    preview: str | None = None
    latest_prompt: str | None = None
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


class PanelSpec(BaseModel):
    """Declare a session view, its slash commands and the event prefix that refreshes it."""

    command: str
    description: str
    events: str = ""
    live_commands: bool = False
    extra_commands: dict[str, str] = Field(default_factory=dict)

    def command_arguments(self, command: str, argument: str) -> str:
        """Multi-command panels receive the verb. An empty request only refreshes the view."""
        return f"{command} {argument}".strip() if self.extra_commands else argument


class PanelView(BaseModel):
    """Plain text rendered by the active runtime's plugin."""

    text: str = ""
    detail: str = ""
    detail_format: Literal["text", "diff"] = "text"
    expanded: bool = False
    refresh: bool = False
    badge: str = ""
    footer: str = Field(default="", description="Footer status text, shown before the run state.")
    cost_usd: float = Field(
        default=0.0, description="API-rate spend outside the parent's responses, in the total."
    )
    notice: str = ""
    row_styles: list[Literal["heading", "active", "normal", "done", "cancelled", "muted"]] = Field(
        default_factory=list
    )


class PlanStep(BaseModel):
    content: str
    status: Literal["pending", "in_progress", "completed", "blocked", "cancelled"]


class PanelChange(BaseModel):
    """Plain text for a single tool card, including its details at the time of the call."""

    summary: str
    detail: str
    compact: bool = False
    plan: list[PlanStep] | None = None


class BackgroundCompactionStats(BaseModel):
    """Runtime-local background usage, including candidates that were never applied."""

    state: Literal["idle", "preparing", "ready", "failed"] = "idle"
    applied: int = 0
    discarded: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


type CacheDropReason = Literal["likely_expiry", "compaction", "unexplained", "unknown"]


class CacheDrop(BaseModel):
    """Summary of the latest significant prompt-cache drop for one model."""

    model_config = ConfigDict(frozen=True)
    reason: CacheDropReason
    previous_tokens: NonNegativeInt
    reused_tokens: NonNegativeInt


class CacheStats(BaseModel):
    """Aggregate prompt-cache reuse and drop diagnostics for one normalized model identity."""

    model_config = ConfigDict(frozen=True)
    model: str
    reused_tokens: NonNegativeInt | None = None
    last_drop: CacheDrop | None = None


class WorkDiagnostics(BaseModel):
    """Aggregate prompt-cache and speculative-read diagnostics for one execution scope."""

    model_config = ConfigDict(frozen=True)
    scope: Literal["parent", "delegated"]
    cache: tuple[CacheStats, ...] = ()
    claimed: NonNegativeInt = 0
    ready_at_claim: NonNegativeInt = 0
    misses: NonNegativeInt = 0
    evictions: NonNegativeInt = 0


class SessionInfo(BaseModel):
    """Read-only runtime status surfaced to interfaces."""

    thread_id: str
    model: str
    workspace: str
    session_db: str | None = None
    skills_count: int
    tool_names: list[str] = Field(default_factory=list)
    nested_tool_names: list[str] = Field(default_factory=list)
    deferred_capabilities: list[str] = Field(default_factory=list)
    native_tool_names: list[str] = Field(default_factory=list)
    reasoning_effort: str = "low"
    reasoning_levels: list[str] = Field(default_factory=lambda: ["off", "low", "medium", "high"])
    agent_name: str = "py"
    available_agents: list[str] = Field(default_factory=list)
    session_label: str | None = None
    skills_enabled: bool = True
    panels: dict[str, PanelSpec] = Field(default_factory=dict)
    plugin_inventory: list[PluginInfo] = Field(default_factory=list)
    tool_model: str | None = None
    tool_notes: list[str] = Field(default_factory=list)
    background_compaction: BackgroundCompactionStats | None = None
    diagnostics: tuple[WorkDiagnostics, ...] = ()
    session_cost_usd: float | None = Field(
        default=None, description="API-rate spend of the parent's responses over the thread's life."
    )


class ModelCatalogEntry(BaseModel):
    """One selectable model entry surfaced to `/model` and `/scoped-models` pickers."""

    spec: str
    provider: str
    model_id: str
    available: bool = True
    source: str = "subscription"
    reasoning_levels: list[str] = Field(default_factory=list)
    context_window: int | None = None
    max_context_window: int | None = None
    fast_supported: bool | None = None
    fast_mode: bool = False
    daybreak_available: bool | None = None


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
    skip_reason: Literal["not_smaller"] | None = None
    estimated_tokens_before: int | None = None
    estimated_tokens_candidate: int | None = None
