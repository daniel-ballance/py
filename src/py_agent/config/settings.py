"""Configuration models for Py, including MCP servers and plugin selection."""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StrictBool,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from py_agent.config.keybindings import DEFAULTS, Keybindings
from py_agent.config.paths import bundled_skills_dir, resolve_py_home, workspace_state_dir
from py_agent.config.providers import (
    ChatGPTOverride,
    ClaudeOverride,
    CodexBaseUrl,
    ModelOverrides,
    canonical_model_spec,
    canonical_overrides,
)

type DeliveryMode = Literal["one-at-a-time", "all"]
type ReasoningEffort = Literal["minimal", "low", "medium", "high", "xhigh", "max"] | bool

_LABEL_TO_EFFORT: dict[str, ReasoningEffort] = {
    "off": False,
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}


def label_to_reasoning_level(label: str) -> ReasoningEffort | None:
    """Convert a reasoning label string into a ReasoningEffort, or None if invalid."""
    return _LABEL_TO_EFFORT.get(label.strip().lower())


def reasoning_level_to_label(level: ReasoningEffort) -> str:
    """Format a ReasoningEffort as its user-facing label."""
    if level is False:
        return "off"
    if level is True:
        return "medium"
    return level


DEFAULT_SYSTEM_INSTRUCTIONS = (
    "You are Py, a concise, pragmatic coding agent operating inside the user's workspace. "
    "Batch file, search, edit, and shell operations in Python via run_code. "
    "Keep answers direct and grounded in verified tool output."
)


class McpServerConfig(BaseModel):
    """HTTP, stdio, or an in-process factory contributed under this server name."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    description: str = ""
    url: HttpUrl | None = Field(default=None, repr=False)
    headers: dict[str, str] = Field(default_factory=dict, repr=False)
    command: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None
    args: list[str] = Field(default_factory=list, repr=False)
    env: dict[str, str] = Field(default_factory=dict, repr=False)
    allowed_tools: list[str] | None = None
    inline_schemas: StrictBool | None = None

    @model_validator(mode="after")
    def validate_transport(self) -> Self:
        if self.url is not None and self.command is not None:
            msg = "Choose one MCP transport (url or command)."
            raise ValueError(msg)
        if self.headers and self.url is None:
            msg = "MCP headers require a URL."
            raise ValueError(msg)
        if (self.args or self.env) and self.command is None:
            msg = "MCP args and env require a command."
            raise ValueError(msg)
        return self


class PySettings(BaseSettings):
    """Runtime settings for Py loaded from TOML config, environment variables, or defaults."""

    model_config = SettingsConfigDict(
        env_prefix="PY_",
        extra="ignore",
    )

    cli_overrides: dict[str, object] = Field(default_factory=dict, exclude=True, repr=False)
    model: str = "openai-codex:gpt-6.3-astra"
    reasoning_effort: ReasoningEffort = "low"
    request_limit: int | None = Field(default=None, gt=0)
    keybindings: Keybindings = Field(default_factory=DEFAULTS.copy)
    steering_mode: DeliveryMode = "one-at-a-time"
    follow_up_mode: DeliveryMode = "one-at-a-time"
    hide_thinking: bool = False
    scoped_models: tuple[str, ...] = ()
    model_overrides: ModelOverrides = Field(default_factory=dict)
    theme: str = "tokyo-night"
    workspace: Path = Field(default_factory=Path.cwd)
    project_trusted: bool = Field(default=False, exclude=True)
    session_db: Path | None = None
    plan_db: Path | None = None
    skill_dirs: tuple[Path, ...] = ()
    agent_dirs: tuple[Path, ...] = ()
    active_agent: str | None = None
    enable_subagents: bool = True
    enabled_plugins: tuple[str, ...] = (
        "git",
        "skills",
        "chatgpt",
        "claude",
        "google-ai",
        "x",
        "recall",
    )
    no_plugins: bool = False
    disabled_plugins: tuple[str, ...] = ()
    global_permissions: dict[str, object] | None = Field(default=None, exclude=True, repr=False)
    plugins: dict[str, dict[str, object]] = Field(default_factory=dict)
    mcp_servers: dict[Annotated[str, Field(pattern=r"^[\w.-]+$")], McpServerConfig] = Field(
        default_factory=dict
    )
    telemetry_enabled: bool = False
    logfire_service_name: str = "py"
    speculative_tools: tuple[str, ...] = ("read_file", "list_files", "grep")
    filesystem_tools: tuple[str, ...] = (
        "read_file",
        "write_file",
        "edit_file",
        "list_files",
        "grep",
    )
    shell_tools: tuple[str, ...] = ("shell",)
    fold_shell_into_code_mode: bool = True
    system_instructions: str = DEFAULT_SYSTEM_INSTRUCTIONS
    x_auth_url: str = "https://auth.x.ai"
    x_client_id: str = "b1a00492-073a-47ea-816f-4c329264a828"
    x_base_url: str = "https://api.x.ai/v1"
    openai_codex_base_url: CodexBaseUrl = None
    x_scope: str = "openid profile email offline_access grok-cli:access api:access"
    claude_cli_path: Path | None = None
    google_ai_cli_path: Path | None = None
    google_ai_disable_telemetry: bool = True

    @field_validator("model_overrides")
    @classmethod
    def _model_overrides(cls, overrides: ModelOverrides) -> ModelOverrides:
        result = canonical_overrides(overrides)
        for key, override in result.items():
            if isinstance(override, ChatGPTOverride) and not key.startswith("openai-codex:"):
                msg = f"{key} does not support the ChatGPT service_tier option"
                raise ValueError(msg)
            if isinstance(override, ClaudeOverride) and not key.startswith("claude:"):
                msg = f"{key} does not support the Claude fast_mode option"
                raise ValueError(msg)
        return result

    def context_window(self, spec: str) -> int | None:
        override = self.model_overrides.get(canonical_model_spec(spec))
        return override.context_window if override is not None else None

    @field_validator("project_trusted", mode="before")
    @classmethod
    def _explicit_consent(cls, value: object) -> bool:
        """Only a host boolean can grant trust, including for direct PySettings construction."""
        return value is True

    @property
    def active_builtins(self) -> tuple[str, ...]:
        if self.no_plugins:
            return ()
        names = tuple(name for name in self.enabled_plugins if name not in self.disabled_plugins)
        if self.global_permissions is not None and "permissions" not in names:
            return (*names, "permissions")
        return names

    @property
    def resolved_workspace(self) -> Path:
        """Return the absolute workspace directory."""
        return self.workspace.expanduser().resolve()

    @property
    def resolved_session_db(self) -> Path:
        """Return the SQLite path for StepPersistence, by default outside the project."""
        if self.session_db is not None:
            return self.session_db.expanduser().resolve()
        return workspace_state_dir(self.resolved_workspace) / "sessions.db"

    @property
    def resolved_plan_db(self) -> Path:
        """Return the SQLite path for the plan plugin store, by default outside the project."""
        if self.plan_db is not None:
            return self.plan_db.expanduser().resolve()
        return workspace_state_dir(self.resolved_workspace) / "plans.db"

    def _resource_dirs(self, paths: Sequence[Path]) -> tuple[Path, ...]:
        """Deduplicate roots, including plugin contributions, without reintroducing local paths."""
        workspace = self.resolved_workspace
        home = resolve_py_home()
        bundled = bundled_skills_dir()
        roots = dict.fromkeys(path.expanduser().resolve() for path in paths)
        return tuple(
            root
            for root in roots
            if self.project_trusted
            or not root.is_relative_to(workspace)
            or root.is_relative_to(home)
            or root == bundled
        )

    @property
    def resolved_skill_dirs(self) -> tuple[Path, ...]:
        return self.skill_roots()

    def skill_roots(self, extra_dirs: Sequence[Path] = ()) -> tuple[Path, ...]:
        workspace = self.resolved_workspace
        local = (
            (workspace / ".py/skills", workspace / ".agents/skills") if self.project_trusted else ()
        )
        return self._resource_dirs(
            (
                *self.skill_dirs,
                *local,
                resolve_py_home() / "skills",
                bundled_skills_dir(),
                *extra_dirs,
            )
        )

    @property
    def resolved_agent_dirs(self) -> tuple[Path, ...]:
        return self.agent_roots()

    def agent_roots(self, extra_dirs: Sequence[Path] = ()) -> tuple[Path, ...]:
        local = (self.resolved_workspace / ".py/agents",) if self.project_trusted else ()
        return self._resource_dirs(
            (*self.agent_dirs, *local, resolve_py_home() / "agents", *extra_dirs)
        )

    @property
    def resolved_plugin_dirs(self) -> tuple[Path, ...]:
        local = (self.resolved_workspace / ".py/plugins",) if self.project_trusted else ()
        return self._resource_dirs((resolve_py_home() / "plugins", *local))

    @property
    def resolved_global_context_files(self) -> tuple[Path, ...]:
        """Return existing global `~/.py/AGENTS.md` or `~/.py/CLAUDE.md` files."""
        py_home = resolve_py_home()
        if py_home == self.resolved_workspace:
            return ()
        return tuple(
            candidate
            for name in ("AGENTS.md", "CLAUDE.md")
            if (candidate := py_home / name).is_file()
        )
