"""Configuration models for Py, including MCP servers and plugin selection."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from py_agent.config.paths import bundled_skills_dir, resolve_py_home

type ReasoningEffort = Literal["minimal", "low", "medium", "high", "xhigh", "max"] | bool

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
    hide_thinking: bool = False
    scoped_models: tuple[str, ...] = ()
    theme: str = "tokyo-night"
    workspace: Path = Field(default_factory=Path.cwd)
    session_db: Path | None = None
    plan_db: Path | None = None
    skill_dirs: tuple[Path, ...] = ()
    agent_dirs: tuple[Path, ...] = ()
    active_agent: str | None = None
    enable_subagents: bool = True
    enabled_plugins: tuple[str, ...] = ("git", "skills", "chatgpt", "claude", "google-ai", "x")
    no_plugins: bool = False
    disabled_plugins: tuple[str, ...] = ()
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
    x_scope: str = "openid profile email offline_access grok-cli:access api:access"
    claude_cli_path: Path | None = None
    google_ai_cli_path: Path | None = None
    google_ai_disable_telemetry: bool = True

    @property
    def active_builtins(self) -> tuple[str, ...]:
        if self.no_plugins:
            return ()
        return tuple(name for name in self.enabled_plugins if name not in self.disabled_plugins)

    @property
    def resolved_workspace(self) -> Path:
        """Return the absolute workspace directory."""
        return self.workspace.expanduser().resolve()

    @property
    def resolved_session_db(self) -> Path:
        """Return the SQLite path for StepPersistence."""
        if self.session_db is not None:
            return self.session_db.expanduser().resolve()
        return self.resolved_workspace / ".py" / "sessions.db"

    @property
    def resolved_plan_db(self) -> Path:
        """Return the SQLite path for the plan plugin store."""
        if self.plan_db is not None:
            return self.plan_db.expanduser().resolve()
        return self.resolved_workspace / ".py" / "plans.db"

    @property
    def resolved_skill_dirs(self) -> tuple[Path, ...]:
        """Return candidate skill directories in precedence order (project > global > built-in)."""
        workspace = self.resolved_workspace
        defaults = (
            workspace / ".py" / "skills",
            workspace / ".agents" / "skills",
            resolve_py_home() / "skills",
            bundled_skills_dir(),
        )
        ordered: list[Path] = []
        seen: set[Path] = set()
        for raw in (*self.skill_dirs, *defaults):
            resolved = raw.expanduser().resolve()
            if resolved not in seen:
                seen.add(resolved)
                ordered.append(resolved)
        return tuple(ordered)

    @property
    def resolved_agent_dirs(self) -> tuple[Path, ...]:
        """Return candidate YAML agent spec directories in precedence order (project > global)."""
        workspace = self.resolved_workspace
        defaults = (
            workspace / ".py" / "agents",
            resolve_py_home() / "agents",
        )
        ordered: list[Path] = []
        seen: set[Path] = set()
        for raw in (*self.agent_dirs, *defaults):
            resolved = raw.expanduser().resolve()
            if resolved not in seen:
                seen.add(resolved)
                ordered.append(resolved)
        return tuple(ordered)

    @property
    def resolved_plugin_dirs(self) -> tuple[Path, ...]:
        """Return drop-in plugin directories ordered global `~/.py/plugins` then `.py/plugins`."""
        global_dir = (resolve_py_home() / "plugins").resolve()
        local_dir = (self.resolved_workspace / ".py" / "plugins").resolve()
        if global_dir == local_dir:
            return (local_dir,)
        return (global_dir, local_dir)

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
