"""Layered TOML configuration loader (defaults < global < project < PY_* env < CLI)."""

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path

from py_agent.config.settings import PySettings

DEFAULT_GLOBAL_CONFIG_PATH = Path.home() / ".config" / "py" / "config.toml"


def suppress_pydantic_ai_banner() -> None:
    """Suppress Pydantic AI's startup telemetry banner via the centralized config layer."""
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")


def is_ssh_session() -> bool:
    """Return True when running inside a remote SSH terminal session."""
    return any(key in os.environ for key in ("SSH_CLIENT", "SSH_TTY", "SSH_CONNECTION"))


def stripped_env(exclude_keys: tuple[str, ...]) -> dict[str, str]:
    """Return a copy of the process environment with the named keys removed."""
    env = dict(os.environ)
    for key in exclude_keys:
        env.pop(key, None)
    return env


_API_KEY_PROVIDER_ENVS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("openai", ("OPENAI_API_KEY",)),
    ("anthropic", ("ANTHROPIC_API_KEY",)),
    ("google", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    ("xai", ("XAI_API_KEY",)),
)


def configured_api_providers() -> frozenset[str]:
    """Return built-in API-key provider prefixes whose env credentials are currently set."""
    found: set[str] = set()
    for provider, env_keys in _API_KEY_PROVIDER_ENVS:
        if any(len(os.environ.get(key, "").strip()) > 0 for key in env_keys):
            found.add(provider)
    return frozenset(found)


def resolve_external_editor() -> str:
    """Return the preferred external editor command from `$VISUAL`, `$EDITOR`, or `nano`."""
    for key in ("VISUAL", "EDITOR"):
        val = os.environ.get(key, "").strip()
        if len(val) > 0:
            return val
    return "nano"


def resolve_user_config_dir(app_name: str = "py") -> Path:
    """Return `$XDG_CONFIG_HOME/<app_name>` or `~/.config/<app_name>`."""
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if len(xdg) > 0 else Path.home() / ".config"
    return (base / app_name).resolve()


def _read_toml_file(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return dict(raw)


def _merge_config_layers(
    global_data: Mapping[str, object],
    project_data: Mapping[str, object],
) -> dict[str, object]:
    merged: dict[str, object] = dict(global_data)
    for key, value in project_data.items():
        existing = merged.get(key)
        if key == "mcp_servers" and isinstance(existing, dict) and isinstance(value, dict):
            combined = dict(existing)
            combined.update(value)
            merged[key] = combined
        else:
            merged[key] = value
    return merged


def _strip_env_overridden_keys(data: dict[str, object]) -> dict[str, object]:
    filtered: dict[str, object] = {}
    for key, value in data.items():
        env_name = f"PY_{key.upper()}"
        if env_name not in os.environ:
            filtered[key] = value
    return filtered


def _resolve_initial_workspace(
    workspace: Path | None,
    global_data: Mapping[str, object],
) -> Path:
    if workspace is not None:
        return workspace.expanduser().resolve()
    env_workspace = os.environ.get("PY_WORKSPACE")
    if env_workspace is not None and len(env_workspace.strip()) > 0:
        return Path(env_workspace).expanduser().resolve()
    global_workspace = global_data.get("workspace")
    if isinstance(global_workspace, str) and len(global_workspace.strip()) > 0:
        return Path(global_workspace).expanduser().resolve()
    return Path.cwd().resolve()


def load_settings(
    *,
    workspace: Path | None = None,
    global_config: Path | None = None,
    cli_overrides: Mapping[str, object] | None = None,
) -> PySettings:
    """Load PySettings merging global TOML, project TOML, PY_* env vars, and CLI overrides."""
    global_path = (
        global_config.expanduser().resolve()
        if global_config is not None
        else resolve_user_config_dir() / "config.toml"
    )
    global_data = _read_toml_file(global_path)
    resolved_workspace = _resolve_initial_workspace(workspace, global_data)
    project_path = resolved_workspace / ".py" / "config.toml"

    merged_toml = _merge_config_layers(
        global_data,
        _read_toml_file(project_path),
    )
    toml_for_init = _strip_env_overridden_keys(merged_toml)
    if "workspace" not in toml_for_init and "PY_WORKSPACE" not in os.environ:
        toml_for_init["workspace"] = resolved_workspace
    if cli_overrides is not None:
        toml_for_init.update(cli_overrides)
    if workspace is not None:
        toml_for_init["workspace"] = resolved_workspace
    return PySettings.model_validate(toml_for_init)
