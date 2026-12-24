"""Layered TOML configuration loader (defaults < global < project < PY_* env < CLI)."""

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path

from py_agent.config.paths import (
    resolve_legacy_xdg_config_dir,
    resolve_py_home,
)
from py_agent.config.providers import canonical_overrides
from py_agent.config.settings import PySettings
from py_agent.config.trust import TrustPrompt, resolve_project_trust


def suppress_pydantic_ai_banner() -> None:
    """Suppress Pydantic AI's startup telemetry banner via the centralized config layer."""
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")


def herdr_pane() -> tuple[str, str] | None:
    """Return the owning CLI and pane only inside a complete Herdr environment."""
    binary = os.environ.get("HERDR_BIN_PATH", "")
    pane = os.environ.get("HERDR_PANE_ID", "")
    if (
        os.environ.get("HERDR_ENV") == "1"
        and pane
        and os.environ.get("HERDR_SOCKET_PATH", "")
        and Path(binary).is_absolute()
    ):
        return binary, pane
    return None


def is_ssh_session() -> bool:
    """Return True when running inside a remote SSH terminal session."""
    return any(key in os.environ for key in ("SSH_CLIENT", "SSH_TTY", "SSH_CONNECTION"))


def is_offline_models_mode() -> bool:
    """Return True when live subscription model probing is disabled via `PY_OFFLINE_MODELS`."""
    raw = os.environ.get("PY_OFFLINE_MODELS", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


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


def _resolve_global_config_path(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    primary = resolve_py_home() / "config.toml"
    if primary.is_file() or len(os.environ.get("PY_HOME", "").strip()) > 0:
        return primary
    legacy = resolve_legacy_xdg_config_dir("py") / "config.toml"
    return legacy if legacy.is_file() else primary


def _read_toml_file(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return dict(raw)


def _merge_nested_tables(
    existing: Mapping[str, object],
    incoming: Mapping[str, object],
    *,
    servers: bool,
) -> dict[str, object]:
    """Merge metadata but keep server credentials bound to their original destination."""
    combined: dict[str, object] = dict(existing)
    for sub_key, sub_val in incoming.items():
        prev = combined.get(sub_key)
        if isinstance(prev, dict) and isinstance(sub_val, dict):
            nested = dict(prev)
            if servers and sub_val.keys() & {"url", "command", "args", "env"}:
                nested = {k: v for k, v in prev.items() if k in {"description", "allowed_tools"}}
            nested.update(sub_val)
            combined[sub_key] = nested
        else:
            combined[sub_key] = sub_val
    return combined


_MERGED_TABLES = frozenset({"mcp_servers", "plugins", "model_overrides", "keybindings"})


def _merge_config_layers(
    global_data: Mapping[str, object],
    project_data: Mapping[str, object],
) -> dict[str, object]:
    merged: dict[str, object] = dict(global_data)
    for key, value in project_data.items():
        existing = merged.get(key)
        if key in _MERGED_TABLES and isinstance(existing, dict) and isinstance(value, dict):
            incoming = value
            if key == "model_overrides":
                existing, incoming = canonical_overrides(existing), canonical_overrides(value)
            merged[key] = _merge_nested_tables(existing, incoming, servers=key == "mcp_servers")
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


def _global_permissions(
    global_data: dict[str, object], project: dict[str, object]
) -> dict[str, object] | None:
    """Keep global rules separate so project arrays can only add restrictions."""
    names = global_data.get("enabled_plugins")
    if not isinstance(names, list) or "permissions" not in names:
        return None
    selection = {
        k: global_data[k]
        for k in ("enabled_plugins", "disabled_plugins", "no_plugins", "plugins")
        if k in global_data
    }
    base = PySettings.model_validate(selection)
    if "permissions" not in base.active_builtins:
        return None
    if project.pop("no_plugins", False):
        project["enabled_plugins"] = []
    global_data["plugins"] = base.plugins
    return base.plugins.pop("permissions", {})


def load_settings(
    *,
    workspace: Path | None = None,
    global_config: Path | None = None,
    cli_overrides: Mapping[str, object] | None = None,
    project_trusted: bool | None = None,
    trust_prompt: TrustPrompt | None = None,
) -> PySettings:
    """Load PySettings merging global `~/.py/config.toml`, project `.py/config.toml`, env & CLI."""
    global_path = _resolve_global_config_path(global_config)
    global_data = _read_toml_file(global_path)
    resolved_workspace = _resolve_initial_workspace(workspace, global_data)
    trusted = resolve_project_trust(
        resolved_workspace,
        override=project_trusted,
        default=global_data.get("default_project_trust", "ask"),
        prompt=trust_prompt,
    )
    project_path = resolved_workspace / ".py" / "config.toml"
    project = _read_toml_file(project_path) if trusted and project_path != global_path else {}
    global_policy = _global_permissions(global_data, project)
    merged = _strip_env_overridden_keys(_merge_config_layers(global_data, project))
    merged["global_permissions"] = global_policy
    merged.update(cli_overrides or {})
    merged["workspace"] = resolved_workspace
    merged["project_trusted"] = trusted
    merged["cli_overrides"] = dict(cli_overrides or {})
    return PySettings.model_validate(merged)
