"""Layered TOML configuration loader (defaults < global < project < PY_* env < CLI)."""

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path

from py_agent.config.settings import PySettings

DEFAULT_GLOBAL_CONFIG_PATH = Path.home() / ".config" / "py" / "config.toml"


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


def load_settings(
    *,
    workspace: Path | None = None,
    global_config: Path | None = None,
    cli_overrides: Mapping[str, object] | None = None,
) -> PySettings:
    """Load PySettings merging global TOML, project TOML, PY_* env vars, and CLI overrides."""
    resolved_workspace = (
        workspace.expanduser().resolve() if workspace is not None else Path.cwd().resolve()
    )
    global_path = (
        global_config.expanduser().resolve()
        if global_config is not None
        else DEFAULT_GLOBAL_CONFIG_PATH
    )
    project_path = resolved_workspace / ".py" / "config.toml"

    merged_toml = _merge_config_layers(
        _read_toml_file(global_path),
        _read_toml_file(project_path),
    )
    toml_for_init = _strip_env_overridden_keys(merged_toml)
    if "workspace" not in toml_for_init:
        toml_for_init["workspace"] = resolved_workspace
    if cli_overrides is not None:
        toml_for_init.update(cli_overrides)
    if workspace is not None:
        toml_for_init["workspace"] = resolved_workspace
    return PySettings.model_validate(toml_for_init)
