"""Safe TOML configuration writer for managing enabled plugins via `py plugins`."""

import json
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from py_agent.config.paths import resolve_py_home


def resolve_config_target(workspace: Path, *, global_scope: bool) -> Path:
    """Resolve the target `config.toml` path for project `.py/` or global `~/.py/`."""
    if global_scope:
        return resolve_py_home() / "config.toml"
    return workspace.expanduser().resolve() / ".py" / "config.toml"


def _format_toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, Mapping):
        entries = (f"{_format_toml_key(key)} = {_format_toml_value(v)}" for key, v in value.items())
        return "{ " + ", ".join(entries) + " }"
    if isinstance(value, (list, tuple)):
        inner = ", ".join(_format_toml_value(item) for item in value)
        return f"[{inner}]"
    msg = f"Unsupported TOML value type: {type(value).__name__}"
    raise ValueError(msg)


def _format_toml_key(key: str) -> str:
    if len(key) > 0 and all(ch.isalnum() or ch in {"_", "-"} for ch in key):
        return key
    return json.dumps(key)


def _emit_table(
    lines: list[str],
    data: Mapping[str, object],
    prefix: tuple[str, ...] = (),
) -> None:
    scalars = [(k, v) for k, v in data.items() if not isinstance(v, Mapping)]
    tables = [(k, v) for k, v in data.items() if isinstance(v, Mapping)]
    if len(prefix) > 0 and (len(scalars) > 0 or len(tables) == 0):
        if len(lines) > 0 and lines[-1] != "":
            lines.append("")
        header = ".".join(_format_toml_key(part) for part in prefix)
        lines.append(f"[{header}]")
    lines.extend(f"{_format_toml_key(key)} = {_format_toml_value(val)}" for key, val in scalars)
    for key, subtable in tables:
        _emit_table(lines, subtable, (*prefix, key))


def format_toml_document(data: Mapping[str, object]) -> str:
    """Serialize a nested configuration mapping into a clean, valid TOML document."""
    lines: list[str] = []
    _emit_table(lines, data)
    return "\n".join(lines).rstrip() + "\n"


def _atomic_write_config(config_path: Path, data: Mapping[str, object]) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = format_toml_document(data)
    tmp_path = config_path.with_suffix(".toml.tmp")
    tmp_path.write_text(rendered, encoding="utf-8")
    tmp_path.replace(config_path)


def update_config_values(config_path: Path, updates: Mapping[str, object]) -> dict[str, object]:
    """Atomically merge key/value updates into `config.toml`, preserving all other keys."""
    existing: dict[str, object] = (
        dict(tomllib.loads(config_path.read_text(encoding="utf-8")))
        if config_path.is_file()
        else {}
    )
    existing.update(updates)
    _atomic_write_config(config_path, existing)
    return existing


def update_default_model(config_path: Path, model_spec: str) -> str:
    """Persist the default `model` spec to `config.toml`."""
    cleaned = model_spec.strip()
    if len(cleaned) == 0:
        msg = "Model spec must not be empty."
        raise ValueError(msg)
    update_config_values(config_path, {"model": cleaned})
    return cleaned


def update_default_reasoning(config_path: Path, reasoning: str) -> str:
    """Persist the default `reasoning_effort` level to `config.toml`."""
    cleaned = reasoning.strip().lower()
    value: str | bool = False if cleaned == "off" else cleaned
    update_config_values(config_path, {"reasoning_effort": value})
    return cleaned


def update_hide_thinking(config_path: Path, *, hidden: bool) -> bool:
    """Persist the `hide_thinking` display preference to `config.toml`."""
    update_config_values(config_path, {"hide_thinking": hidden})
    return hidden


def update_scoped_models(config_path: Path, models: Sequence[str]) -> tuple[str, ...]:
    """Persist the ordered `scoped_models` cycle list to `config.toml`."""
    cleaned = tuple(dict.fromkeys(m.strip() for m in models if len(m.strip()) > 0))
    update_config_values(config_path, {"scoped_models": list(cleaned)})
    return cleaned


def update_theme(config_path: Path, theme: str) -> str:
    """Persist the default Textual `theme` name to `config.toml`."""
    cleaned = theme.strip()
    if len(cleaned) == 0:
        msg = "Theme name must not be empty."
        raise ValueError(msg)
    update_config_values(config_path, {"theme": cleaned})
    return cleaned


def update_enabled_plugins(
    config_path: Path,
    *,
    action: Literal["enable", "disable"],
    plugin_name: str,
    current_enabled: Sequence[str] | None,
    current_disabled: Sequence[str] = (),
) -> tuple[str, ...]:
    """Edit plugin activation while preserving unrelated settings.

    Pass current_enabled=None to toggle an auto-discovered entry point via disabled_plugins.
    An explicit empty enabled_plugins list stops discovery and needs a name to restart it.
    """
    cleaned = plugin_name.strip()
    if len(cleaned) == 0:
        msg = "Plugin name must not be empty."
        raise ValueError(msg)
    existing: dict[str, object] = (
        dict(tomllib.loads(config_path.read_text(encoding="utf-8")))
        if config_path.is_file()
        else {}
    )

    def names(key: str, fallback: Sequence[str]) -> list[str]:
        raw = existing.get(key)
        return [str(item) for item in raw] if isinstance(raw, list) else list(fallback)

    plugins_list = names("enabled_plugins", current_enabled or ())
    disabled_list = names("disabled_plugins", current_disabled)
    if current_enabled is not None or existing.get("enabled_plugins") == []:
        if action == "enable" and cleaned not in plugins_list:
            plugins_list.append(cleaned)
        elif action == "disable":
            plugins_list = [item for item in plugins_list if item != cleaned]
        existing["enabled_plugins"] = plugins_list
    if action == "enable" and cleaned in disabled_list:
        disabled_list = [item for item in disabled_list if item != cleaned]
        existing["disabled_plugins"] = disabled_list
    elif action == "disable" and cleaned not in disabled_list:
        disabled_list.append(cleaned)
        existing["disabled_plugins"] = disabled_list
    _atomic_write_config(config_path, existing)
    return tuple(plugins_list)
