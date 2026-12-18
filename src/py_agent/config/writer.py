"""Safe TOML configuration writer for managing enabled plugins via `py plugins`."""

import json
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from py_agent.config.loader import DEFAULT_GLOBAL_CONFIG_PATH


def resolve_config_target(workspace: Path, *, global_scope: bool) -> Path:
    """Resolve the target `config.toml` path for project or global scope."""
    if global_scope:
        return DEFAULT_GLOBAL_CONFIG_PATH.expanduser().resolve()
    return workspace.expanduser().resolve() / ".py" / "config.toml"


def _format_toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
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


def update_enabled_plugins(
    config_path: Path,
    *,
    action: Literal["enable", "disable"],
    plugin_name: str,
    current_enabled: Sequence[str],
) -> tuple[str, ...]:
    """Atomically enable or disable a plugin in `config.toml`, preserving all other keys."""
    cleaned = plugin_name.strip()
    if len(cleaned) == 0:
        msg = "Plugin name must not be empty."
        raise ValueError(msg)
    existing: dict[str, object] = (
        dict(tomllib.loads(config_path.read_text(encoding="utf-8")))
        if config_path.is_file()
        else {}
    )
    raw_plugins = existing.get("enabled_plugins")
    plugins_list: list[str] = (
        [str(item) for item in raw_plugins]
        if isinstance(raw_plugins, list)
        else [str(item) for item in current_enabled]
    )
    if action == "enable":
        if cleaned not in plugins_list:
            plugins_list.append(cleaned)
    else:
        plugins_list = [item for item in plugins_list if item != cleaned]

    existing["enabled_plugins"] = plugins_list
    config_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = format_toml_document(existing)
    tmp_path = config_path.with_suffix(".toml.tmp")
    tmp_path.write_text(rendered, encoding="utf-8")
    tmp_path.replace(config_path)
    return tuple(plugins_list)
