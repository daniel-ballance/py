"""Entry-point and drop-in `~/.py/plugins` -> `.py/plugins` discovery in the bootstrap layer."""

import importlib.util
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from types import ModuleType
from typing import Literal
from uuid import uuid4

from py_agent.config import PySettings
from py_agent.plugins import (
    PLUGIN_ENTRY_POINT_GROUP,
    PluginRegistry,
    PyPlugin,
    register_builtin_plugins,
)

type PluginSource = Literal["builtin", "global", "project", "entrypoint"]


@dataclass(slots=True, frozen=True)
class LoadedPluginRecord:
    """Metadata describing where a plugin was discovered and loaded from."""

    name: str
    description: str
    source: PluginSource
    path: Path | None = None


def _iter_plugin_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    candidates: list[Path] = []
    for entry in sorted(directory.iterdir()):
        if entry.name.startswith(("_", ".")):
            continue
        if entry.is_file() and entry.suffix == ".py":
            candidates.append(entry)
        elif entry.is_dir() and (entry / "__init__.py").is_file():
            candidates.append(entry / "__init__.py")
    return candidates


def _load_module_fresh(path: Path) -> ModuleType:
    module_name = f"_py_dropin_{path.stem}_{uuid4().hex[:10]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        msg = f"Cannot import drop-in plugin module: {path}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _extract_plugins_from_module(module: ModuleType, source_path: Path) -> list[PyPlugin]:
    explicit = getattr(module, "plugin", None)
    if isinstance(explicit, PyPlugin):
        return [explicit]
    factory = getattr(module, "create_plugin", None)
    if callable(factory):
        created = factory()
        if isinstance(created, PyPlugin):
            return [created]
        msg = f"`create_plugin()` in {source_path} must return a PyPlugin instance."
        raise TypeError(msg)
    return [
        value()
        for value in vars(module).values()
        if (
            isinstance(value, type)
            and issubclass(value, PyPlugin)
            and value is not PyPlugin
            and value.__module__ == module.__name__
            and len(value.name.strip()) > 0
        )
    ]


def load_directory_plugins(
    plugin_dirs: Sequence[Path],
    *,
    disabled: Collection[str] = (),
) -> list[tuple[PyPlugin, Path]]:
    """Load drop-in `PyPlugin` modules from ordered directories (later overrides earlier)."""
    disabled_set = set(disabled)
    loaded: list[tuple[PyPlugin, Path]] = []
    for directory in plugin_dirs:
        for file_path in _iter_plugin_files(directory):
            module = _load_module_fresh(file_path)
            loaded.extend(
                (plugin, file_path)
                for plugin in _extract_plugins_from_module(module, file_path)
                if plugin.name not in disabled_set
            )
    return loaded


def load_installed_plugins(
    registry: PluginRegistry,
    *,
    disabled: Collection[str] = (),
) -> list[str]:
    """Load and register plugins declared under the `py.plugins` entry-point group."""
    disabled_set = set(disabled)
    loaded: list[str] = []
    for ep in entry_points(group=PLUGIN_ENTRY_POINT_GROUP):
        factory = ep.load()
        plugin = factory() if callable(factory) else factory
        if not isinstance(plugin, PyPlugin) or plugin.name in disabled_set:
            continue
        registry.register(plugin, replace=True)
        loaded.append(plugin.name)
    return loaded


def load_all_plugins(
    registry: PluginRegistry,
    settings: PySettings,
    *,
    include_entry_points: bool = True,
) -> list[LoadedPluginRecord]:
    """Register built-in, entry-point, `~/.py/plugins`, and `.py/plugins` plugins."""
    disabled = set(settings.disabled_plugins)
    records_by_name: dict[str, LoadedPluginRecord] = {}

    enabled_builtins = [name for name in settings.enabled_plugins if name not in disabled]
    for name in register_builtin_plugins(registry, enabled_builtins):
        match = next(item for item in registry.plugins if item.name == name)
        records_by_name[name] = LoadedPluginRecord(name, match.description, "builtin")

    if include_entry_points:
        for name in load_installed_plugins(registry, disabled=disabled):
            match = next(item for item in registry.plugins if item.name == name)
            records_by_name[name] = LoadedPluginRecord(name, match.description, "entrypoint")

    local_dir = (settings.resolved_workspace / ".py" / "plugins").resolve()
    for plugin, file_path in load_directory_plugins(
        settings.resolved_plugin_dirs, disabled=disabled
    ):
        registry.register(plugin, replace=True)
        is_project = file_path.resolve().is_relative_to(local_dir)
        source: PluginSource = "project" if is_project else "global"
        records_by_name[plugin.name] = LoadedPluginRecord(
            plugin.name, plugin.description, source, file_path
        )

    def _reload(target: PluginRegistry, refreshed: PySettings) -> None:
        load_all_plugins(target, refreshed, include_entry_points=include_entry_points)

    registry.set_reload_hook(_reload)
    return [records_by_name[name] for name in registry.names if name in records_by_name]
