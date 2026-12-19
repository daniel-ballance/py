"""Entry-point and drop-in `~/.py/plugins` -> `.py/plugins` discovery in the bootstrap layer."""

import importlib.util
import sys
from collections.abc import Callable, Collection
from functools import partial
from importlib.machinery import SourceFileLoader
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from types import CodeType, ModuleType

from py_agent.config import PySettings, resolve_py_home
from py_agent.config.trust import project_resources
from py_agent.plugins import (
    PLUGIN_ENTRY_POINT_GROUP,
    PluginRegistry,
    PyPlugin,
    register_builtin_plugins,
)
from py_agent.protocol import PluginInfo, PluginSource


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


class _DropInLoader(SourceFileLoader):
    """Compile the current entry file even for same-size edits within a timestamp tick."""

    revision: int

    def get_code(self, fullname: str) -> CodeType:
        path = self.get_filename(fullname)
        data = self.get_data(path)
        self.revision = hash(data)
        return self.source_to_code(data, path)


def _load_dropin(path: Path) -> tuple[list[PyPlugin], int]:
    module_name = f"_py_dropin_{abs(hash(path.resolve()))}"
    loader = _DropInLoader(module_name, str(path))
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None:
        msg = f"Cannot import drop-in plugin module: {path}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    previous = {
        key: sys.modules.pop(key)
        for key in tuple(sys.modules)
        if key == module_name or key.startswith(f"{module_name}.")
    }
    sys.modules[module_name] = module
    try:
        loader.exec_module(module)
        plugins = _extract_plugins_from_module(module)
    except Exception, SystemExit:
        for key in tuple(sys.modules):
            if key == module_name or key.startswith(f"{module_name}."):
                sys.modules.pop(key)
        sys.modules.update(previous)
        raise
    if path.name == "__init__.py":
        for plugin in plugins:
            if plugin.resource_root is None:
                plugin.resource_root = path.parent
    return plugins, loader.revision


def _extract_plugins_from_module(module: ModuleType) -> list[PyPlugin]:
    explicit = getattr(module, "plugin", None)
    if isinstance(explicit, PyPlugin):
        return [explicit]
    factory = getattr(module, "create_plugin", None)
    if callable(factory):
        created = factory()
        if isinstance(created, PyPlugin):
            return [created]
        msg = "create_plugin() must return a PyPlugin instance."
        raise _InvalidPluginError(msg)
    plugins = [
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

    if not plugins and explicit is not None:
        msg = "The plugin export must be a PyPlugin instance."
        raise _InvalidPluginError(msg)
    return plugins


class _InvalidPluginError(ValueError):
    """Safe contract errors from the host, independent of arbitrary plugin exception text."""


def _load_entry_point(ep: EntryPoint) -> tuple[list[PyPlugin], None]:
    factory = ep.load()
    plugin = factory() if callable(factory) else factory
    if not isinstance(plugin, PyPlugin):
        msg = "Entry point must provide a PyPlugin instance or factory."
        raise _InvalidPluginError(msg)
    return [plugin], None


def _failure_detail(error: BaseException) -> str:
    if isinstance(error, SyntaxError) and error.lineno is not None:
        return f"{type(error).__name__} at line {error.lineno}: {error.msg}"
    if isinstance(error, ModuleNotFoundError) and error.name is not None:
        return f"Missing dependency '{error.name}'. Install it in Py's environment."
    if isinstance(error, ImportError) and error.name is not None:
        return f"Cannot import from '{error.name}'. Check the installed version."
    return f"{type(error).__name__} while importing or creating the plugin."


type Loader = Callable[[], tuple[list[PyPlugin], int | None]]


def _checked_load(load: Loader) -> tuple[list[PyPlugin], int | None]:
    try:
        plugins, revision = load()
    except _InvalidPluginError:
        raise
    except (Exception, SystemExit) as exc:
        raise _InvalidPluginError(_failure_detail(exc)) from exc
    for plugin in plugins:
        if not isinstance(plugin.name, str) or not plugin.name.strip():
            msg = "A plugin must declare a non-empty name."
            raise _InvalidPluginError(msg)
        if not isinstance(plugin.description, str):
            msg = "Plugin descriptions must be strings."
            raise _InvalidPluginError(msg)
    return plugins, revision


def _discover(
    registry: PluginRegistry, candidate: PluginInfo, load: Loader, disabled: Collection[str]
) -> None:
    diagnostics = registry.inventory.diagnostics
    if candidate.name in disabled:
        diagnostics.append(candidate.model_copy(update={"state": "disabled"}))
        return
    try:
        plugins, revision = _checked_load(load)
    except _InvalidPluginError as exc:
        diagnostics.append(candidate.model_copy(update={"state": "failed", "detail": str(exc)}))
        return
    for plugin in plugins:
        if plugin.name in disabled:
            detail = f"Imported as {candidate.name}. Disable that name to skip import."
            diagnostics.append(
                candidate.model_copy(
                    update={"name": plugin.name, "state": "disabled", "detail": detail}
                )
            )
            continue
        try:
            registry.register(
                plugin,
                replace=True,
                source=candidate.source,
                origin=candidate.origin,
                revision=revision,
            )
        except ValueError as exc:
            diagnostics.append(candidate.model_copy(update={"state": "failed", "detail": str(exc)}))


def load_installed_plugins(
    registry: PluginRegistry,
    *,
    disabled: Collection[str] = (),
) -> list[str]:
    """Load the py.plugins group without importing disabled entry points."""
    for ep in entry_points(group=PLUGIN_ENTRY_POINT_GROUP):
        dist = getattr(ep, "dist", None)
        origin = f"{dist.name}/{ep.name}" if dist is not None else ep.name
        candidate = PluginInfo(name=ep.name, source="entrypoint", origin=origin)
        _discover(registry, candidate, partial(_load_entry_point, ep), disabled)
    return [row.name for row in registry.inventory.active.values() if row.source == "entrypoint"]


def _load_directory(
    registry: PluginRegistry, directory: Path, source: PluginSource, disabled: Collection[str]
) -> None:
    for path in _iter_plugin_files(directory):
        package = path.name == "__init__.py"
        candidate = PluginInfo(
            name=path.parent.name if package else path.stem,
            origin=str(path.relative_to(directory)),
            source=source,
        )
        _discover(registry, candidate, partial(_load_dropin, path), disabled)


def _record_skips(registry: PluginRegistry, settings: PySettings) -> None:
    if settings.project_trusted:
        return
    for name in project_resources(settings.resolved_workspace):
        if name in (".py/config.toml", ".py/plugins"):
            registry.inventory.diagnostics.append(
                PluginInfo(
                    name=name,
                    state="skipped",
                    source="project",
                    detail="Folder untrusted. Review it before using py trust.",
                )
            )


def _dependency_note(name: str, settings: PySettings) -> str:
    """Probe import availability without opening connections or initializing optional SDKs."""
    modules = {
        "claude": ("claude_agent_sdk", "fastmcp"),
        "google-ai": ("acp", "fastmcp"),
        "x": ("openai",),
        "mcp": ("fastmcp",) if settings.mcp_servers else (),
    }
    if name == "web":
        config = settings.plugins.get("web", {})
        if not config.get("local", True):
            return ""
        required = []
        restricted = config.keys() & {"allowed_domains", "blocked_domains"}
        if (
            config.get("search", True)
            and not restricted
            and importlib.util.find_spec("duckduckgo_search") is None
        ):
            required.append("ddgs")
        if config.get("fetch", True):
            required.append("markdownify")
        modules["web"] = tuple(required)
    missing = [m for m in modules.get(name, ()) if importlib.util.find_spec(m) is None]
    if not missing:
        return ""
    scope = "Local fallback needs" if name == "web" else "Missing"
    return f"{scope} {', '.join(missing)}. Run uv run --extra {name} py."


def load_all_plugins(
    registry: PluginRegistry,
    settings: PySettings,
    *,
    include_entry_points: bool = True,
    inspect_only: bool = False,
) -> list[PluginInfo]:
    """Discover in precedence order. Never activate a partially failed set."""

    def _reload(target: PluginRegistry, refreshed: PySettings) -> None:
        load_all_plugins(target, refreshed, include_entry_points=include_entry_points)

    registry.set_reload_hook(_reload)
    registry.settings = settings
    _record_skips(registry, settings)
    register_builtin_plugins(registry, settings.active_builtins)
    if settings.no_plugins or not settings.enabled_plugins:
        return list(registry.inventory.active.values())
    disabled = set(settings.disabled_plugins)
    if include_entry_points:
        load_installed_plugins(registry, disabled=disabled)
    global_dir = (resolve_py_home() / "plugins").resolve()
    for directory in settings.resolved_plugin_dirs:
        source = "global" if directory == global_dir else "project"
        _load_directory(registry, directory, source, disabled)

    inventory = registry.inventory
    for name, row in inventory.active.items():
        if row.source == "builtin" and (note := _dependency_note(name, settings)):
            inventory.active[name] = row.model_copy(update={"detail": note})
    missing = set(settings.active_builtins) - {row.name for row in inventory.rows}
    for name in sorted(missing):
        inventory.diagnostics.append(
            PluginInfo(
                name=name,
                state="missing",
                source="external",
                detail="Configured but not discovered. Check the plugin name and installation.",
            )
        )
    failures = [
        f"{row.name} ({row.location}): {row.detail}"
        for row in inventory.diagnostics
        if row.state == "failed"
    ]
    if failures and not inspect_only:
        msg = "Plugin discovery failed. " + "\n".join(failures)
        raise RuntimeError(msg)
    return list(inventory.active.values())
