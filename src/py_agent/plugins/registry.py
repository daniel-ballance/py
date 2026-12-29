"""Registry for Py plugins and lazy agent/interface extension resolution."""

from collections.abc import Callable, Sequence
from pathlib import Path
from types import MappingProxyType

from py_agent.config import PySettings
from py_agent.plugins.contracts import (
    AgentServices,
    CoreCapability,
    McpFactory,
    PluginContext,
    PyPlugin,
    TuiExtension,
)
from py_agent.plugins.inventory import PluginInventory
from py_agent.protocol import PanelSpec, PluginInfo, PluginSource

PLUGIN_ENTRY_POINT_GROUP = "py.plugins"

type PluginReloadHook = Callable[[PluginRegistry, PySettings], None]


class PluginRegistry:
    """Manages registered plugins and resolves agent capabilities and interface extensions."""

    def __init__(
        self,
        plugins: Sequence[PyPlugin] = (),
        *,
        reload_hook: PluginReloadHook | None = None,
    ) -> None:
        self._plugins: list[PyPlugin] = []
        self.inventory = PluginInventory()
        self._reload_hook = reload_hook
        self.validate_reload: PluginReloadHook | None = None
        self.settings: PySettings | None = None
        for plugin in plugins:
            self.register(plugin)

    def register(
        self,
        plugin: PyPlugin,
        *,
        replace: bool = False,
        source: PluginSource = "embedded",
        origin: str = "",
        revision: int | None = None,
    ) -> None:
        """Register a plugin instance (optionally replacing an existing plugin of the same name)."""
        cleaned = plugin.name.strip()
        if len(cleaned) == 0:
            msg = f"Plugin {type(plugin).__name__} must declare a non-empty `name`."
            raise ValueError(msg)
        info = PluginInfo(
            name=plugin.name, source=source, origin=origin, description=plugin.description
        )
        for idx, existing in enumerate(self._plugins):
            if existing.name == plugin.name:
                if not replace or existing.name == "permissions":
                    msg = f"Duplicate plugin name: {plugin.name}"
                    raise ValueError(msg)
                self._plugins[idx] = plugin
                break
        else:
            self._plugins.append(plugin)
        self.inventory.record(info, revision)

    def set_reload_hook(self, hook: PluginReloadHook | None) -> None:
        """Attach a bootstrap reload hook used by `/reload` to refresh external/drop-in plugins."""
        self._reload_hook = hook

    def reload(self, settings: PySettings) -> PluginRegistry:
        """Build a fresh PluginRegistry for `settings`, invoking any bootstrap reload hook."""
        rebuilt = PluginRegistry(reload_hook=self._reload_hook)
        if self._reload_hook is not None:
            self._reload_hook(rebuilt, settings)
            return rebuilt
        if settings.no_plugins:
            return rebuilt
        disabled = set(settings.disabled_plugins)
        for plugin in self._plugins:
            if plugin.name not in rebuilt.names and plugin.name not in disabled:
                rebuilt.register(plugin)
        return rebuilt

    def adopt(self, rebuilt: PluginRegistry, settings: PySettings) -> None:
        """Publish a successful reload to every local consumer of this registry."""
        self._plugins = rebuilt._plugins
        self.inventory = rebuilt.inventory
        self._reload_hook = rebuilt._reload_hook
        self.settings = settings

    @property
    def names(self) -> tuple[str, ...]:
        """Return registered plugin names in load order."""
        return tuple(plugin.name for plugin in self._plugins)

    @property
    def plugins(self) -> tuple[PyPlugin, ...]:
        """Return registered plugin instances in load order."""
        return tuple(self._plugins)

    def _resource_dirs(self, name: str) -> tuple[Path, ...]:
        paths: list[Path] = []
        for plugin in self._plugins:
            declared = plugin.skill_dirs if name == "skills" else plugin.agent_dirs
            paths.extend(raw.expanduser().resolve() for raw in declared)
            if plugin.resource_root is not None:
                bundled = plugin.resource_root / name
                if bundled.is_dir():
                    paths.append(bundled.resolve())
        return tuple(dict.fromkeys(paths))

    @property
    def skill_dirs(self) -> tuple[Path, ...]:
        return self._resource_dirs("skills")

    @property
    def agent_dirs(self) -> tuple[Path, ...]:
        return self._resource_dirs("agents")

    def context_for(
        self, plugin: PyPlugin, settings: PySettings, *, agent: AgentServices | None = None
    ) -> PluginContext:
        """Scope configuration and resources to the registered plugins."""
        return PluginContext(
            settings=settings,
            config=MappingProxyType(dict(settings.plugins.get(plugin.name, {}))),
            skill_dirs=self.skill_dirs,
            agent_dirs=self.agent_dirs,
            mcp_factories=self._mcp_factories,
            agent=agent,
        )

    def _mcp_factories(self) -> dict[str, McpFactory]:
        factories: dict[str, McpFactory] = {}
        for plugin in self._plugins:
            for name, factory in plugin.mcp_servers.items():
                if name in factories:
                    msg = f"Duplicate in-process MCP server: {name}"
                    raise ValueError(msg)
                factories[name] = factory
        return factories

    def agent_capabilities(
        self, settings: PySettings, *, agent: AgentServices | None = None
    ) -> list[CoreCapability]:
        found: list[CoreCapability] = []
        for plugin in self._plugins:
            caps = plugin.agent_capabilities(self.context_for(plugin, settings, agent=agent))
            found.extend(caps)
            if agent is not None and not plugin.turn_only_hooks:
                agent.request_capabilities.extend(caps)
        return found

    def interface_extensions(self, interface: str, settings: PySettings) -> list[object]:
        """Collect non-None extensions targeting `interface` across registered plugins."""
        extensions: list[object] = []
        for plugin in self._plugins:
            ext = plugin.interface_extension(interface, self.context_for(plugin, settings))
            if ext is not None:
                extensions.append(ext)
        return extensions

    def tui_extensions(self, settings: PySettings) -> list[TuiExtension]:
        """Collect typed Textual TUI extensions across registered plugins."""
        raw = self.interface_extensions("tui", settings)
        return [item for item in raw if isinstance(item, TuiExtension)]


def panel_specs(registry: PluginRegistry) -> dict[str, PanelSpec]:
    """Share panel declarations between session metadata, event routing and reload validation."""
    return {p.name: p.panel for p in registry.plugins if p.panel is not None}
