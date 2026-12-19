"""Registry for Py plugins and lazy agent/interface extension resolution."""

from collections.abc import Callable, Sequence
from pathlib import Path
from types import MappingProxyType

from py_agent.config import PySettings
from py_agent.plugins.contracts import CoreCapability, PluginContext, PyPlugin, TuiExtension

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
        self._reload_hook = reload_hook
        for plugin in plugins:
            self.register(plugin)

    def register(self, plugin: PyPlugin, *, replace: bool = False) -> None:
        """Register a plugin instance (optionally replacing an existing plugin of the same name)."""
        cleaned = plugin.name.strip()
        if len(cleaned) == 0:
            msg = f"Plugin {type(plugin).__name__} must declare a non-empty `name`."
            raise ValueError(msg)
        for idx, existing in enumerate(self._plugins):
            if existing.name == plugin.name:
                if not replace:
                    msg = f"Duplicate plugin name: {plugin.name}"
                    raise ValueError(msg)
                self._plugins[idx] = plugin
                return
        self._plugins.append(plugin)

    def set_reload_hook(self, hook: PluginReloadHook | None) -> None:
        """Attach a bootstrap reload hook used by `/reload` to refresh external/drop-in plugins."""
        self._reload_hook = hook

    def reload(self, settings: PySettings) -> PluginRegistry:
        """Build a fresh PluginRegistry for `settings`, invoking any bootstrap reload hook."""
        rebuilt = PluginRegistry(reload_hook=self._reload_hook)
        if self._reload_hook is not None:
            self._reload_hook(rebuilt, settings)
        disabled = set(settings.disabled_plugins)
        for plugin in self._plugins:
            if plugin.name not in rebuilt.names and plugin.name not in disabled:
                rebuilt.register(plugin)
        return rebuilt

    @property
    def names(self) -> tuple[str, ...]:
        """Return registered plugin names in load order."""
        return tuple(plugin.name for plugin in self._plugins)

    @property
    def plugins(self) -> tuple[PyPlugin, ...]:
        """Return registered plugin instances in load order."""
        return tuple(self._plugins)

    @property
    def skill_dirs(self) -> tuple[Path, ...]:
        """Return deduplicated skill directories bundled by active plugins."""
        ordered: list[Path] = []
        seen: set[Path] = set()
        for plugin in self._plugins:
            for raw in plugin.skill_dirs:
                resolved = raw.expanduser().resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    ordered.append(resolved)
        return tuple(ordered)

    @property
    def agent_dirs(self) -> tuple[Path, ...]:
        """Return deduplicated YAML agent directories bundled by active plugins."""
        ordered: list[Path] = []
        seen: set[Path] = set()
        for plugin in self._plugins:
            for raw in plugin.agent_dirs:
                resolved = raw.expanduser().resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    ordered.append(resolved)
        return tuple(ordered)

    def context_for(self, plugin: PyPlugin, settings: PySettings) -> PluginContext:
        """Build a PluginContext with settings and that plugin's `[plugins.<name>]` config."""
        raw = settings.plugins.get(plugin.name)
        scoped = MappingProxyType(dict(raw)) if isinstance(raw, dict) else MappingProxyType({})
        return PluginContext(settings=settings, config=scoped)

    def agent_capabilities(self, settings: PySettings) -> list[CoreCapability]:
        """Collect all agent capabilities contributed by registered plugins."""
        capabilities: list[CoreCapability] = []
        for plugin in self._plugins:
            cap = plugin.agent_capability(self.context_for(plugin, settings))
            if cap is not None:
                capabilities.append(cap)
        return capabilities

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
