"""Registry for Py plugins and lazy contribution resolution."""

from collections.abc import Sequence

from py_agent.plugins.contracts import CoreCapability, PluginContext, PyPlugin

PLUGIN_ENTRY_POINT_GROUP = "py.plugins"


class PluginRegistry:
    """Manages registered plugins and resolves core and per-interface contributions."""

    def __init__(self, plugins: Sequence[PyPlugin] = ()) -> None:
        self._plugins: list[PyPlugin] = []
        for plugin in plugins:
            self.register(plugin)

    def register(self, plugin: PyPlugin) -> None:
        """Register a plugin instance, rejecting duplicate names."""
        if any(existing.name == plugin.name for existing in self._plugins):
            msg = f"Duplicate plugin name: {plugin.name}"
            raise ValueError(msg)
        self._plugins.append(plugin)

    @property
    def names(self) -> tuple[str, ...]:
        """Return registered plugin names in load order."""
        return tuple(plugin.name for plugin in self._plugins)

    @property
    def plugins(self) -> tuple[PyPlugin, ...]:
        """Return registered plugin instances in load order."""
        return tuple(self._plugins)

    def core_capabilities(self, ctx: PluginContext) -> list[CoreCapability]:
        """Collect all core Pydantic AI capabilities from registered plugins."""
        capabilities: list[CoreCapability] = []
        for plugin in self._plugins:
            capabilities.extend(plugin.core_capabilities(ctx))
        return capabilities

    def interface_contributions(self, interface: str, ctx: PluginContext) -> list[object]:
        """Collect non-None contributions targeting the specified interface name."""
        contributions: list[object] = []
        for plugin in self._plugins:
            contribution = plugin.interface_contribution(interface, ctx)
            if contribution is not None:
                contributions.append(contribution)
        return contributions
