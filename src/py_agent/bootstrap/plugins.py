"""Entry-point plugin discovery isolated in the bootstrap layer."""

from importlib.metadata import entry_points

from py_agent.plugins import PLUGIN_ENTRY_POINT_GROUP, PluginRegistry


def load_installed_plugins(registry: PluginRegistry) -> list[str]:
    """Load and register plugins declared under the 'py.plugins' entry-point group."""
    loaded: list[str] = []
    for ep in entry_points(group=PLUGIN_ENTRY_POINT_GROUP):
        factory = ep.load()
        plugin = factory() if callable(factory) else factory
        registry.register(plugin)
        loaded.append(plugin.name)
    return loaded
