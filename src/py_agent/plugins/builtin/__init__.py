"""Built-in PyPlugins registry and selective activation helper."""

from collections.abc import Callable, Sequence

from py_agent.plugins.builtin.git import GitPlugin
from py_agent.plugins.builtin.plan import PlanPlugin
from py_agent.plugins.contracts import PyPlugin
from py_agent.plugins.registry import PluginRegistry

BUILTIN_PLUGIN_FACTORIES: dict[str, Callable[[], PyPlugin]] = {
    "git": GitPlugin,
    "plan": PlanPlugin,
}


def register_builtin_plugins(
    registry: PluginRegistry,
    enabled_names: Sequence[str],
) -> list[str]:
    """Instantiate and register enabled built-in plugins in declared order."""
    loaded: list[str] = []
    for name in enabled_names:
        factory = BUILTIN_PLUGIN_FACTORIES.get(name)
        if factory is None or name in registry.names:
            continue
        plugin = factory()
        registry.register(plugin)
        loaded.append(plugin.name)
    return loaded


__all__ = [
    "BUILTIN_PLUGIN_FACTORIES",
    "GitPlugin",
    "PlanPlugin",
    "register_builtin_plugins",
]
