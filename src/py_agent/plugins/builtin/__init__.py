"""Built-in PyPlugins registry and selective activation helper."""

from collections.abc import Callable, Sequence
from functools import partial

from py_agent.config import PySettings
from py_agent.config.providers import provider_label
from py_agent.plugins.builtin.git import GitPlugin
from py_agent.plugins.builtin.mcp import McpPlugin
from py_agent.plugins.builtin.plan import PlanPlugin
from py_agent.plugins.builtin.skills import SkillsPlugin
from py_agent.plugins.builtin.tools import (
    AskUserPlugin,
    EagerPlugin,
    RepairToolArgumentsPlugin,
    WebPlugin,
)
from py_agent.plugins.contracts import PyPlugin
from py_agent.plugins.registry import PluginRegistry
lazy from py_agent.plugins.builtin.background_compaction import BackgroundCompactionPlugin
lazy from py_agent.plugins.builtin.herdr import HerdrPlugin
lazy from py_agent.plugins.builtin.permissions import PermissionsPlugin
lazy from py_agent.plugins.builtin.recall import RecallPlugin
lazy from py_agent.plugins.builtin.self_reload import SelfReloadPlugin
lazy from py_agent.plugins.builtin.subagents import SubagentsPlugin


class SubscriptionPlugin(PyPlugin):
    """Activate a lazily resolved subscription backend by its canonical provider prefix."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.name = provider_label(prefix)
        self.description = f"Subscription provider ({prefix})."


def _background_compaction() -> PyPlugin:
    return BackgroundCompactionPlugin()


def _recall() -> PyPlugin:
    return RecallPlugin()


def _herdr() -> PyPlugin:
    return HerdrPlugin()


def _permissions() -> PyPlugin:
    return PermissionsPlugin()


def _subagents() -> PyPlugin:
    return SubagentsPlugin()


def _self_reload() -> PyPlugin:
    return SelfReloadPlugin()


BUILTIN_PLUGIN_FACTORIES: dict[str, Callable[[], PyPlugin]] = {
    "chatgpt": partial(SubscriptionPlugin, "openai-codex"),
    "claude": partial(SubscriptionPlugin, "claude"),
    "x": partial(SubscriptionPlugin, "x"),
    "google-ai": partial(SubscriptionPlugin, "google-ai"),
    "git": GitPlugin,
    "herdr": _herdr,
    "plan": PlanPlugin,
    "recall": _recall,
    "permissions": _permissions,
    "ask_user": AskUserPlugin,
    "skills": SkillsPlugin,
    "eager": EagerPlugin,
    "background_compaction": _background_compaction,
    "repair_tool_arguments": RepairToolArgumentsPlugin,
    "web": WebPlugin,
    "mcp": McpPlugin,
    "self_reload": _self_reload,
    "subagents": _subagents,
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
        registry.register(plugin, source="builtin")
        loaded.append(plugin.name)
    return loaded


def builtin_registry(settings: PySettings) -> PluginRegistry:
    """Resolve builtins for embedded runtimes without external discovery."""
    registry = PluginRegistry()
    register_builtin_plugins(registry, settings.active_builtins)

    def refresh(target: PluginRegistry, refreshed: PySettings) -> None:
        register_builtin_plugins(target, refreshed.active_builtins)

    registry.set_reload_hook(refresh)
    return registry


def resolve_registry(settings: PySettings, supplied: PluginRegistry | None) -> PluginRegistry:
    """Use the host registry when enabled, with built-ins as the embedded default."""
    return (
        supplied if supplied is not None and not settings.no_plugins else builtin_registry(settings)
    )


__all__ = [
    "BUILTIN_PLUGIN_FACTORIES",
    "GitPlugin",
    "PlanPlugin",
    "builtin_registry",
    "register_builtin_plugins",
    "resolve_registry",
]
