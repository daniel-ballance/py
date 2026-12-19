"""Plugins package exports."""

from py_agent.plugins.builtin import (
    BUILTIN_PLUGIN_FACTORIES,
    GitPlugin,
    PlanPlugin,
    register_builtin_plugins,
)
from py_agent.plugins.contracts import (
    CoreCapability,
    PluginContext,
    PromptHook,
    ProviderExtension,
    PyPlugin,
    SlashCommand,
    SlashCommandHandler,
    SlashCommandResult,
    ToolHeaderRenderer,
    ToolRenderer,
    TuiExtension,
)
from py_agent.plugins.registry import PLUGIN_ENTRY_POINT_GROUP, PluginRegistry, PluginReloadHook

__all__ = [
    "BUILTIN_PLUGIN_FACTORIES",
    "PLUGIN_ENTRY_POINT_GROUP",
    "CoreCapability",
    "GitPlugin",
    "PlanPlugin",
    "PluginContext",
    "PluginRegistry",
    "PluginReloadHook",
    "PromptHook",
    "ProviderExtension",
    "PyPlugin",
    "SlashCommand",
    "SlashCommandHandler",
    "SlashCommandResult",
    "ToolHeaderRenderer",
    "ToolRenderer",
    "TuiExtension",
    "register_builtin_plugins",
]
