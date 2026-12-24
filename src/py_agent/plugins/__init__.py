"""Plugins package exports."""

from py_agent.plugins.builtin import (
    BUILTIN_PLUGIN_FACTORIES,
    GitPlugin,
    PlanPlugin,
    register_builtin_plugins,
)
from py_agent.plugins.contracts import (
    ActivitySink,
    CoreCapability,
    IndependentSessions,
    PluginContext,
    PromptHook,
    ProviderExtension,
    PyPlugin,
    SlashCommand,
    SlashCommandHandler,
    SlashCommandResult,
    ToolHeaderRenderer,
    ToolRenderer,
    TuiActivity,
    TuiExtension,
)
from py_agent.plugins.registry import PLUGIN_ENTRY_POINT_GROUP, PluginRegistry, PluginReloadHook

__all__ = [
    "BUILTIN_PLUGIN_FACTORIES",
    "PLUGIN_ENTRY_POINT_GROUP",
    "ActivitySink",
    "CoreCapability",
    "GitPlugin",
    "IndependentSessions",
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
    "TuiActivity",
    "TuiExtension",
    "register_builtin_plugins",
]
