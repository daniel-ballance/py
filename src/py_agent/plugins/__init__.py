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
    PyPlugin,
    SlashCommand,
    SlashCommandHandler,
    SlashCommandResult,
    ToolHeaderRenderer,
    ToolRenderer,
    TuiContribution,
)
from py_agent.plugins.registry import PLUGIN_ENTRY_POINT_GROUP, PluginRegistry

__all__ = [
    "BUILTIN_PLUGIN_FACTORIES",
    "PLUGIN_ENTRY_POINT_GROUP",
    "CoreCapability",
    "GitPlugin",
    "PlanPlugin",
    "PluginContext",
    "PluginRegistry",
    "PromptHook",
    "PyPlugin",
    "SlashCommand",
    "SlashCommandHandler",
    "SlashCommandResult",
    "ToolHeaderRenderer",
    "ToolRenderer",
    "TuiContribution",
    "register_builtin_plugins",
]
