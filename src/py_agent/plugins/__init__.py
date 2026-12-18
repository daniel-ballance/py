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
    PyPlugin,
    SlashCommand,
    SlashCommandHandler,
    SlashCommandResult,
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
    "PyPlugin",
    "SlashCommand",
    "SlashCommandHandler",
    "SlashCommandResult",
    "TuiContribution",
    "register_builtin_plugins",
]
