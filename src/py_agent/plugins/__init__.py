"""Plugins package exports."""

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
    "PLUGIN_ENTRY_POINT_GROUP",
    "CoreCapability",
    "PluginContext",
    "PluginRegistry",
    "PyPlugin",
    "SlashCommand",
    "SlashCommandHandler",
    "SlashCommandResult",
    "TuiContribution",
]
