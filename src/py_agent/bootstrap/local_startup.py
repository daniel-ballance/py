"""Deferred local TUI bootstrap: paint the composer while the core runtime imports."""

import argparse
lazy import asyncio

lazy from pydantic_ai.models.openai_codex import OpenAICodexModel

from py_agent.config import PySettings
from py_agent.config.providers import model_provider
lazy from py_agent.bootstrap.commands import finish_tui_exit
lazy from py_agent.bootstrap.gc_policy import finish_startup
lazy from py_agent.bootstrap.plugins import load_all_plugins
lazy from py_agent.core.session import LocalRuntime
lazy from py_agent.interfaces.tui import PyApp
lazy from py_agent.interfaces.tui.boot.runtime import DeferredRuntime
lazy from py_agent.interfaces.tui.keys.terminal_keys import terminal_keys
lazy from py_agent.plugins import PluginRegistry
lazy from py_agent.protocol import AgentRuntime
lazy from py_agent.telemetry import configure_telemetry


def can_defer_local_tui(args: argparse.Namespace) -> bool:
    """Return True for a fresh plain local TUI start with no session/service flags."""
    return not any(
        (
            args.acp,
            args.serve,
            args.connect_url is not None,
            args.prompt is not None,
            args.sessions,
            args.skills,
            args.plugins,
            args.providers,
            args.agents,
            args.thread_id is not None,
            args.resume_thread_id is not None,
            args.continue_latest,
            args.startup_prompt is not None,
            args.agent_name is not None,
        )
    )


def _preload_local_runtime_modules(model: str) -> None:
    """Import heavy core/session modules on a worker thread before loop-bound construction."""
    _ = (load_all_plugins, configure_telemetry, LocalRuntime)
    if model_provider(model) == "openai-codex":
        _ = OpenAICodexModel


def run_deferred_local_tui(args: argparse.Namespace, settings: PySettings) -> int:
    """Launch PyApp immediately while core imports, plugins, and LocalRuntime load."""

    async def _boot_local_runtime() -> tuple[AgentRuntime, PySettings, PluginRegistry]:
        await asyncio.to_thread(_preload_local_runtime_modules, settings.model)
        plugins = PluginRegistry()
        load_all_plugins(plugins, settings)
        configure_telemetry(settings)
        runtime = LocalRuntime(settings, plugins=plugins, allow_self_reload=True)
        finish_startup()
        return runtime, settings, plugins

    app = PyApp(DeferredRuntime(_boot_local_runtime), settings)
    with terminal_keys():
        resumed_id = app.run()
    if app.startup_error is not None:
        raise app.startup_error
    return finish_tui_exit(args, settings, resumed_id)
