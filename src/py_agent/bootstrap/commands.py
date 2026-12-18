"""Read-only and local inspection helpers invoked by the `py` CLI."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from py_agent.bootstrap.plugins import load_installed_plugins
from py_agent.config import (
    PySettings,
    load_settings,
    resolve_config_target,
    update_enabled_plugins,
)
from py_agent.core.agent import discover_agent_specs, load_skill_catalog
from py_agent.core.session import list_persisted_sessions_readonly
from py_agent.interfaces.cli import run_headless_stream
from py_agent.plugins import (
    BUILTIN_PLUGIN_FACTORIES,
    PluginRegistry,
    register_builtin_plugins,
)
from py_agent.protocol import AgentRuntime, RunRequest, SessionSummary


def print_session_rows(sessions: Sequence[SessionSummary]) -> int:
    """Print persisted session rows cleanly to stdout."""
    if len(sessions) == 0:
        print("No persisted sessions.")
        return 0
    for item in sessions:
        run_word = "run" if item.run_count == 1 else "runs"
        print(f"{item.thread_id}\t{item.run_count} {run_word}")
    return 0


async def print_sessions(runtime: AgentRuntime) -> int:
    """Print persisted sessions via an active AgentRuntime."""
    async with runtime:
        sessions = await runtime.list_sessions()
    return print_session_rows(sessions)


async def print_local_sessions(settings: PySettings) -> int:
    """Print local persisted sessions read-only without creating `.py/`."""
    sessions = await list_persisted_sessions_readonly(settings)
    return print_session_rows(sessions)


async def print_skills(runtime: AgentRuntime) -> int:
    """Print discovered skills via an active AgentRuntime."""
    async with runtime:
        skills = await runtime.list_skill_summaries()
    if len(skills) == 0:
        print("No skills discovered.")
        return 0
    for skill in skills:
        print(skill.name)
    return 0


async def print_local_skills(settings: PySettings) -> int:
    """Print local skills read-only without creating `.py/`."""
    catalog = await load_skill_catalog(settings)
    if len(catalog.skills) == 0:
        print("No skills discovered.")
        return 0
    for skill in catalog.skills:
        print(skill.name)
    return 0


def print_plugins(plugins: PluginRegistry) -> int:
    """Print enabled plugin names."""
    for plugin_name in plugins.names:
        print(plugin_name)
    return 0


def print_local_agents(settings: PySettings) -> int:
    """Print discovered YAML agent specs read-only."""
    specs = discover_agent_specs(settings)
    if len(specs) == 0:
        print("No YAML agent specs discovered.")
        return 0
    for spec in specs:
        desc = f"\t{spec.description}" if len(spec.description) > 0 else ""
        print(f"{spec.name}{desc}")
    return 0


async def run_headless_command(
    runtime: AgentRuntime,
    *,
    prompt: str,
    thread_id: str | None,
    json_events: bool,
) -> int:
    """Run one headless prompt turn and stream output to stdout."""
    async with runtime:
        resolved_thread = thread_id if thread_id is not None else await runtime.new_session()
        request = RunRequest(thread_id=resolved_thread, prompt=prompt)
        return await run_headless_stream(
            runtime,
            request,
            json_events=json_events,
        )


def _build_plugins_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="py plugins",
        description="Inspect or manage enabled Py plugins in project or global config.toml.",
    )
    sub = parser.add_subparsers(dest="plugin_action")

    list_cmd = sub.add_parser("list", help="List enabled and available built-in plugins.")
    list_cmd.add_argument("-w", "--workspace", type=Path, default=None)

    for action_name, help_text in (
        ("enable", "Enable a plugin in project or global config.toml."),
        ("disable", "Disable a plugin in project or global config.toml."),
    ):
        cmd = sub.add_parser(action_name, help=help_text)
        cmd.add_argument("name", help="Plugin name (for example: git, plan).")
        cmd.add_argument("-w", "--workspace", type=Path, default=None)
        cmd.add_argument(
            "--global",
            dest="global_scope",
            action="store_true",
            help="Write to ~/.config/py/config.toml instead of .py/config.toml.",
        )
    return parser


def run_plugins_subcommand(sub_argv: Sequence[str]) -> int:
    """Handle `py plugins [list|enable <name>|disable <name>]` cleanly."""
    args = _build_plugins_parser().parse_args(list(sub_argv))
    action = args.plugin_action or "list"
    workspace = getattr(args, "workspace", None)
    settings = load_settings(workspace=workspace)

    if action == "list":
        plugins = PluginRegistry()
        register_builtin_plugins(plugins, settings.enabled_plugins)
        load_installed_plugins(plugins)
        enabled = set(plugins.names)
        known = sorted(enabled | set(BUILTIN_PLUGIN_FACTORIES.keys()))
        for name in known:
            state = "enabled" if name in enabled else "disabled"
            source = "builtin" if name in BUILTIN_PLUGIN_FACTORIES else "external"
            print(f"{name}\t{state}\t({source})")
        return 0

    target = resolve_config_target(
        settings.resolved_workspace,
        global_scope=bool(args.global_scope),
    )
    updated = update_enabled_plugins(
        target,
        action="enable" if action == "enable" else "disable",
        plugin_name=str(args.name),
        current_enabled=settings.enabled_plugins,
    )
    verb = "Enabled" if action == "enable" else "Disabled"
    listed = ", ".join(updated) if len(updated) > 0 else "none"
    print(f"{verb} plugin '{args.name}' in {target} (enabled: {listed})")
    return 0
