"""Read-only and local inspection helpers invoked by the `py` CLI."""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from py_agent.bootstrap.plugins import load_all_plugins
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
)
from py_agent.protocol import AgentRuntime, RunRequest, SessionSummary
from py_agent.providers import PROVIDERS, check_provider_status, login_provider
lazy from py_agent.interfaces.tui import PyApp, decode_restart_handoff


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


async def print_local_skills(
    settings: PySettings,
    plugins: PluginRegistry | None = None,
) -> int:
    """Print local skills read-only without creating `.py/`."""
    extra = plugins.skill_dirs if plugins is not None else ()
    catalog = await load_skill_catalog(settings, extra_dirs=extra)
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


def print_local_agents(
    settings: PySettings,
    plugins: PluginRegistry | None = None,
) -> int:
    """Print discovered YAML agent specs read-only."""
    extra = plugins.agent_dirs if plugins is not None else ()
    specs = discover_agent_specs(settings, extra_dirs=extra)
    if len(specs) == 0:
        print("No YAML agent specs discovered.")
        return 0
    for spec in specs:
        desc = f"\t{spec.description}" if len(spec.description) > 0 else ""
        print(f"{spec.name}{desc}")
    return 0


async def resolve_latest_session_id(
    runtime: AgentRuntime,
    settings: PySettings,
    *,
    is_remote: bool,
) -> str | None:
    """Return the most recent persisted session thread ID, or None if no sessions exist."""
    if not is_remote:
        sessions = await list_persisted_sessions_readonly(settings)
    else:
        async with runtime:
            sessions = await runtime.list_sessions()
    return sessions[0].thread_id if len(sessions) > 0 else None


async def resolve_session_target(
    args: argparse.Namespace,
    runtime: AgentRuntime,
    settings: PySettings,
) -> tuple[str | None, bool]:
    """Resolve CLI session flags (-s, -r/--resume, -c/--continue) into (thread_id, open_picker)."""
    if args.thread_id is not None:
        return str(args.thread_id), False
    if args.resume_thread_id is not None:
        cleaned = str(args.resume_thread_id).strip()
        return (cleaned, False) if len(cleaned) > 0 else (None, True)
    if args.continue_latest:
        latest = await resolve_latest_session_id(
            runtime,
            settings,
            is_remote=args.connect_url is not None,
        )
        return latest, False
    return None, False


def format_resume_hint(session_id: str, *, connect_url: str | None = None) -> str:
    """Format the copy-pasteable CLI command to resume a session after exiting the TUI."""
    if connect_url is not None:
        return f"Resume this session with:\n  py --connect {connect_url} --resume {session_id}"
    return f"Resume this session with:\n  py --resume {session_id}"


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
            help="Write to ~/.py/config.toml instead of .py/config.toml.",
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
        records = load_all_plugins(plugins, settings)
        by_name = {rec.name: rec for rec in records}
        enabled = set(plugins.names)
        known = sorted(
            enabled | set(BUILTIN_PLUGIN_FACTORIES.keys()) | set(settings.disabled_plugins)
        )
        for name in known:
            state = "enabled" if name in enabled else "disabled"
            rec = by_name.get(name)
            source = (
                rec.source
                if rec is not None
                else ("builtin" if name in BUILTIN_PLUGIN_FACTORIES else "external")
            )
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


def print_provider_statuses(settings: PySettings | None = None) -> int:
    """Print installation and sign-in status for every subscription provider."""
    for prefix, spec in PROVIDERS.items():
        status = check_provider_status(prefix, settings=settings)
        if status.error is not None:
            state = f"error ({status.error})"
        elif not status.installed:
            state = f"not installed (uv sync --extra {spec.extra})"
        elif status.signed_in:
            suffix = f" ({status.source})" if status.source is not None else ""
            state = f"signed in{suffix}"
        else:
            state = "installed, not signed in"
        print(f"{prefix:<14}\t{state}\t{spec.display_name}")
    return 0


def dispatch_subcommand(raw_argv: Sequence[str]) -> int | None:
    """Dispatch `py plugins`, `py providers`, or `py login` subcommands if matched."""
    if len(raw_argv) == 0:
        return None
    head = raw_argv[0]
    if head == "plugins":
        return run_plugins_subcommand(raw_argv[1:])
    if head == "providers":
        return print_provider_statuses(load_settings())
    if head == "login":
        return run_login_subcommand(raw_argv[1:])
    return None


def run_login_subcommand(sub_argv: Sequence[str]) -> int:
    """Handle `py login <x|x@profile|claude|google-ai>`."""
    parser = argparse.ArgumentParser(
        prog="py login",
        description="Sign in to a Py subscription provider (x, claude, or google-ai).",
    )
    parser.add_argument("provider", help="Subscription provider: x, x@<profile>, claude, google-ai")
    parser.add_argument("-w", "--workspace", type=Path, default=None)
    args = parser.parse_args(list(sub_argv))
    settings = load_settings(workspace=args.workspace)
    summary = asyncio.run(login_provider(str(args.provider), settings=settings))
    print(summary)
    return 0


def exec_restart_handoff(
    thread_id: str,
    continuation: str,
    *,
    workspace: Path,
    connect_url: str | None = None,
) -> int:
    """Spawn a fresh `py` process resuming thread_id with continuation and return its exit code."""
    cmd = [
        sys.executable,
        "-m",
        "py_agent.bootstrap.cli",
        "-w",
        str(workspace),
        "--resume",
        thread_id,
        "--startup-prompt",
        continuation,
    ]
    if connect_url is not None and len(connect_url.strip()) > 0:
        cmd.extend(["--connect", connect_url])

    async def _run_child() -> int:
        proc = await asyncio.create_subprocess_exec(*cmd)
        return await proc.wait()

    return asyncio.run(_run_child())


def run_interactive_tui(
    args: argparse.Namespace,
    runtime: AgentRuntime,
    settings: PySettings,
    plugins: PluginRegistry,
    session_target: tuple[str | None, bool],
) -> int:
    """Launch PyApp, handle `self_reload(mode='restart')` handoffs, and print resume hints."""
    thread_id, open_picker = session_target
    app = PyApp(
        runtime,
        settings,
        plugins=plugins,
        thread_id=thread_id,
        open_session_picker=open_picker,
    )
    if args.startup_prompt is not None:
        app.queue_startup_prompt(args.startup_prompt)
    resumed_id = app.run()
    restart = decode_restart_handoff(resumed_id)
    if restart is not None:
        return exec_restart_handoff(
            restart[0],
            restart[1],
            workspace=settings.resolved_workspace,
            connect_url=args.connect_url,
        )
    if isinstance(resumed_id, str) and len(resumed_id) > 0:
        print(f"\n{format_resume_hint(resumed_id, connect_url=args.connect_url)}")
    return 0
