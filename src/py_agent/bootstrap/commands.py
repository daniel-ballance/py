"""Read-only and local inspection helpers invoked by the `py` CLI."""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from py_agent.bootstrap.gc_policy import finish_startup
from py_agent.bootstrap.packages import PACKAGE_COMMANDS, run_package_command
from py_agent.bootstrap.plugin_commands import run_plugins_subcommand
from py_agent.bootstrap.trust import run_trust_subcommand
from py_agent.config import PySettings, load_settings
from py_agent.config.providers import canonical_provider, model_provider
from py_agent.plugins import PluginRegistry
from py_agent.protocol import AgentRuntime, RunRequest, SessionSummary
lazy from py_agent.bootstrap.provider_commands import print_provider_statuses, run_login_subcommand
lazy from py_agent.core.session import list_persisted_sessions_readonly
lazy from py_agent.interfaces.cli import run_headless_stream
lazy from py_agent.interfaces.tui import PyApp, decode_restart_handoff
lazy from py_agent.interfaces.tui.keys.terminal_keys import terminal_keys
lazy from py_agent.plugins.builtin.skills import load_skill_catalog
lazy from py_agent.plugins.specs import discover_agent_specs


def try_local_readonly_command(
    args: argparse.Namespace,
    settings: PySettings,
    plugins: PluginRegistry,
) -> int | None:
    if args.plugins:
        return print_plugins(plugins)
    if args.providers:
        return print_provider_statuses(settings, plugins)
    if args.agents:
        return print_local_agents(settings, plugins)
    if args.connect_url is None and args.sessions:
        return asyncio.run(print_local_sessions(settings))
    if args.connect_url is None and args.skills:
        return asyncio.run(print_local_skills(settings, plugins))
    return None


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
    if plugins is not None and "skills" not in plugins.names:
        print("Skills plugin is disabled.")
        return 0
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


def dispatch_subcommand(raw_argv: Sequence[str]) -> int | None:
    """Dispatch plugin, provider and trust management commands."""
    head = raw_argv[0] if raw_argv else ""
    if head in PACKAGE_COMMANDS:
        return run_package_command(head, raw_argv[1:])
    if head == "trust":
        return run_trust_subcommand(raw_argv[1:])
    if head == "plugins":
        return run_plugins_subcommand(raw_argv[1:])
    if head == "providers":
        return print_provider_statuses(load_settings())
    if head == "login":
        return run_login_subcommand(raw_argv[1:])
    return None


def _restart_flags(args: argparse.Namespace) -> list[str]:
    flags = ["--no-plugins"] if args.no_plugins else []
    for option, value in (
        ("--model", args.model),
        ("--reasoning", args.reasoning),
        ("--agent", args.agent_name),
    ):
        if value is not None:
            flags.extend([option, value])
    if args.telemetry:
        flags.append("--telemetry")
    return flags


def exec_restart_handoff(
    thread_id: str,
    continuation: str,
    *,
    workspace: Path,
    connect_url: str | None = None,
    flags: Sequence[str] = (),
) -> int:
    """Spawn a fresh `py` process resuming thread_id with continuation and return its exit code."""
    cmd = [
        sys.executable,
        "-m",
        "py_agent.bootstrap.cli",
        *flags,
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


def finish_tui_exit(
    args: argparse.Namespace,
    settings: PySettings,
    resumed_id: str | None,
) -> int:
    """Handle restart handoff or print resume hint after PyApp exits."""
    restart = decode_restart_handoff(resumed_id)
    if restart is not None:
        return exec_restart_handoff(
            restart[0],
            restart[1],
            workspace=settings.resolved_workspace,
            connect_url=args.connect_url,
            flags=[*_restart_flags(args), "--trust" if settings.project_trusted else "--no-trust"],
        )
    if isinstance(resumed_id, str) and len(resumed_id) > 0:
        print(f"\n{format_resume_hint(resumed_id, connect_url=args.connect_url)}")
    return 0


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
    finish_startup()
    with terminal_keys():
        resumed_id = app.run()
    return finish_tui_exit(args, settings, resumed_id)


def validate_args(args: argparse.Namespace) -> str | None:
    session_flags = sum(
        (
            args.thread_id is not None,
            args.resume_thread_id is not None,
            bool(args.continue_latest),
        )
    )
    checks = (
        (
            args.acp
            and (
                session_flags
                or args.serve
                or args.connect_url is not None
                or args.prompt is not None
                or args.sessions
                or args.skills
                or args.plugins
                or args.agents
                or args.providers
                or args.startup_prompt
            ),
            "ACP owns the transport, prompts and session selection.",
        ),
        (args.provider is not None and not args.acp, "--provider requires acp."),
        (bool(args.without_plugin) and not args.acp, "--without-plugin requires acp."),
        (
            args.provider is not None
            and args.model is not None
            and model_provider(args.model) != canonical_provider(args.provider),
            "--model must belong to --provider.",
        ),
        (args.serve and args.connect_url is not None, "Cannot combine --serve and --connect."),
        (
            args.connect_url is not None
            and not args.connect_url.startswith(("http://", "https://")),
            "--connect URL must start with http:// or https://.",
        ),
        (session_flags > 1, "Cannot combine --session, --resume, and --continue."),
        (
            args.resume_thread_id == "" and args.prompt is not None,
            "--resume without a session ID requires TUI mode (pass an ID or use --continue).",
        ),
        (
            args.prompt is not None and len(args.prompt.strip()) == 0,
            "Prompt (-p/--print) must not be empty.",
        ),
        (args.json_events and args.prompt is None, "--json requires -p/--print."),
    )
    for failed, message in checks:
        if failed:
            return message
    return None
