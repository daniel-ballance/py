"""CLI composition root using PEP 810 explicit lazy imports for fast startup."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
lazy import asyncio
lazy import sqlite3
lazy import tomllib

lazy import httpx2
lazy import uvicorn
lazy from pydantic import ValidationError
lazy from pydantic_ai.exceptions import UserError

lazy from py_agent.bootstrap.acp import run_acp_command, scope_to_provider
lazy from py_agent.bootstrap.commands import (
    dispatch_subcommand,
    print_sessions,
    print_skills,
    resolve_session_target,
    run_headless_command,
    run_interactive_tui,
    try_local_readonly_command,
    validate_args,
)
lazy from py_agent.bootstrap.gc_policy import begin_startup, finish_startup
lazy from py_agent.bootstrap.local_startup import can_defer_local_tui, run_deferred_local_tui
lazy from py_agent.bootstrap.plugins import load_all_plugins
lazy from py_agent.bootstrap.trust import add_trust_options, ask_local_trust, interactive_startup
lazy from py_agent.config import PySettings, label_to_reasoning_level, load_settings
lazy from py_agent.core.agent import (
    apply_agent_spec_to_settings,
    resolve_agent_spec,
)
lazy from py_agent.core.session import LocalRuntime
lazy from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
lazy from py_agent.plugins import PluginRegistry
lazy from py_agent.protocol import AgentRuntime
lazy from py_agent.telemetry import configure_telemetry

ACP_PROVIDERS = ("chatgpt", "claude", "google-ai", "x")

PY_VERSION = "0.1.0"
DEFAULT_SERVE_HOST = "127.0.0.1"
DEFAULT_SERVE_PORT = 8765
CLI_USAGE_ERROR = 2


def _add_execution_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--startup-prompt", help=argparse.SUPPRESS)
    parser.add_argument("--version", action="store_true", help="Print Py version and exit.")
    parser.add_argument(
        "-p",
        "--print",
        dest="prompt",
        default=None,
        help="Run one prompt in headless print mode and exit.",
    )
    parser.add_argument(
        "--json",
        dest="json_events",
        action="store_true",
        help="Emit AG-UI 1.0 JSONL events when running in headless mode.",
    )


def _add_session_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-s",
        "--session",
        dest="thread_id",
        default=None,
        help="Resume or target a specific session thread ID.",
    )
    parser.add_argument(
        "-r",
        "--resume",
        dest="resume_thread_id",
        nargs="?",
        const="",
        default=None,
        metavar="SESSION_ID",
        help="Resume a session by ID, or open the interactive session picker if omitted.",
    )
    parser.add_argument(
        "-c",
        "--continue",
        dest="continue_latest",
        action="store_true",
        help="Continue the most recent persisted session.",
    )
    parser.add_argument("--sessions", action="store_true", help="List persisted sessions and exit.")
    parser.add_argument("--skills", action="store_true", help="List discovered skills and exit.")
    parser.add_argument(
        "--no-plugins", action="store_true", help="Skip all plugin discovery, including on reload."
    )
    parser.add_argument("--plugins", action="store_true", help="List enabled plugins and exit.")
    parser.add_argument(
        "--providers",
        action="store_true",
        help="Show subscription provider install and sign-in status and exit.",
    )
    parser.add_argument(
        "--agents",
        action="store_true",
        help="List discovered YAML agent specs and exit.",
    )
    parser.add_argument(
        "--agent",
        dest="agent_name",
        default=None,
        help="Run a named project, user or plugin YAML agent spec.",
    )


def _add_network_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--acp", action="store_true", help="Run as an Agent Client Protocol agent over stdio."
    )
    parser.add_argument(
        "--provider",
        choices=ACP_PROVIDERS,
        default=None,
        help="With acp, offer only this subscription provider's models.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Serve Py over HTTP/SSE using the AG-UI 1.0 protocol.",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_SERVE_HOST,
        help=f"Bind host for --serve (default: {DEFAULT_SERVE_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_SERVE_PORT,
        help=f"Bind port for --serve (default: {DEFAULT_SERVE_PORT}).",
    )
    parser.add_argument(
        "--connect",
        dest="connect_url",
        default=None,
        help="Connect the TUI or CLI to a remote Py AG-UI 1.0 HTTP server URL.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the `py` CLI."""
    parser = argparse.ArgumentParser(
        prog="py",
        epilog=(
            "Manage plugin packages with py install, list, update or remove. "
            "Use py plugins for activation and py trust [--list | --revoke | --forget] "
            "for saved folder decisions."
        ),
        description="Py: Textual TUI-based, AG-UI-powered Pydantic AI coding agent.",
    )
    _add_execution_options(parser)
    _add_session_options(parser)
    _add_network_options(parser)
    add_trust_options(parser)
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Model identifier (default: openai-codex:gpt-6.3-astra).",
    )
    parser.add_argument(
        "--reasoning",
        choices=("off", "minimal", "low", "medium", "high", "xhigh", "max"),
        default=None,
        help="Reasoning effort level (default: low).",
    )
    parser.add_argument(
        "-w",
        "--workspace",
        type=Path,
        default=None,
        help="Workspace root directory (default: current directory).",
    )
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Enable Logfire / OpenTelemetry instrumentation.",
    )
    return parser


def build_settings_from_args(
    args: argparse.Namespace,
    *,
    plugins: PluginRegistry | None = None,
    current: PySettings | None = None,
) -> PySettings:
    """Merge CLI flags onto layered TOML and PySettings environment defaults."""
    updates: dict[str, object] = {}
    if args.model is not None:
        updates["model"] = args.model
    reasoning = label_to_reasoning_level(args.reasoning) if args.reasoning else None
    if reasoning is not None:
        updates["reasoning_effort"] = reasoning
    if args.no_plugins:
        updates["no_plugins"] = True
    if args.telemetry:
        updates["telemetry_enabled"] = True
    settings = load_settings(
        workspace=current.resolved_workspace if current else args.workspace,
        project_trusted=current.project_trusted if current else args.project_trusted,
        trust_prompt=ask_local_trust if current is None and interactive_startup(args) else None,
        cli_overrides=updates,
    )
    provider = getattr(args, "provider", None)
    if isinstance(provider, str):
        settings = scope_to_provider(settings, provider)
    if args.prompt is not None:
        disabled = (*settings.disabled_plugins, "ask_user")
        settings = settings.model_copy(update={"disabled_plugins": disabled})
    if plugins is not None:
        load_all_plugins(plugins, settings)
    agent_name = getattr(args, "agent_name", None)
    if isinstance(agent_name, str) and len(agent_name.strip()) > 0:
        discovered = resolve_agent_spec(
            settings, agent_name, extra_dirs=plugins.agent_dirs if plugins is not None else ()
        )
        settings = apply_agent_spec_to_settings(settings, discovered).model_copy(update=updates)
    if plugins is not None:
        plugins.settings = settings
    return settings


def _dispatch_runtime_command(
    args: argparse.Namespace,
    runtime: AgentRuntime,
    settings: PySettings,
    plugins: PluginRegistry,
) -> int:
    if args.sessions:
        return asyncio.run(print_sessions(runtime))
    if args.skills:
        return asyncio.run(print_skills(runtime))
    target_thread, open_picker = asyncio.run(resolve_session_target(args, runtime, settings))
    if args.prompt is not None:
        finish_startup()
        return asyncio.run(
            run_headless_command(
                runtime,
                prompt=args.prompt,
                thread_id=target_thread,
                json_events=bool(args.json_events),
            )
        )
    return run_interactive_tui(
        args,
        runtime,
        settings,
        plugins,
        (target_thread, open_picker),
    )


def _execute_cli(args: argparse.Namespace) -> int:
    if args.acp:
        return run_acp_command(args, build_settings_from_args, PY_VERSION)
    if can_defer_local_tui(args):
        return run_deferred_local_tui(args, build_settings_from_args(args))
    plugins = PluginRegistry()
    settings = build_settings_from_args(args, plugins=plugins)
    configure_telemetry(settings)

    readonly_rc = try_local_readonly_command(args, settings, plugins)
    if readonly_rc is not None:
        return readonly_rc

    if args.serve:
        local_runtime = LocalRuntime(settings, plugins=plugins)
        http_app = create_http_app(local_runtime)
        finish_startup()
        uvicorn.run(http_app, host=args.host, port=args.port)
        return 0

    def reload_client() -> None:
        registry = PluginRegistry()
        refreshed = build_settings_from_args(args, plugins=registry, current=settings)
        if plugins.validate_reload is not None:
            plugins.validate_reload(registry, refreshed)
        plugins.adopt(registry, refreshed)

    runtime: AgentRuntime = (
        RemoteHttpRuntime(args.connect_url, on_reload=reload_client)
        if args.connect_url is not None
        else LocalRuntime(settings, plugins=plugins, allow_self_reload=args.prompt is None)
    )
    return _dispatch_runtime_command(args, runtime, settings, plugins)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `py` command; without `argv` it owns the process and its GC policy."""
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    if argv is None:
        begin_startup()
    try:
        if raw_argv[:1] == ["acp"]:
            raw_argv[0] = "--acp"
        if raw_argv and not raw_argv[0].startswith("-"):
            sub_rc = dispatch_subcommand(raw_argv)
            if sub_rc is not None:
                return sub_rc
        args = build_parser().parse_args(raw_argv)
        if args.version:
            print(f"py {PY_VERSION}")
            return 0
        error = validate_args(args)
        if error is not None:
            print(f"Error: {error}", file=sys.stderr)
            return CLI_USAGE_ERROR
        return _execute_cli(args)
    except (
        tomllib.TOMLDecodeError,
        ValidationError,
        UserError,
        httpx2.HTTPError,
        OSError,
        sqlite3.Error,
        ValueError,
        RuntimeError,
    ) as exc:
        message = str(exc)
        if isinstance(exc, ValidationError) and exc.title == "PySettings":
            issues = exc.errors(include_input=False, include_url=False)
            controls = {"keybindings", "steering_mode", "follow_up_mode"}
            if all(e["loc"] and e["loc"][0] in controls for e in issues):
                message = "\n".join(
                    f"{e['loc'][0]}: {e['msg'].removeprefix('Value error, ')}" for e in issues
                )
        print(f"Error: {message}", file=sys.stderr)
        return 1
    finally:
        finish_startup()


if __name__ == "__main__":
    sys.exit(main())
