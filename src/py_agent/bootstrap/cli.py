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

lazy from py_agent.bootstrap.plugins import load_installed_plugins
lazy from py_agent.config import PySettings, ReasoningEffort, load_settings
lazy from py_agent.core.agent import load_skill_catalog
lazy from py_agent.core.session import LocalRuntime, list_persisted_sessions_readonly
lazy from py_agent.interfaces.cli import run_headless_stream
lazy from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
lazy from py_agent.interfaces.tui import PyApp
lazy from py_agent.plugins import PluginRegistry, register_builtin_plugins
lazy from py_agent.protocol import AgentRuntime, RunRequest, SessionSummary
lazy from py_agent.telemetry import configure_telemetry

PY_VERSION = "0.1.0"
DEFAULT_SERVE_HOST = "127.0.0.1"
DEFAULT_SERVE_PORT = 8765
CLI_USAGE_ERROR = 2


def _add_execution_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print Py version and exit without loading runtime dependencies.",
    )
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
    parser.add_argument(
        "-s",
        "--session",
        dest="thread_id",
        default=None,
        help="Resume or target a specific session thread ID.",
    )
    parser.add_argument(
        "--sessions",
        action="store_true",
        help="List persisted sessions and exit.",
    )
    parser.add_argument(
        "--skills",
        action="store_true",
        help="List discovered skills and exit.",
    )
    parser.add_argument(
        "--plugins",
        action="store_true",
        help="List enabled plugins and exit.",
    )


def _add_network_options(parser: argparse.ArgumentParser) -> None:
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
        description="Py: Textual TUI-based, AG-UI-powered Pydantic AI coding agent.",
    )
    _add_execution_options(parser)
    _add_network_options(parser)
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


def _parse_reasoning(value: str | None) -> ReasoningEffort | None:
    if value is None:
        return None
    mapping: dict[str, ReasoningEffort] = {
        "off": False,
        "minimal": "minimal",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "max": "max",
    }
    return mapping.get(value)


def build_settings_from_args(args: argparse.Namespace) -> PySettings:
    """Merge CLI flags onto layered TOML and PySettings environment defaults."""
    updates: dict[str, object] = {}
    if args.model is not None:
        updates["model"] = args.model
    reasoning = _parse_reasoning(args.reasoning)
    if reasoning is not None:
        updates["reasoning_effort"] = reasoning
    if args.telemetry:
        updates["telemetry_enabled"] = True
    return load_settings(workspace=args.workspace, cli_overrides=updates)


def _validate_args(args: argparse.Namespace) -> str | None:
    if args.serve and args.connect_url is not None:
        return "Cannot combine --serve and --connect."
    if args.connect_url is not None and not args.connect_url.startswith(("http://", "https://")):
        return "--connect URL must start with http:// or https://."
    if args.prompt is not None and len(args.prompt.strip()) == 0:
        return "Prompt (-p/--print) must not be empty."
    if args.json_events and args.prompt is None:
        return "--json requires -p/--print."
    return None


def _print_session_rows(sessions: Sequence[SessionSummary]) -> int:
    if len(sessions) == 0:
        print("No persisted sessions.")
        return 0
    for item in sessions:
        run_word = "run" if item.run_count == 1 else "runs"
        print(f"{item.thread_id}\t{item.run_count} {run_word}")
    return 0


async def _print_sessions(runtime: AgentRuntime) -> int:
    async with runtime:
        sessions = await runtime.list_sessions()
    return _print_session_rows(sessions)


async def _print_local_sessions(settings: PySettings) -> int:
    sessions = await list_persisted_sessions_readonly(settings)
    return _print_session_rows(sessions)


async def _print_skills(runtime: AgentRuntime) -> int:
    async with runtime:
        skills = await runtime.list_skill_summaries()
    if len(skills) == 0:
        print("No skills discovered.")
        return 0
    for skill in skills:
        print(skill.name)
    return 0


async def _print_local_skills(settings: PySettings) -> int:
    catalog = await load_skill_catalog(settings)
    if len(catalog.skills) == 0:
        print("No skills discovered.")
        return 0
    for skill in catalog.skills:
        print(skill.name)
    return 0


async def _run_headless_command(
    runtime: AgentRuntime,
    *,
    prompt: str,
    thread_id: str | None,
    json_events: bool,
) -> int:
    async with runtime:
        resolved_thread = thread_id if thread_id is not None else await runtime.new_session()
        request = RunRequest(thread_id=resolved_thread, prompt=prompt)
        return await run_headless_stream(
            runtime,
            request,
            json_events=json_events,
        )


def _dispatch_runtime_command(
    args: argparse.Namespace,
    runtime: AgentRuntime,
    settings: PySettings,
    plugins: PluginRegistry,
) -> int:
    if args.sessions:
        return asyncio.run(_print_sessions(runtime))
    if args.skills:
        return asyncio.run(_print_skills(runtime))
    if args.prompt is not None:
        return asyncio.run(
            _run_headless_command(
                runtime,
                prompt=args.prompt,
                thread_id=args.thread_id,
                json_events=bool(args.json_events),
            )
        )
    app = PyApp(runtime, settings, plugins=plugins, thread_id=args.thread_id)
    app.run()
    return 0


def _execute_cli(args: argparse.Namespace) -> int:
    settings = build_settings_from_args(args)
    configure_telemetry(settings)
    plugins = PluginRegistry()
    register_builtin_plugins(plugins, settings.enabled_plugins)
    load_installed_plugins(plugins)

    if args.plugins:
        for plugin_name in plugins.names:
            print(plugin_name)
        return 0

    if args.connect_url is None and args.sessions:
        return asyncio.run(_print_local_sessions(settings))
    if args.connect_url is None and args.skills:
        return asyncio.run(_print_local_skills(settings))

    if args.serve:
        local_runtime = LocalRuntime(settings, plugins=plugins)
        http_app = create_http_app(local_runtime)
        uvicorn.run(http_app, host=args.host, port=args.port)
        return 0

    runtime: AgentRuntime = (
        RemoteHttpRuntime(args.connect_url)
        if args.connect_url is not None
        else LocalRuntime(settings, plugins=plugins)
    )
    return _dispatch_runtime_command(args, runtime, settings, plugins)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `py` command."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.version:
        print(f"py {PY_VERSION}")
        return 0
    error = _validate_args(args)
    if error is not None:
        print(f"Error: {error}", file=sys.stderr)
        return CLI_USAGE_ERROR
    try:
        return _execute_cli(args)
    except (
        tomllib.TOMLDecodeError,
        ValidationError,
        httpx2.HTTPError,
        OSError,
        sqlite3.Error,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
