"""CLI composition root using PEP 810 explicit lazy imports for fast startup."""

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path

lazy from py_agent.bootstrap.plugins import load_installed_plugins
lazy from py_agent.config import PySettings, ReasoningEffort
lazy from py_agent.core.session import LocalRuntime
lazy from py_agent.interfaces.cli import run_headless
lazy from py_agent.interfaces.tui import PyApp
lazy from py_agent.plugins import PluginRegistry
lazy from py_agent.protocol import RunRequest
lazy from py_agent.telemetry import configure_telemetry

PY_VERSION = "0.1.0"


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


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the `py` CLI."""
    parser = argparse.ArgumentParser(
        prog="py",
        description="Py: Textual TUI-based, AG-UI-powered Pydantic AI coding agent.",
    )
    _add_execution_options(parser)
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Model identifier (default: openai-codex:gpt-6.3-astra).",
    )
    parser.add_argument(
        "--reasoning",
        choices=("low", "medium", "high", "off"),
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
    if value == "off":
        return False
    if value == "low":
        return "low"
    if value == "medium":
        return "medium"
    return "high"


def build_settings_from_args(args: argparse.Namespace) -> PySettings:
    """Merge CLI flags onto PySettings environment defaults."""
    base = PySettings()
    updates: dict[str, object] = {}
    if args.model is not None:
        updates["model"] = args.model
    reasoning = _parse_reasoning(args.reasoning)
    if reasoning is not None:
        updates["reasoning_effort"] = reasoning
    if args.workspace is not None:
        updates["workspace"] = args.workspace
    if args.telemetry:
        updates["telemetry_enabled"] = True
    return base.model_copy(update=updates)


async def _print_sessions(runtime: LocalRuntime) -> int:
    sessions = await runtime.list_sessions()
    if len(sessions) == 0:
        print("No persisted sessions.")
        return 0
    for item in sessions:
        print(f"{item.thread_id}\t{item.run_count} runs")
    return 0


def _print_skills(runtime: LocalRuntime) -> int:
    skills = runtime.list_skills()
    if len(skills) == 0:
        print("No skills discovered.")
        return 0
    for skill in skills:
        print(skill)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `py` command."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.version:
        print(f"py {PY_VERSION}")
        return 0

    settings = build_settings_from_args(args)
    configure_telemetry(settings)
    plugins = PluginRegistry()
    load_installed_plugins(plugins)
    runtime = LocalRuntime(settings, plugins=plugins)

    if args.sessions:
        return asyncio.run(_print_sessions(runtime))
    if args.skills:
        return _print_skills(runtime)
    if args.prompt is not None:
        thread_id = (
            args.thread_id if args.thread_id is not None else asyncio.run(runtime.new_session())
        )
        request = RunRequest(thread_id=thread_id, prompt=args.prompt)
        return asyncio.run(run_headless(runtime, request, json_events=bool(args.json_events)))

    app = PyApp(runtime, settings, plugins=plugins, thread_id=args.thread_id)
    app.run()
    return 0
