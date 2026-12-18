"""Read-only and local inspection helpers invoked by the `py` CLI."""

from collections.abc import Sequence

from py_agent.config import PySettings
from py_agent.core.agent import discover_agent_specs, load_skill_catalog
from py_agent.core.session import list_persisted_sessions_readonly
from py_agent.interfaces.cli import run_headless_stream
from py_agent.plugins import PluginRegistry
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
