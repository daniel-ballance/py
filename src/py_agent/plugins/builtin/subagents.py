"""Optional delegation to YAML specialists."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

lazy from pydantic_ai import Agent
lazy from pydantic_ai.capabilities import AbstractCapability, Caching, LocalWorkspace, Thinking
lazy from pydantic_ai.models import Model
lazy from pydantic_ai_harness import FileSystem, RepoContext, Shell
lazy from pydantic_ai_harness.sub_agents import SubAgent, SubAgents

from py_agent.config import PySettings
from py_agent.plugins.contracts import (
    CoreCapability,
    PluginContext,
    PyPlugin,
    ToolRenderer,
    TuiExtension,
)
lazy from py_agent.plugins.specs import (
    DEFAULT_SUBAGENT_MAX_DEPTH,
    READ_ONLY_FILESYSTEM_TOOLS,
    DiscoveredAgentSpec,
    discover_agent_specs,
)


def _delegate_header(_name: str, args: Mapping[str, object]) -> str | None:
    agent = args.get("agent_name")
    if not isinstance(agent, str):
        return None
    task = str(args.get("task", "")).strip()
    return f"subagent {agent}" + (f"\n{task.splitlines()[0][:120]}" if task else "")


class SubagentsPlugin(PyPlugin):
    name = "subagents"
    description = "Delegate to YAML specialists."

    @property
    def native_capabilities(self) -> tuple[type[CoreCapability], ...]:
        return (SubAgents,)

    def agent_capability(self, ctx: PluginContext) -> CoreCapability | None:
        if ctx.agent is None:
            return None
        return build_subagents_capability(
            ctx.settings,
            default_model=ctx.agent.model,
            resolve=ctx.agent.resolve,
            exclude_name=ctx.settings.active_agent,
            extra_dirs=ctx.agent_dirs,
        )

    def tui_extension(self, ctx: PluginContext) -> TuiExtension:
        _ = ctx
        return TuiExtension(tool_renderers=[ToolRenderer("delegate_task", _delegate_header)])


def _build_subagent_capabilities(
    settings: PySettings,
    discovered: DiscoveredAgentSpec,
) -> list[AbstractCapability[None]]:
    fs_tools = READ_ONLY_FILESYSTEM_TOOLS if discovered.read_only else settings.filesystem_tools
    caps: list[AbstractCapability[None]] = [
        LocalWorkspace(settings.resolved_workspace),
        FileSystem(tools=fs_tools),
        RepoContext(),
        Caching(),
    ]
    if not discovered.read_only and len(settings.shell_tools) > 0:
        caps.append(Shell(tools=settings.shell_tools, denied_commands=[]))
    effort = (
        discovered.reasoning_effort
        if discovered.reasoning_effort is not None
        else settings.reasoning_effort
    )
    if effort is not False:
        caps.append(Thinking(effort=effort, summary=True))
    return caps


def build_subagents_capability(
    settings: PySettings,
    *,
    default_model: Model | str,
    resolve: Callable[[str], Model | str],
    exclude_name: str | None = None,
    extra_dirs: Sequence[Path] = (),
) -> SubAgents[None] | None:
    """Build a Harness SubAgents capability from discovered YAML specialist profiles."""
    if not settings.enable_subagents:
        return None
    discovered = discover_agent_specs(settings, extra_dirs=extra_dirs)
    delegates: list[SubAgent[None]] = []
    for item in discovered:
        if not item.include_in_subagents:
            continue
        if exclude_name is not None and item.name == exclude_name:
            continue
        raw_child_model: Model | str = (
            default_model if isinstance(default_model, Model) else (item.model or default_model)
        )
        child_model = (
            resolve(raw_child_model) if isinstance(raw_child_model, str) else raw_child_model
        )
        child_caps = _build_subagent_capabilities(settings, item)
        child_agent: Agent[None, str] = Agent.from_spec(
            item.spec,
            model=child_model,
            name=item.name,
            capabilities=child_caps,
            defer_model_check=True,
        )
        description = item.description or f"Specialist subagent '{item.name}'."
        delegates.append(
            SubAgent(
                child_agent,
                name=item.name,
                description=description,
                read_only=item.read_only,
            )
        )
    if len(delegates) == 0:
        return None
    names = ", ".join(item.name for item in delegates if item.name is not None)
    return SubAgents(
        delegates,
        description=f"Delegate focused tasks to specialist subagents ({names}).",
        defer_loading=True,
        forward_usage=True,
        max_depth=DEFAULT_SUBAGENT_MAX_DEPTH,
    )
