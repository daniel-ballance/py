"""Managed self-delegation and optional YAML specialists."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal, TypedDict, Unpack

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
lazy from pydantic_ai import Agent, ModelSettings
lazy from pydantic_ai.capabilities import AbstractCapability, Caching, Thinking
lazy from pydantic_ai.models import Model
lazy from pydantic_ai_harness import RepoContext, Shell
lazy from pydantic_ai_harness.sub_agents import ModelOption, SubAgent, SubAgents, TaskControl

from py_agent.config import PySettings, ReasoningEffort
from py_agent.plugins.contracts import (
    CoreCapability,
    PluginContext,
    PyPlugin,
    ToolRenderer,
    TuiExtension,
)
from py_agent.plugins.workspace import host_file_system, local_workspace
from py_agent.protocol import PanelSpec, PanelView
lazy from py_agent.plugins.builtin.delegation import ChildRun, DelegationSession
lazy from py_agent.plugins.builtin.subagent_view import task_panel
lazy from py_agent.plugins.specs import (
    DEFAULT_SUBAGENT_MAX_DEPTH,
    READ_ONLY_FILESYSTEM_TOOLS,
    DiscoveredAgentSpec,
    discover_agent_specs,
)

type Name = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\r\n]+$")
]
type Levels = Callable[[str], tuple[str, ...]]


class ModelChoice(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model: Annotated[str, StringConstraints(pattern=r"^[^\s:]+:\S+$")]
    reasoning_effort: Literal["off", "minimal", "low", "medium", "high", "xhigh", "max", False]
    description: str = ""

    def option(self, resolve: Callable[[str], Model | str], levels: Levels | None) -> ModelOption:
        effort: ReasoningEffort = False if self.reasoning_effort == "off" else self.reasoning_effort
        label = "off" if effort is False else str(effort)
        if levels is not None:
            supported = levels(self.model)
            if label not in (supported or ("off",)):
                choices = ", ".join(supported) or "off"
                msg = f"{self.model} does not support {label} reasoning. Choose {choices}."
                raise ValueError(msg)
        selected = resolve(self.model)
        hint = f"{label} reasoning"
        if selected != self.model:
            hint = f"{self.model} · {hint}"
        if self.description:
            hint += f" · {self.description}"
        return ModelOption(
            selected,
            description=hint,
            settings=ModelSettings(thinking=effort, thinking_summary=effort is not False),
        )


class SubagentOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    models: dict[Name, ModelChoice] = Field(default_factory=dict)
    max_running_tasks: int = Field(default=4, gt=0)


def _delegate_header(_name: str, args: Mapping[str, object]) -> str | None:
    agent = args.get("agent_name")
    if not isinstance(agent, str):
        return None
    label = f"subagent {agent}"
    if isinstance(option := args.get("model"), str):
        label += f" · {option}"
    if args.get("background") is True:
        label += " · background"
    task = " ".join(str(args.get("task", "")).split())
    return label + (f"  {task[:120]}" if task else "")


class SubagentsPlugin(PyPlugin):
    name = "subagents"
    description = "Delegate to a fresh Py context or a YAML specialist."
    panel = PanelSpec(
        command="subagents",
        description="List tasks, inspect /subagents <id> or stop /subagents cancel <id>.",
        events="sub_agents.",
        live_commands=True,
    )

    @property
    def native_capabilities(self) -> tuple[type[CoreCapability], ...]:
        return (SubAgents,)

    def agent_capability(self, ctx: PluginContext) -> CoreCapability | None:
        if ctx.agent is None:
            return None
        return build_subagents_capability(
            ctx.settings,
            resolve=ctx.agent.resolve,
            exclude_name=ctx.settings.active_agent,
            extra_dirs=ctx.agent_dirs,
            options=SubagentOptions.model_validate(dict(ctx.config)),
            levels=ctx.agent.reasoning_levels,
        )

    def session_extension(self, ctx: PluginContext) -> DelegationSession | None:
        if not ctx.settings.enable_subagents:
            return None
        db = ctx.settings.resolved_session_db
        return DelegationSession(directory=db.with_name(db.name + ".subagents"))

    async def session_panel(self, ctx: PluginContext, thread_id: str, argument: str) -> PanelView:
        if not isinstance(ctx.session, DelegationSession):
            return PanelView(notice="Subagents disabled.")
        return await task_panel(await ctx.session.tasks(), thread_id, argument, ctx.session.costs)

    def tui_extension(self, ctx: PluginContext) -> TuiExtension:
        _ = ctx
        return TuiExtension(
            tool_renderers=[ToolRenderer("delegate_task", _delegate_header, compact=True)]
        )


def _build_subagent_capabilities(
    settings: PySettings,
    discovered: DiscoveredAgentSpec,
) -> list[AbstractCapability[None]]:
    fs_tools = READ_ONLY_FILESYSTEM_TOOLS if discovered.read_only else settings.filesystem_tools
    caps: list[AbstractCapability[None]] = [
        local_workspace(settings),
        host_file_system(fs_tools),
        RepoContext(extra_sources=settings.resolved_global_context_files),
        Caching(),
    ]
    if not discovered.read_only and len(settings.shell_tools) > 0:
        caps.append(Shell(tools=settings.shell_tools, denied_commands=[]))
    effort = discovered.reasoning_effort
    if effort is not None:
        caps.append(Thinking(effort=effort, summary=effort is not False))
    return caps


class _Menu(TypedDict, total=False):
    options: SubagentOptions
    levels: Levels | None


def build_subagents_capability(
    settings: PySettings,
    *,
    default_model: Model | str | None = None,
    resolve: Callable[[str], Model | str],
    exclude_name: str | None = None,
    extra_dirs: Sequence[Path] = (),
    **menu: Unpack[_Menu],
) -> SubAgents[None] | None:
    """Leave the model unset for Harness to inherit the live parent, including overrides."""
    if not settings.enable_subagents:
        return None
    levels = menu.get("levels")
    config = menu.get("options") or SubagentOptions.model_validate(
        settings.plugins.get("subagents", {})
    )
    delegates: list[SubAgent[None]] = []
    inherit = {"self"}
    for item in discover_agent_specs(settings, extra_dirs=extra_dirs):
        if not item.include_in_subagents or item.name == exclude_name:
            continue
        if item.reasoning_effort is None and "thinking" not in (item.spec.model_settings or {}):
            inherit.add(item.name)
        child_agent: Agent[None, str] = Agent.from_spec(
            item.spec,
            model=resolve(item.model) if item.model is not None else default_model,
            name=item.name,
            capabilities=_build_subagent_capabilities(settings, item),
            defer_model_check=True,
        )
        delegates.append(
            SubAgent(
                child_agent,
                name=item.name,
                description=item.description or f"Specialist subagent '{item.name}'.",
                read_only=item.read_only,
            )
        )
    names = ", ".join(["self", *(item.name for item in delegates if item.name is not None)])
    return SubAgents(
        agents=delegates,
        include_self=True,
        description=f"Delegate to {names}. Manage background tasks and follow-ups.",
        defer_loading=True,
        forward_usage=True,
        max_depth=DEFAULT_SUBAGENT_MAX_DEPTH,
        task_control=TaskControl(max_running_tasks=config.max_running_tasks),
        models={key: choice.option(resolve, levels) for key, choice in config.models.items()},
        shared_capabilities=[ChildRun(inherit=frozenset(inherit))],
    )
