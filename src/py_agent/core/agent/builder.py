"""Agent construction, compaction, skills catalog, and capability composition for Py."""

import os
from dataclasses import InitVar, dataclass, field, replace

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    Caching,
    Thinking,
    WrapperCapability,
)
from pydantic_ai.capabilities.abstract import leaf_capabilities
from pydantic_ai.models import Model
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, AgentToolset, PreparedToolset
from pydantic_ai_harness import (
    FOLD_INTO_CODE_MODE,
    CodeMode,
    DetectLoops,
    LabelCrossModelHistory,
    RepoContext,
    ReportStaleFiles,
    StepPersistence,
    WrapUpAtLimits,
)
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.step_persistence import StepStore
from pydantic_ai_harness.work_log import InMemoryWorkLogStore
lazy from pydantic_ai_harness.sub_agents import DelegationTasks, SubAgents

from py_agent._shims.pydantic_ai_harness.code_mode_catalog import SlimReturnSchemas
from py_agent._shims.pydantic_ai_harness.sqlite_step_wal import SessionWalAnchor
from py_agent.config import PySettings
from py_agent.core.agent.activity import CodeModeActivityCapability
from py_agent.core.agent.answer_policy import AnswerPolicyCapability, redirect_capability_types
from py_agent.core.agent.context import build_background, context_capabilities
from py_agent.core.agent.lean import tool_result_capabilities
from py_agent.core.agent.preview import first_prompt
from py_agent.core.agent.providers import ProviderBindings
from py_agent.core.agent.reasoning import (
    clamp_reasoning_to_levels,
    label_to_reasoning_level,
    reasoning_level_to_label,
)
from py_agent.core.agent.tools import ObserveTools, initial_inventory
from py_agent.plugins import PluginRegistry
from py_agent.plugins.approvals import InteractiveApprovals
from py_agent.plugins.builtin import resolve_registry
from py_agent.plugins.builtin.background_compaction import BackgroundCompaction
from py_agent.plugins.builtin.recall import RecallPlugin
from py_agent.plugins.builtin.recall_store import Log
from py_agent.plugins.builtin.skills import skills_enabled
from py_agent.plugins.contracts import AgentServices, ReloadHandler
from py_agent.plugins.session import SessionExtension
from py_agent.plugins.specs import READ_ONLY_FILESYSTEM_TOOLS, resolve_agent_spec
from py_agent.plugins.workspace import host_file_system, host_shell, local_workspace


async def _mark_fold_into_code_mode(
    ctx: RunContext[None],
    tool_defs: list[ToolDefinition],
) -> list[ToolDefinition]:
    _ = ctx
    return [
        replace(td, metadata={**(td.metadata or {}), FOLD_INTO_CODE_MODE: True}) for td in tool_defs
    ]


@dataclass
class FoldIntoCodeMode(WrapperCapability[None]):
    """Wrap a capability so its tools carry `FOLD_INTO_CODE_MODE` and execute inside `run_code`."""

    def get_toolset(self) -> AgentToolset[None] | None:
        """Mark wrapped tools with `FOLD_INTO_CODE_MODE` while keeping lifecycle hooks intact."""
        inner = self.wrapped.get_toolset()
        if isinstance(inner, AbstractToolset):
            return PreparedToolset(inner, _mark_fold_into_code_mode)
        return inner


class InteractiveCapability(WrapperCapability[None]):
    """Keep interactive tools callable directly, outside speculative Code Mode."""


@dataclass(kw_only=True)
class ParentSteps(StepPersistence[None]):
    """Managed children have their own Harness history outside the session picker."""

    delegation: bool = False
    capture_frontier: bool = True

    async def before_run(self, ctx: RunContext[None]) -> None:
        self.metadata = {**self.metadata, "owner_pid": str(os.getpid())}
        await super().before_run(ctx)

    async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
        if self.delegation and DelegationTasks.child_id() is not None:
            return AbstractCapability()
        steps = await super().for_run(ctx)
        preview = first_prompt(ctx.messages[-1:])
        if isinstance(steps, ParentSteps) and preview is not None:
            key = "preview" if len(ctx.messages) == 1 else "latest_prompt"
            return replace(steps, metadata={**steps.metadata, key: preview})
        return steps


@dataclass
class AgentBindings:
    providers: ProviderBindings
    tools: ObserveTools = field(default_factory=ObserveTools)
    request_reload: ReloadHandler | None = None
    background: BackgroundCompaction | None = None
    interactive_approvals: bool = False
    built_reasoning_label: str = "off"
    work_log: Log = field(default_factory=InMemoryWorkLogStore)
    extensions: dict[str, SessionExtension] = field(default_factory=dict)
    session_database: InitVar[str | None] = None
    wal: SessionWalAnchor = field(init=False)

    def __post_init__(self, session_database: str | None) -> None:
        self.wal = SessionWalAnchor(session_database)

    @property
    def sessions(self) -> tuple[SessionExtension, ...]:
        return tuple(self.extensions.values())

    def configure(
        self, settings: PySettings, registry: PluginRegistry, model: Model | str
    ) -> AgentServices:
        """Bind plugin state once for this runtime and expose its provider services."""
        self.background = build_background(settings, registry)
        host = AgentServices(
            model,
            self.providers.resolve,
            self.request_reload,
            reasoning_levels=self.providers.reasoning_levels,
        )
        self.extensions = {}
        for plugin in registry.plugins:
            ctx = registry.context_for(plugin, settings, agent=host)
            if (extension := plugin.session_extension(ctx)) is not None:
                self.extensions[plugin.name] = extension
        return host

    def bind_capabilities(
        self, caps: list[AbstractCapability[None]], host: AgentServices
    ) -> list[Permissions[None]]:
        """Wire shared child policy and the optional approval channel once per composition."""
        for cap in caps:
            if host.child_capabilities and isinstance(cap, SubAgents):
                cap.shared_capabilities = [*cap.shared_capabilities, *host.child_capabilities]
        leaves = [leaf for cap in caps for leaf in leaf_capabilities(cap)]
        self.interactive_approvals = any(isinstance(leaf, InteractiveApprovals) for leaf in leaves)
        return [leaf for leaf in leaves if isinstance(leaf, Permissions)]

    async def close(self) -> None:
        await self.wal.aclose()
        for extension in self.sessions:
            await extension.close()
        if self.background is not None:
            await self.background.close()

    def discard_compaction(self, thread_id: str) -> None:
        if self.background is not None:
            self.background.discard(thread_id)


def _checked_read(policy: Permissions[None], tool: str) -> bool:
    for rule in (*policy.rules, *policy.managed_rules):
        if rule.verdict == "allow" or rule.command is not None:
            continue
        if (
            not isinstance(rule.tools, (list, tuple))
            or tool in rule.tools
            or "run_code" in rule.tools
        ):
            return True
    return False


def _restricted(policy: Permissions[None]) -> bool:
    return (
        policy.mode != "full"
        or policy.max_mode != "full"
        or bool(policy.protected_paths or policy.protected_commands)
        or any(rule.verdict != "allow" for rule in (*policy.rules, *policy.managed_rules))
    )


def _code_mode(
    settings: PySettings,
    registry: PluginRegistry,
    observer: ObserveTools,
    policies: list[Permissions[None]],
    host: AgentServices,
) -> CodeMode[None]:
    eager = any(p.eager_code_mode for p in registry.plugins)
    read_only = not settings.shell_tools and set(settings.filesystem_tools) <= set(
        READ_ONLY_FILESYSTEM_TOOLS
    )
    if eager and (read_only or any(_restricted(policy) for policy in policies)):
        host.tool_notes.append(
            "Eager execution disabled · requires unrestricted tool access (YOLO)."
        )
        eager = False
    speculative = tuple(
        tool
        for tool in settings.speculative_tools
        if tool in settings.filesystem_tools
        and tool in READ_ONLY_FILESYSTEM_TOOLS
        and not any(_checked_read(policy, tool) for policy in policies)
    )
    return CodeMode(
        speculate=speculative or None,
        eager=eager,
        tools=observer.select,
        native_capabilities=(
            InteractiveCapability,
            *(cls for p in registry.plugins for cls in p.native_capabilities),
        ),
    )


def _recall(
    registry: PluginRegistry, store: StepStore | None, log: Log
) -> list[AbstractCapability[None]]:
    plugin = next((item for item in registry.plugins if isinstance(item, RecallPlugin)), None)
    return plugin.build(store, log) if plugin is not None and store is not None else []


def _base_capabilities(
    settings: PySettings,
    registry: PluginRegistry,
    code_mode: CodeMode[None],
) -> list[AbstractCapability[None]]:
    skill_dirs = settings.skill_roots(registry.skill_dirs) if skills_enabled(registry) else ()
    return [
        local_workspace(settings, skill_dirs=skill_dirs),
        SlimReturnSchemas(host_file_system(settings.filesystem_tools)),
        RepoContext(extra_sources=settings.resolved_global_context_files),
        code_mode,
        *tool_result_capabilities(settings),
        DetectLoops(),
        WrapUpAtLimits(),
        ReportStaleFiles(),
        LabelCrossModelHistory(),
    ]


def build_capabilities(
    settings: PySettings,
    *,
    model: Model | str | None = None,
    step_store: StepStore | None = None,
    plugins: PluginRegistry | None = None,
    bindings: AgentBindings | None = None,
) -> list[AbstractCapability[None]]:
    """Compose Py's default Pydantic AI and Harness capability stack."""
    registry = resolve_registry(settings, plugins)
    selected_model = model if model is not None else settings.model
    active = bindings or AgentBindings(ProviderBindings(settings, registry))
    host = active.configure(settings, registry, selected_model)
    plugin_caps = registry.agent_capabilities(settings, agent=host)
    redirect_types = redirect_capability_types(plugin_caps)
    plugin_caps.extend(_recall(registry, step_store, active.work_log))
    policies = active.bind_capabilities(plugin_caps, host)
    observer = active.tools
    observer.delegation = "subagents" in registry.names
    capabilities = [
        *_base_capabilities(
            settings, registry, _code_mode(settings, registry, observer, policies, host)
        ),
        *context_capabilities(step_store, active.background, active.sessions),
        Caching(),
    ]
    if len(settings.shell_tools) > 0:
        shell_cap: AbstractCapability[None] = SlimReturnSchemas(host_shell(settings))
        if settings.fold_shell_into_code_mode:
            shell_cap = FoldIntoCodeMode(shell_cap)
        capabilities.insert(2, shell_cap)
    active.built_reasoning_label = clamp_reasoning_to_levels(
        active.providers.reasoning_levels(settings.model),
        reasoning_level_to_label(settings.reasoning_effort),
    )
    effort = label_to_reasoning_level(active.built_reasoning_label)
    if settings.reasoning_effort is not False and effort is not None and effort is not False:
        capabilities.append(Thinking(effort=effort, summary=True))
    if step_store is not None:
        agent_name = settings.active_agent or "py"
        capabilities.append(
            ParentSteps(store=step_store, agent_name=agent_name, delegation=observer.delegation)
        )
    capabilities.extend(plugin_caps)
    capabilities.append(CodeModeActivityCapability(summaries=host.tool_summaries))
    if redirect_types:
        capabilities.append(AnswerPolicyCapability(tracked_types=redirect_types))
    capabilities.extend(active.sessions)
    capabilities.append(observer)
    observer.initial = initial_inventory(capabilities, settings)
    observer.initial.notes = host.tool_notes
    return capabilities


def build_agent(
    settings: PySettings,
    *,
    model: Model | str | None = None,
    step_store: StepStore | None = None,
    plugins: PluginRegistry | None = None,
    bindings: AgentBindings | None = None,
) -> Agent[None, str]:
    """Build the configured Pydantic AI coding agent (or YAML AgentSpec profile)."""
    raw_model = model if model is not None else settings.model
    registry = resolve_registry(settings, plugins)
    active = bindings or AgentBindings(ProviderBindings(settings, registry))
    selected_model = active.providers.resolve(raw_model)
    capabilities = build_capabilities(
        settings,
        model=selected_model,
        step_store=step_store,
        plugins=registry,
        bindings=active,
    )
    if settings.active_agent is not None:
        discovered = resolve_agent_spec(
            settings, settings.active_agent, extra_dirs=registry.agent_dirs
        )
        return Agent.from_spec(
            discovered.spec,
            model=selected_model,
            name=discovered.name,
            instructions=settings.system_instructions,
            capabilities=capabilities,
            defer_model_check=True,
        )
    return Agent(
        selected_model,
        name="py",
        instructions=settings.system_instructions,
        capabilities=capabilities,
    )
