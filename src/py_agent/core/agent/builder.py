"""Agent construction, compaction, skills catalog, and capability composition for Py."""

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
    WrapUpAtLimits,
)
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.step_persistence import StepStore
from pydantic_ai_harness.work_log import InMemoryWorkLogStore
lazy from pydantic_ai_harness.sub_agents import SubAgents

from py_agent._shims.pydantic_ai_harness.code_mode_catalog import SlimReturnSchemas
from py_agent._shims.pydantic_ai_harness.sqlite_step_wal import SessionWalAnchor
from py_agent.config import PySettings
from py_agent.core.agent import diagnostics as agent_diagnostics
from py_agent.core.agent.activity import CodeModeActivityCapability
from py_agent.core.agent.answer_policy import AnswerPolicyCapability, redirect_capability_types
from py_agent.core.agent.context import build_background, context_capabilities
from py_agent.core.agent.lean import tool_result_capabilities
from py_agent.core.agent.ownership import ParentSteps, TurnOwnership
from py_agent.core.agent.providers import ProviderBindings
from py_agent.core.agent.reasoning import (
    clamp_reasoning_to_levels,
    label_to_reasoning_level,
    reasoning_level_to_label,
)
from py_agent.core.agent.tools import (
    InteractiveCapability,
    ObserveTools,
    build_code_mode,
    initial_inventory,
)
from py_agent.plugins import PluginRegistry
from py_agent.plugins.approvals import InteractiveApprovals
from py_agent.plugins.builtin import resolve_registry
from py_agent.plugins.builtin.background_compaction import BackgroundCompaction
from py_agent.plugins.builtin.recall import RecallPlugin
from py_agent.plugins.builtin.recall_store import Log
from py_agent.plugins.builtin.skills import skills_enabled
from py_agent.plugins.contracts import AgentServices, ReloadHandler
from py_agent.plugins.request_hooks import RequestHooks, request_hooks
from py_agent.plugins.session import SessionExtension
from py_agent.plugins.specs import resolve_agent_spec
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


@dataclass
class AgentBindings:
    providers: ProviderBindings
    tools: ObserveTools = field(default_factory=ObserveTools)
    diagnostics: agent_diagnostics.SessionDiagnosticsStore = field(
        default_factory=agent_diagnostics.SessionDiagnosticsStore
    )
    request_reload: ReloadHandler | None = None
    background: BackgroundCompaction | None = None
    request_hooks: tuple[RequestHooks, ...] = ()
    interactive_approvals: bool = False
    built_reasoning_label: str = "off"
    work_log: Log = field(default_factory=InMemoryWorkLogStore)
    recall_store: StepStore | None = None
    owners: TurnOwnership = field(default_factory=TurnOwnership)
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
        self.request_hooks = request_hooks(host.request_capabilities)
        if self.background is not None:
            self.background.request_hooks = self.request_hooks
        child_diag = agent_diagnostics.SessionDiagnosticsCapability(store=self.diagnostics)
        for cap in caps:
            if isinstance(cap, SubAgents):
                cap.shared_capabilities = [
                    *cap.shared_capabilities,
                    *self.request_hooks,
                    *host.child_capabilities,
                    child_diag,
                ]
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

    def discard_thread(self, thread_id: str) -> None:
        self.discard_compaction(thread_id)
        self.tools.by_thread.pop(thread_id, None)
        self.diagnostics.discard(thread_id)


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
    caps: list[AbstractCapability[None]] = [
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
    if len(settings.shell_tools) > 0:
        shell_cap: AbstractCapability[None] = SlimReturnSchemas(host_shell(settings))
        if settings.fold_shell_into_code_mode:
            shell_cap = FoldIntoCodeMode(shell_cap)
        caps.insert(2, shell_cap)
    return caps


def _persistence_cap(
    settings: PySettings,
    step_store: StepStore | None,
    active: AgentBindings,
) -> list[AbstractCapability[None]]:
    if step_store is None:
        return []
    return [
        ParentSteps(
            store=step_store,
            agent_name=settings.active_agent or "py",
            delegation=active.tools.delegation,
            capture_frontier=True,
            owners=active.owners,
        )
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
    plugin_caps.extend(_recall(registry, active.recall_store or step_store, active.work_log))
    policies = active.bind_capabilities(plugin_caps, host)
    observer = active.tools
    observer.delegation = "subagents" in registry.names
    code_mode = build_code_mode(settings, registry, observer, policies, host)
    capabilities = [
        *_base_capabilities(settings, registry, code_mode),
        *context_capabilities(step_store, active.background, active.sessions),
        Caching(),
    ]
    active.built_reasoning_label = clamp_reasoning_to_levels(
        active.providers.reasoning_levels(settings.model),
        reasoning_level_to_label(settings.reasoning_effort),
    )
    effort = label_to_reasoning_level(active.built_reasoning_label)
    if settings.reasoning_effort is not False and effort is not None and effort is not False:
        capabilities.append(Thinking(effort=effort, summary=True))
    capabilities.extend(_persistence_cap(settings, step_store, active))
    capabilities.extend(plugin_caps)
    capabilities.append(CodeModeActivityCapability(summaries=host.tool_summaries))
    if redirect_types:
        capabilities.append(AnswerPolicyCapability(tracked_types=redirect_types))
    diag = agent_diagnostics.SessionDiagnosticsCapability(store=active.diagnostics)
    capabilities.extend((*active.sessions, diag, observer))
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


__all__ = [
    "AgentBindings",
    "FoldIntoCodeMode",
    "InteractiveCapability",
    "ParentSteps",
    "build_agent",
    "build_capabilities",
]
