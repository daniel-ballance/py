"""Agent construction, compaction, skills catalog, and capability composition for Py."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import (
    MCP,
    AbstractCapability,
    Caching,
    LocalWorkspace,
    Thinking,
    WrapperCapability,
)
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, AgentToolset, PreparedToolset
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness import (
    FOLD_INTO_CODE_MODE,
    ClampOversizedMessages,
    ClearToolResults,
    CodeMode,
    DeduplicateFileReads,
    FileSystem,
    RepoContext,
    ReportContextUsage,
    Shell,
    Skills,
    StepPersistence,
    SummarizingCompaction,
    TieredCompaction,
)
from pydantic_ai_harness.skills import SkillCatalog
from pydantic_ai_harness.step_persistence import StepStore
from pydantic_ai_harness.sub_agents import SubAgents

from py_agent.config import PySettings
from py_agent.core.agent.activity import CodeModeActivityCapability
from py_agent.core.agent.specs import build_subagents_capability, resolve_agent_spec
from py_agent.plugins import PluginRegistry
from py_agent.providers import resolve_model

DEFAULT_COMPACTION_TARGET_FRACTION = 0.8
DEFAULT_MAX_PART_TOKENS = 50_000
DEFAULT_KEEP_TOOL_PAIRS = 3
DEFAULT_SUMMARY_KEEP_MESSAGES = 16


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


def _read_file_key(call: ToolCallPart) -> str | None:
    if call.tool_name != "read_file":
        return None
    raw_path = call.args_as_dict().get("path")
    return raw_path if isinstance(raw_path, str) else None


def _merge_dirs(base: Sequence[Path], extra: Sequence[Path]) -> tuple[Path, ...]:
    ordered: list[Path] = []
    seen: set[Path] = set()
    for raw in (*base, *extra):
        resolved = raw.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            ordered.append(resolved)
    return tuple(ordered)


def build_skills_capability(
    settings: PySettings,
    *,
    extra_dirs: Sequence[Path] = (),
) -> Skills:
    """Create the configured Harness Skills capability for Py's skill directories."""
    return Skills(
        directories=_merge_dirs(settings.resolved_skill_dirs, extra_dirs),
        missing_directories="skip",
        duplicate_names="keep_first",
    )


async def load_skill_catalog(
    settings: PySettings,
    *,
    extra_dirs: Sequence[Path] = (),
) -> SkillCatalog:
    """Load the SkillCatalog from the resolved workspace and skill directories."""
    skills = build_skills_capability(settings, extra_dirs=extra_dirs)
    backend = LocalWorkspaceBackend(settings.resolved_workspace)
    return await skills.load(backend)


def discover_skill_names(
    settings: PySettings,
    *,
    extra_dirs: Sequence[Path] = (),
) -> list[str]:
    """Scan configured skill directories and return deduplicated skill names."""
    names: list[str] = []
    seen: set[str] = set()
    for root in _merge_dirs(settings.resolved_skill_dirs, extra_dirs):
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if entry.is_dir() and (entry / "SKILL.md").is_file() and entry.name not in seen:
                seen.add(entry.name)
                names.append(entry.name)
    return names


def build_compaction_capability() -> TieredCompaction[None]:
    """Build Py's tiered context compaction stack ordered cheap to expensive."""
    return TieredCompaction(
        tiers=[
            ClampOversizedMessages(max_part_tokens=DEFAULT_MAX_PART_TOKENS),
            DeduplicateFileReads(file_key=_read_file_key),
            ClearToolResults(keep_pairs=DEFAULT_KEEP_TOOL_PAIRS),
            SummarizingCompaction(keep_messages=DEFAULT_SUMMARY_KEEP_MESSAGES),
        ],
        target_fraction=DEFAULT_COMPACTION_TARGET_FRACTION,
    )


def build_mcp_capabilities(settings: PySettings) -> list[AbstractCapability[None]]:
    """Build configured MCP capabilities from PySettings.mcp_servers."""
    mcp_caps: list[AbstractCapability[None]] = []
    for name, cfg in sorted(settings.mcp_servers.items()):
        prefix = cfg.tool_prefix if cfg.tool_prefix is not None else name
        mcp_caps.append(
            MCP(
                url=cfg.url,
                id=f"mcp_{name}",
                headers=cfg.headers if len(cfg.headers) > 0 else None,
                allowed_tools=cfg.allowed_tools,
                tool_prefix=prefix,
                defer_loading=cfg.defer_loading,
                native=cfg.native,
                local=cfg.local,
            )
        )
    return mcp_caps


def build_capabilities(
    settings: PySettings,
    *,
    model: Model | str | None = None,
    step_store: StepStore | None = None,
    plugins: PluginRegistry | None = None,
    extra_capabilities: Sequence[AbstractCapability[None]] = (),
) -> list[AbstractCapability[None]]:
    """Compose Py's default Pydantic AI and Harness capability stack."""
    plugin_skill_dirs = plugins.skill_dirs if plugins is not None else ()
    plugin_agent_dirs = plugins.agent_dirs if plugins is not None else ()
    capabilities: list[AbstractCapability[None]] = [
        LocalWorkspace(settings.resolved_workspace),
        FileSystem(tools=settings.filesystem_tools),
        RepoContext(extra_sources=settings.resolved_global_context_files),
        build_skills_capability(settings, extra_dirs=plugin_skill_dirs),
        CodeMode(speculate=settings.speculative_tools, native_capabilities=(SubAgents,)),
        CodeModeActivityCapability(),
        build_compaction_capability(),
        ReportContextUsage(),
        Caching(),
        *build_mcp_capabilities(settings),
    ]
    if len(settings.shell_tools) > 0:
        shell_cap: AbstractCapability[None] = Shell(tools=settings.shell_tools, denied_commands=[])
        if settings.fold_shell_into_code_mode:
            shell_cap = FoldIntoCodeMode(shell_cap)
        capabilities.insert(2, shell_cap)
    selected_model = model if model is not None else settings.model
    subagents = build_subagents_capability(
        settings,
        default_model=selected_model,
        exclude_name=settings.active_agent,
        extra_dirs=plugin_agent_dirs,
    )
    if subagents is not None:
        capabilities.append(subagents)
    if settings.reasoning_effort is not False:
        capabilities.append(Thinking(effort=settings.reasoning_effort, summary=True))
    if step_store is not None:
        agent_name = settings.active_agent or "py"
        capabilities.append(StepPersistence(store=step_store, agent_name=agent_name))
    if plugins is not None:
        capabilities.extend(plugins.agent_capabilities(settings))
    capabilities.extend(extra_capabilities)
    return capabilities


def build_agent(
    settings: PySettings,
    *,
    model: Model | str | None = None,
    step_store: StepStore | None = None,
    plugins: PluginRegistry | None = None,
    extra_capabilities: Sequence[AbstractCapability[None]] = (),
) -> Agent[None, str]:
    """Build the configured Pydantic AI coding agent (or YAML AgentSpec profile)."""
    raw_model = model if model is not None else settings.model
    selected_model = resolve_model(raw_model, py_settings=settings)
    capabilities = build_capabilities(
        settings,
        model=selected_model,
        step_store=step_store,
        plugins=plugins,
        extra_capabilities=extra_capabilities,
    )
    if settings.active_agent is not None:
        discovered = resolve_agent_spec(settings, settings.active_agent)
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
