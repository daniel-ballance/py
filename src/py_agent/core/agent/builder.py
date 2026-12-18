"""Agent construction and capability composition for Py."""

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Caching, LocalWorkspace, Thinking
from pydantic_ai.models import Model
from pydantic_ai_harness import (
    CodeMode,
    FileSystem,
    RepoContext,
    Shell,
    Skills,
    StepPersistence,
)
from pydantic_ai_harness.step_persistence import StepStore

from py_agent.config import PySettings
from py_agent.plugins import PluginContext, PluginRegistry


def discover_skill_names(settings: PySettings) -> list[str]:
    """Scan configured skill directories and return deduplicated skill names."""
    names: list[str] = []
    seen: set[str] = set()
    for root in settings.resolved_skill_dirs:
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if entry.is_dir() and (entry / "SKILL.md").is_file() and entry.name not in seen:
                seen.add(entry.name)
                names.append(entry.name)
    return names


def build_capabilities(
    settings: PySettings,
    *,
    step_store: StepStore | None = None,
    plugins: PluginRegistry | None = None,
) -> list[AbstractCapability[None]]:
    """Compose Py's default Pydantic AI and Harness capability stack."""
    capabilities: list[AbstractCapability[None]] = [
        LocalWorkspace(settings.resolved_workspace),
        FileSystem(tools=settings.filesystem_tools),
        Shell(tools=settings.shell_tools, denied_commands=[]),
        RepoContext(),
        Skills(
            directories=settings.resolved_skill_dirs,
            missing_directories="skip",
            duplicate_names="keep_first",
        ),
        CodeMode(speculate=settings.speculative_tools),
        Caching(),
    ]
    if settings.reasoning_effort is not False:
        capabilities.append(Thinking(effort=settings.reasoning_effort))
    if step_store is not None:
        capabilities.append(StepPersistence(store=step_store, agent_name="py"))
    if plugins is not None:
        plugin_ctx = PluginContext(settings=settings)
        capabilities.extend(plugins.core_capabilities(plugin_ctx))
    return capabilities


def build_agent(
    settings: PySettings,
    *,
    model: Model | str | None = None,
    step_store: StepStore | None = None,
    plugins: PluginRegistry | None = None,
) -> Agent[None, str]:
    """Build the configured Pydantic AI coding agent."""
    selected_model = model if model is not None else settings.model
    capabilities = build_capabilities(
        settings,
        step_store=step_store,
        plugins=plugins,
    )
    return Agent(
        selected_model,
        name="py",
        instructions=settings.system_instructions,
        capabilities=capabilities,
    )
