"""Declarative YAML agent spec discovery and Harness SubAgents capability wiring."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError
from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import AbstractCapability, Caching, LocalWorkspace, Thinking
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai_harness import FileSystem, RepoContext, Shell
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents

from py_agent.config import PySettings, ReasoningEffort
from py_agent.providers import resolve_model

READ_ONLY_FILESYSTEM_TOOLS: tuple[str, ...] = ("read_file", "list_files", "grep")
DEFAULT_SUBAGENT_MAX_DEPTH = 2
_REASONING_VALUES: dict[str, ReasoningEffort] = {
    "off": False,
    "false": False,
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}


@dataclass(frozen=True, slots=True)
class DiscoveredAgentSpec:
    """Validated declarative YAML agent spec discovered from `.py/agents` or global config."""

    name: str
    description: str
    path: Path
    spec: AgentSpec
    model: str | None = None
    reasoning_effort: ReasoningEffort | None = None
    read_only: bool = False
    include_in_subagents: bool = True


def _parse_metadata_reasoning(raw: object) -> ReasoningEffort | None:
    if isinstance(raw, bool):
        return False if not raw else "low"
    if isinstance(raw, str):
        return _REASONING_VALUES.get(raw.strip().lower())
    return None


def _spec_model_str(spec: AgentSpec) -> str | None:
    if isinstance(spec.model, str) and len(spec.model.strip()) > 0:
        return spec.model.strip()
    return None


def _spec_instructions_str(spec: AgentSpec) -> str | None:
    if isinstance(spec.instructions, str) and len(spec.instructions.strip()) > 0:
        return spec.instructions.strip()
    return None


def load_agent_spec_file(path: Path) -> DiscoveredAgentSpec:
    """Load and validate a single YAML or JSON agent specification via Pydantic AI AgentSpec."""
    try:
        spec = AgentSpec.from_file(path)
    except (OSError, ValueError, ValidationError, UserError) as exc:
        msg = f"Invalid agent spec '{path.name}': {exc}"
        raise ValueError(msg) from exc

    name = spec.name.strip() if isinstance(spec.name, str) and len(spec.name.strip()) > 0 else ""
    resolved_name = name if len(name) > 0 else path.stem
    raw_desc = spec.description
    description = raw_desc.strip() if isinstance(raw_desc, str) else ""
    metadata = spec.metadata if isinstance(spec.metadata, dict) else {}
    reasoning = _parse_metadata_reasoning(metadata.get("reasoning_effort"))
    read_only = bool(metadata.get("read_only", False))
    include_subagent = bool(metadata.get("subagent", True))
    return DiscoveredAgentSpec(
        name=resolved_name,
        description=description,
        path=path.resolve(),
        spec=spec,
        model=_spec_model_str(spec),
        reasoning_effort=reasoning,
        read_only=read_only,
        include_in_subagents=include_subagent,
    )


def discover_agent_specs(
    settings: PySettings,
    *,
    extra_dirs: Sequence[Path] = (),
) -> list[DiscoveredAgentSpec]:
    """Scan configured and plugin agent directories in precedence order, deduplicating by name."""
    discovered: list[DiscoveredAgentSpec] = []
    seen: set[str] = set()
    roots = (*settings.resolved_agent_dirs, *(d.expanduser().resolve() for d in extra_dirs))
    for root in dict.fromkeys(roots):
        if not root.is_dir():
            continue
        candidates = sorted(
            entry
            for entry in root.iterdir()
            if entry.is_file() and entry.suffix.lower() in {".yaml", ".yml"}
        )
        for path in candidates:
            item = load_agent_spec_file(path)
            if item.name not in seen:
                seen.add(item.name)
                discovered.append(item)
    return discovered


def resolve_agent_spec(
    settings: PySettings,
    name: str,
    *,
    extra_dirs: Sequence[Path] = (),
) -> DiscoveredAgentSpec:
    """Resolve a named YAML agent spec or raise a clear ValueError listing available agents."""
    target = name.strip()
    specs = discover_agent_specs(settings, extra_dirs=extra_dirs)
    for item in specs:
        if item.name == target:
            return item
    available = ", ".join(item.name for item in specs) if len(specs) > 0 else "none"
    msg = f"Unknown agent '{target}'. Available YAML agents: {available}."
    raise ValueError(msg)


def apply_agent_spec_to_settings(
    settings: PySettings,
    discovered: DiscoveredAgentSpec,
) -> PySettings:
    """Return a copy of PySettings updated with overrides declared by a YAML agent spec."""
    updates: dict[str, object] = {"active_agent": discovered.name}
    if discovered.model is not None:
        updates["model"] = discovered.model
    if discovered.reasoning_effort is not None:
        updates["reasoning_effort"] = discovered.reasoning_effort
    instructions = _spec_instructions_str(discovered.spec)
    if instructions is not None:
        updates["system_instructions"] = instructions
    if discovered.read_only:
        updates["filesystem_tools"] = READ_ONLY_FILESYSTEM_TOOLS
        updates["shell_tools"] = ()
    return settings.model_copy(update=updates)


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
        child_model = resolve_model(raw_child_model, py_settings=settings)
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
