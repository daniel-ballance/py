"""Observe the Code Mode selector and model request without guessing plugin tool names."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_harness import CodeMode, Skills
from pydantic_ai_harness.permissions import Permissions
lazy from pydantic_ai_harness.sub_agents import DelegationTasks

from py_agent.config import PySettings
from py_agent.plugins import PluginRegistry
from py_agent.plugins.contracts import AgentServices
from py_agent.plugins.specs import READ_ONLY_FILESYSTEM_TOOLS


class InteractiveCapability(WrapperCapability[None]):
    """Keep interactive tools callable directly, outside speculative Code Mode."""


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


def build_code_mode(
    settings: PySettings,
    registry: PluginRegistry,
    observer: ObserveTools,
    policies: Sequence[Permissions[None]],
    host: AgentServices,
) -> CodeMode[None]:
    """Configure CodeMode speculation, eager guard, and native capability exemptions."""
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


@dataclass
class ToolInventory:
    declared: list[str] = field(default_factory=list)
    nested: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    native: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def initial_inventory(
    capabilities: list[AbstractCapability[None]], settings: PySettings
) -> ToolInventory:
    """Preview the baseline until a concrete model request is available."""
    tools = ToolInventory(
        declared=["run_code"],
        nested=list(settings.filesystem_tools),
    )
    (tools.nested if settings.fold_shell_into_code_mode else tools.declared).extend(
        settings.shell_tools
    )
    if "read_file" not in settings.filesystem_tools:
        tools.nested.extend(("read_tool_result", "grep_tool_result"))
    tools.deferred = [cap.id for cap in capabilities if cap.defer_loading and cap.id is not None]
    if tools.deferred or any(isinstance(cap, Skills) for cap in capabilities):
        tools.declared.append("load_capability")
    return tools


@dataclass
class ObserveTools(AbstractCapability[None]):
    """Use the public Code Mode selector and deferred catalog for each request."""

    delegation: bool = False
    initial: ToolInventory = field(default_factory=ToolInventory)
    by_thread: dict[str, ToolInventory] = field(default_factory=dict)
    _pending: dict[str, set[str]] = field(default_factory=dict)

    def select(self, ctx: RunContext[None], tool_def: ToolDefinition) -> bool:
        """Keep approvals and external tools native, like the default CodeMode selector."""
        if tool_def.defer:
            return False
        if ctx.is_tool_available(tool_def):
            self._pending.setdefault(ctx.conversation_id or "", set()).add(tool_def.name)
        return True

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if self.delegation and DelegationTasks.child_id() is not None:
            self._pending.pop(ctx.conversation_id or "", None)
            return request_context
        params = request_context.model_request_parameters
        requested = params.native_tools
        if params.native_tools or params.deferred_capabilities:
            _, params = request_context.model.prepare_request(
                request_context.model_settings, params
            )
        key = ctx.conversation_id or ""
        nested = sorted(self._pending.pop(key, ()))
        native = [t.unique_id for t in params.native_tools]
        notes = list(self.initial.notes)
        for tool in requested:
            if (
                tool.restricting_settings
                and tool.unique_id not in native
                and tool.unique_id not in nested
            ):
                settings = ", ".join(sorted(tool.restricting_settings))
                notes.append(f"{tool.unique_id} unavailable with {settings} on this model.")
        self.by_thread[key] = ToolInventory(
            declared=[t.name for t in params.declared_function_tools],
            nested=nested,
            deferred=[entry.id for entry in params.deferred_capabilities if not entry.active],
            native=native,
            notes=notes,
        )
        return request_context
