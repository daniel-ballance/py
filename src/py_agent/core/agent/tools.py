"""Observe the Code Mode selector and model request without guessing plugin tool names."""

from dataclasses import dataclass, field

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_harness import Skills

from py_agent.config import PySettings


@dataclass
class ToolInventory:
    declared: list[str] = field(default_factory=list)
    nested: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    native: list[str] = field(default_factory=list)


def initial_inventory(
    capabilities: list[AbstractCapability[None]], settings: PySettings
) -> ToolInventory:
    """Preview the baseline until a concrete model request is available."""
    tools = ToolInventory(
        declared=["run_code"],
        nested=[*settings.filesystem_tools, "read_tool_result", "grep_tool_result"],
    )
    (tools.nested if settings.fold_shell_into_code_mode else tools.declared).extend(
        settings.shell_tools
    )
    tools.deferred = [cap.id for cap in capabilities if cap.defer_loading and cap.id is not None]
    if tools.deferred or any(isinstance(cap, Skills) for cap in capabilities):
        tools.declared.append("load_capability")
    return tools


@dataclass
class ObserveTools(AbstractCapability[None]):
    """Use the public Code Mode selector and deferred catalog for each request."""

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
        params = request_context.model_request_parameters
        if params.native_tools or params.deferred_capabilities:
            _, params = request_context.model.prepare_request(
                request_context.model_settings, params
            )
        key = ctx.conversation_id or ""
        self.by_thread[key] = ToolInventory(
            declared=[t.name for t in params.declared_function_tools],
            nested=sorted(self._pending.pop(key, ())),
            deferred=[entry.id for entry in params.deferred_capabilities if not entry.active],
            native=[t.unique_id for t in params.native_tools],
        )
        return request_context
