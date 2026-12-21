"""Wire-safe session status and diagnostics snapshot assembly."""

from collections.abc import Mapping
from dataclasses import dataclass

from py_agent.config import PySettings
from py_agent.core.agent import discover_agent_specs
from py_agent.core.agent.builder import AgentBindings
from py_agent.core.agent.diagnostics import SessionDiagnosticsStore
from py_agent.plugins import PluginRegistry
from py_agent.plugins.builtin.skills import SkillIndex
from py_agent.plugins.registry import panel_specs
from py_agent.protocol import CacheDrop, CacheStats, SessionInfo, WorkDiagnostics


def protocol_diagnostics(
    store: SessionDiagnosticsStore, thread_id: str
) -> tuple[WorkDiagnostics, ...]:
    """Convert internal diagnostic snapshots into wire-safe protocol models."""
    return tuple(
        WorkDiagnostics(
            scope=row.scope,
            cache=tuple(
                CacheStats(
                    model=item.model,
                    reused_tokens=item.reused_tokens,
                    last_drop=(
                        CacheDrop(
                            reason=item.last_drop.reason,
                            previous_tokens=item.last_drop.previous_tokens,
                            reused_tokens=item.last_drop.reused_tokens,
                        )
                        if item.last_drop is not None
                        else None
                    ),
                )
                for item in row.cache
            ),
            claimed=row.claimed,
            ready_at_claim=row.ready_at_claim,
            misses=row.misses,
            evictions=row.evictions,
        )
        for row in store.snapshot(thread_id)
    )


@dataclass(frozen=True, slots=True)
class SessionInfoInputs:
    """Runtime collaborators queried when assembling a SessionInfo snapshot."""

    settings: PySettings
    plugins: PluginRegistry
    bindings: AgentBindings
    diagnostics: SessionDiagnosticsStore
    skills: SkillIndex
    session_db: str | None
    observed_models: Mapping[str, str]
    thread_labels: Mapping[str, str]
    session_cost_usd: float | None


def build_session_info(thread_id: str, inputs: SessionInfoInputs) -> SessionInfo:
    """Assemble read-only runtime status and diagnostics for interface chrome."""
    specs = discover_agent_specs(inputs.settings, extra_dirs=inputs.plugins.agent_dirs)
    tools = inputs.bindings.tools.by_thread.get(thread_id, inputs.bindings.tools.initial)
    bg = inputs.bindings.background
    levels = list(inputs.bindings.providers.reasoning_levels(inputs.settings.model))
    return SessionInfo(
        background_compaction=bg.stats(thread_id) if bg is not None else None,
        diagnostics=protocol_diagnostics(inputs.diagnostics, thread_id),
        thread_id=thread_id,
        model=inputs.settings.model,
        workspace=str(inputs.settings.resolved_workspace),
        session_db=inputs.session_db,
        skills_count=len(inputs.skills.names),
        skills_enabled=inputs.skills.enabled,
        tool_model=inputs.observed_models.get(thread_id),
        tool_names=tools.declared,
        nested_tool_names=tools.nested,
        deferred_capabilities=tools.deferred,
        native_tool_names=tools.native,
        tool_notes=tools.notes,
        plugin_inventory=inputs.plugins.inventory.rows,
        reasoning_effort=inputs.bindings.built_reasoning_label,
        reasoning_levels=levels,
        agent_name=inputs.settings.active_agent or "py",
        available_agents=[spec.name for spec in specs],
        session_label=inputs.thread_labels.get(thread_id),
        session_cost_usd=inputs.session_cost_usd,
        panels=panel_specs(inputs.plugins),
    )
