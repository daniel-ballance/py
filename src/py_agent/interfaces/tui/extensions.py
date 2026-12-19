"""Bind TUI contributions to the active session and refresh them as a single set."""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from py_agent.config import PySettings
from py_agent.interfaces.tui.panels import PluginPanels
from py_agent.interfaces.tui.slash_menu import (
    BUILTIN_SLASH_SPECS,
    collect_prompt_hooks,
    collect_status_items,
    collect_tool_renderers,
    resolve_tui_contributions,
)
from py_agent.plugins import PluginRegistry, SlashCommand, TuiExtension
from py_agent.plugins.builtin import builtin_registry
from py_agent.plugins.inventory import PluginInventory
from py_agent.protocol import AgentRuntime
from py_agent.protocol.runtime import CachedSessionInfo

if TYPE_CHECKING:
    from py_agent.interfaces.tui.commands import SlashCommandRouter
    from py_agent.interfaces.tui.lifecycle import TuiSessionState
    from py_agent.interfaces.tui.stream import TranscriptStreamController


def index_commands(contributions: Sequence[TuiExtension]) -> dict[str, SlashCommand]:
    reserved = {spec.command.lstrip("/") for spec in BUILTIN_SLASH_SPECS} | {
        "skill",
        "exit",
        "scoped-model",
    }
    commands: dict[str, SlashCommand] = {}
    for contribution in contributions:
        for command in contribution.commands:
            key = command.name.lstrip("/").lower()
            if not key or key in reserved or key in commands or key.startswith("skill:"):
                msg = f"Duplicate or reserved slash command: /{key}"
                raise ValueError(msg)
            commands[key] = command
    return commands


class TuiExtensions:
    def __init__(
        self,
        runtime: AgentRuntime,
        state: TuiSessionState,
        stream: TranscriptStreamController,
        commands: SlashCommandRouter,
        refresh: Callable[[], None],
    ) -> None:
        self._prepared: tuple[PluginInventory, list[TuiExtension]] | None = None
        self._runtime = runtime
        self._state = state
        self._stream = stream
        self._commands = commands
        self.contributions: list[TuiExtension] = []
        self.panels = PluginPanels(runtime, lambda: state.turn_state.session_id, refresh)
        stream.on_activity = self.panels.refresh_views

    def _prepare(self, candidate: PluginRegistry, settings: PySettings) -> None:
        """Check command ownership before swapping registries. Run TUI factories only once."""
        exts = resolve_tui_contributions(candidate, settings)
        if isinstance(self._runtime.catalog, CachedSessionInfo):
            panels = self._runtime.session_info(self._state.turn_state.session_id).panels
        else:
            panels = {p.name: p.panel for p in candidate.plugins if p.panel is not None}
        index_commands([*exts, self.panels.extension(panels)])
        self._prepared = candidate.inventory, exts

    def configure(self, plugins: PluginRegistry | None, settings: PySettings) -> None:
        registry = plugins if plugins is not None else builtin_registry(settings)
        registry.validate_reload = self._prepare
        prepared, self._prepared = self._prepared, None
        exts = (
            prepared[1]
            if prepared is not None and prepared[0] is registry.inventory
            else resolve_tui_contributions(registry, settings)
        )
        info = self._runtime.session_info(self._state.turn_state.session_id)
        exts.append(self.panels.extension(info.panels))
        self._commands.set_contributions(exts)
        self._commands.skills_enabled = info.skills_enabled
        if isinstance(self._runtime.catalog, CachedSessionInfo):
            self._commands.client_inventory = registry.inventory
        self.panels.configure(info.panels)
        self.contributions[:] = exts
        self._stream.default_thinking_collapsed = settings.hide_thinking
        self._stream.set_tool_renderers(collect_tool_renderers(exts))
        self._state.prompt_hooks = collect_prompt_hooks(exts)

    def badges(self) -> str:
        items = (*collect_status_items(self.contributions), self.panels.badges)
        return "  ".join(text for item in items if (text := item().strip()))
