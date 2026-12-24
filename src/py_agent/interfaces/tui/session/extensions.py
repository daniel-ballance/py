"""Bind TUI contributions to the active session and refresh them as a single set."""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from textual.screen import Screen

from py_agent.config import PySettings
from py_agent.config.providers import display_model_spec
from py_agent.interfaces.tui.chrome.banner import WelcomeBanner
from py_agent.interfaces.tui.chrome.panels import PluginPanels
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.input.slash_menu import (
    BUILTIN_SLASH_SPECS,
    collect_prompt_hooks,
    collect_status_items,
    collect_tool_renderers,
)
from py_agent.interfaces.tui.keys.hotkeys import format_hotkeys_reference
from py_agent.interfaces.tui.modals.busy_modal import BusySessionModal
from py_agent.interfaces.tui.prompts.approvals import ApprovalDialog
from py_agent.interfaces.tui.prompts.questions import QuestionDialog
from py_agent.interfaces.tui.transcript.widgets import StatusBar
from py_agent.plugins import ActivitySink, PluginRegistry, SlashCommand, TuiActivity, TuiExtension
from py_agent.plugins.builtin import resolve_registry
from py_agent.plugins.inventory import PluginInventory
from py_agent.plugins.registry import panel_specs
from py_agent.protocol import AgentRuntime
from py_agent.protocol.runtime import CachedSessionInfo

if TYPE_CHECKING:
    from py_agent.interfaces.tui.session.commands import SlashCommandRouter
    from py_agent.interfaces.tui.transcript.lifecycle import TuiSessionState
    from py_agent.interfaces.tui.transcript.stream import TranscriptStreamController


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
        runtime: AgentRuntime | None,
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
        self._sinks: tuple[ActivitySink, ...] = ()
        self.panels = PluginPanels(runtime, lambda: state.turn_state.session_id, refresh)
        stream.on_activity = self.panels.refresh_views

    def attach_runtime(self, runtime: AgentRuntime) -> None:
        """Bind the live runtime once deferred local startup finishes."""
        self._runtime = runtime
        self.panels.attach_runtime(runtime)

    def _prepare(self, candidate: PluginRegistry, settings: PySettings) -> None:
        """Check command ownership before swapping registries. Run TUI factories only once."""
        exts = candidate.tui_extensions(settings)
        runtime = self._runtime
        if runtime is not None and isinstance(runtime.catalog, CachedSessionInfo):
            panels = runtime.session_info(self._state.turn_state.session_id).panels
        else:
            panels = panel_specs(candidate)
        index_commands([*exts, self.panels.extension(panels)])
        self._prepared = candidate.inventory, exts

    def configure(self, plugins: PluginRegistry | None, settings: PySettings) -> None:
        if self._runtime is None:
            msg = "Cannot configure TUI extensions before runtime is attached."
            raise RuntimeError(msg)
        registry = resolve_registry(settings, plugins)
        registry.validate_reload = self._prepare
        prepared, self._prepared = self._prepared, None
        exts = (
            prepared[1]
            if prepared is not None and prepared[0] is registry.inventory
            else registry.tui_extensions(settings)
        )
        info = self._runtime.session_info(self._state.turn_state.session_id)
        exts.append(self.panels.extension(info.panels))
        self._commands.set_contributions(exts)
        self._commands.hotkeys = format_hotkeys_reference(settings.keybindings)
        app = self.panels.app
        app.query_one(Composer).keybindings = settings.keybindings
        for banner in app.query(WelcomeBanner):
            banner.keybindings = settings.keybindings
            banner.refresh_keys()
        self._commands.skills_enabled = info.skills_enabled
        if isinstance(self._runtime.catalog, CachedSessionInfo):
            self._commands.client_inventory = registry.inventory
        self.panels.configure(info.panels)
        self.contributions[:] = exts
        self._sinks = tuple(ext.activity for ext in exts if ext.activity is not None)
        self._stream.default_thinking_collapsed = settings.hide_thinking
        self._stream.set_tool_renderers(collect_tool_renderers(exts))
        self._state.prompt_hooks = collect_prompt_hooks(exts)

    def publish(self, screen: Screen) -> None:
        if not self._sinks or self._runtime is None:
            return
        st = self._state
        blocked = isinstance(screen, (QuestionDialog, ApprovalDialog, BusySessionModal))
        local = not isinstance(self._runtime.catalog, CachedSessionInfo)
        activity = TuiActivity(
            state="blocked" if blocked else "working" if st.turn_state.is_active else "idle",
            model=display_model_spec(st.active_choice.spec if st.active_choice else st.model),
            session_id=st.turn_state.session_id if local else None,
            session_model=display_model_spec(st.model),
            effort=st.reasoning_label,
        )
        for sink in self._sinks:
            sink.update(activity)

    async def close(self) -> None:
        sinks, self._sinks = self._sinks, ()
        for sink in sinks:
            await sink.close()

    def status_bar(self) -> StatusBar:
        """Footer fed by plugin badges, plugin footer status and plugin-run spend."""
        panels = self.panels
        return StatusBar((self.badges,), plugin_status=panels.footer, plugin_cost=panels.cost)

    def badges(self) -> str:
        items = (*collect_status_items(self.contributions), self.panels.badges)
        return "  ".join(text for item in items if (text := item().strip()))
