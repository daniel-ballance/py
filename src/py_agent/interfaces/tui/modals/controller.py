"""Modal screen openers, model cycling, and runtime reload controller for PyApp."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from textual.app import App
from textual.containers import VerticalScroll

from py_agent.config import PySettings, resolve_config_target, update_scoped_models
from py_agent.config.providers import display_model_spec
from py_agent.config.trust import project_resources
from py_agent.interfaces.tui.boot.startup import TuiStartupHydrator
from py_agent.interfaces.tui.boot.trust import manage_trust
from py_agent.interfaces.tui.chrome.chrome import model_display_name
from py_agent.interfaces.tui.chrome.plugin_view import reload_notice
from py_agent.interfaces.tui.input.slash_menu import SlashCommandMenu
from py_agent.interfaces.tui.keys.hotkeys import shortcut
from py_agent.interfaces.tui.modals.model_modal import (
    ModelPickerModal,
    ModelSelectionResult,
    ScopedModelsModal,
    ThinkingPickerModal,
    ThinkingSelectionResult,
    cycle_scoped_model,
)
from py_agent.interfaces.tui.modals.queue_modal import open_or_sync_queue
from py_agent.interfaces.tui.modals.session_modal import session_picker
from py_agent.interfaces.tui.modals.tree_modal import SessionTreeModal
from py_agent.interfaces.tui.session.actions import CommandCallbacks
from py_agent.interfaces.tui.session.ops import (
    build_reload_continuation_prompt,
    build_reload_failure_prompt,
    copy_text_to_clipboard,
    encode_restart_handoff,
)
from py_agent.interfaces.tui.session.picker_apply import (
    apply_model_selection,
    apply_thinking_selection,
)
from py_agent.interfaces.tui.session.selection import (
    clear_once,
    cycle_reasoning,
    levels_for_spec,
    session_choice,
)
from py_agent.interfaces.tui.session.turn_choice import BoundPrompt, SubmittedPrompt
from py_agent.interfaces.tui.transcript import thinking_view
from py_agent.interfaces.tui.transcript.lifecycle import (
    TranscriptScroll,
    TuiSessionState,
    scroll_transcript,
    toggle_all_tools,
)
from py_agent.interfaces.tui.transcript.stream import TranscriptStreamController
from py_agent.interfaces.tui.transcript.widgets import SessionStatsCard
from py_agent.plugins import TuiExtension
from py_agent.plugins.inventory import PluginInventory
from py_agent.protocol import AgentRuntime, ReloadRequest, ReloadSummary, switch_session


@dataclass(slots=True)
class ModalHost:
    """Host references required by TuiModalController."""

    app: App[str | None]
    runtime: AgentRuntime
    settings: PySettings
    state: TuiSessionState
    stream: TranscriptStreamController
    slash_menu: SlashCommandMenu
    contributions: Sequence[TuiExtension]
    append_notice: Callable[[str], None]
    append_error: Callable[[str], None]
    refresh_status: Callable[[], None]
    reset_session: Callable[[], None]
    on_session_selected: Callable[[str | None], None]
    start_turn: Callable[[SubmittedPrompt, str], Awaitable[None]]
    reload_extensions: Callable[[], Awaitable[PySettings]]
    client_inventory: Callable[[], PluginInventory | None]
    startup: TuiStartupHydrator


class TuiModalController:
    """Coordinates model/scoped/thinking/session pickers and in-process/restart reloads."""

    def __init__(self, host: ModalHost) -> None:
        self._host = host
        self._reload_error = ""

    def copy_last_response(self) -> None:
        """Copy the latest assistant message to the system clipboard."""
        text = self._host.stream.last_assistant_text
        if len(text.strip()) == 0:
            self._host.append_error("No assistant response to copy yet.")
            return
        copy_text_to_clipboard(self._host.app, text)
        self._host.append_notice(f"Copied last response ({len(text)} chars) to clipboard.")

    async def _start_new_session(self) -> None:
        h = self._host
        if h.state.turn_state.is_active:
            h.append_error("Wait for or cancel the active run first.")
            return
        session_id = await h.runtime.new_session()
        h.state.turn_state = switch_session(h.state.turn_state, session_id)
        h.state.session_label = None
        h.reset_session()
        await h.app.query_one("#transcript", VerticalScroll).remove_children()
        h.append_notice(f"Started new session: {h.state.turn_state.session_id}")
        h.refresh_status()

    def _dispatch_sync_shortcut(self, name: str, on_cancel: Callable[[], None]) -> bool:
        h = self._host
        if name == "cancel":
            on_cancel()
        elif name == "clear_once":
            if clear_once(h.state):
                h.refresh_status()
        elif name == "reasoning":
            ok, msg = cycle_reasoning(h.state)
            if not ok:
                h.append_error(msg)
            else:
                h.refresh_status()
        elif name == "toggle_tools":
            toggle_all_tools(h.app, h.state, h.stream)
        elif name == "toggle_thinking":
            thinking_view.toggle_all_thinking(h.app, h.state, h.stream, h.settings)
        else:
            return False
        return True

    async def dispatch_shortcut(self, name: str, *, on_cancel: Callable[[], None]) -> None:
        """Route a top-level TUI keyboard shortcut to the appropriate handler."""
        if self._dispatch_sync_shortcut(name, on_cancel):
            return
        if name == "model":
            await self.open_model_picker("")
        elif name == "cycle_model_next":
            await self.cycle_model(delta=1)
        elif name == "cycle_model_prev":
            await self.cycle_model(delta=-1)
        elif name == "new_session":
            await self._start_new_session()
        else:
            scroll_transcript(self._host.app.query_one("#transcript", TranscriptScroll), name)

    async def cycle_model(self, *, delta: int) -> None:
        """Cycle forward or backward through configured scoped models."""
        st = self._host.state
        if len(st.models_cache) == 0:
            st.models_cache = await self._host.startup.refresh_models()
        target = cycle_scoped_model(st.model, st.models_cache, st.scoped_models, delta=delta)
        if target is None:
            self._host.append_error("No models available to cycle.")
            return
        clear_once(st)
        st.select(target.spec, self._host.stream)
        self._host.append_notice(f"Switched model to: {display_model_spec(target.spec)}")
        self._host.refresh_status()

    async def open_model_picker(self, initial_query: str = "") -> None:
        """Open the fuzzy `/model` picker modal."""
        st = self._host.state
        modal = ModelPickerModal(
            st.models_cache or None,
            st.model,
            scoped_models=st.scoped_models,
            initial_query=initial_query,
            fast_mode=st.fast_mode,
        )
        await self._host.app.push_screen(modal, self.on_model_picked)
        modal.run_worker(self._host.startup.populate_picker(modal))

    def on_model_picked(self, result: ModelSelectionResult | None) -> None:
        if result is None:
            return
        h = self._host
        h.append_notice(apply_model_selection(h.state, h.stream, h.settings, result))
        h.refresh_status()

    async def open_scoped_models(self) -> None:
        """Open the `/scoped-models` multi-select cycle configurator."""
        st = self._host.state
        st.models_cache = await self._host.startup.refresh_models()
        self._host.app.push_screen(
            ScopedModelsModal(st.models_cache, st.scoped_models), self._on_scoped_saved
        )

    def _on_scoped_saved(self, selected: list[str] | None) -> None:
        if selected is None:
            return
        target = resolve_config_target(self._host.settings.resolved_workspace, global_scope=True)
        self._host.state.scoped_models = update_scoped_models(target, selected)
        count = len(self._host.state.scoped_models)
        self._host.append_notice(
            f"Saved {count} scoped model(s) in {target} ({shortcut('app.model.cycleForward')})."
        )

    def open_thinking_picker(self) -> None:
        """Open the `/thinking` effort picker for the pending once or active model."""
        st = self._host.state
        pending = st.pending_once
        if pending is not None:
            spec, current = pending.spec, pending.reasoning_label
            levels = levels_for_spec(st, spec)
            title: str | None = f"Once · {model_display_name(spec)}"
        else:
            spec, current, levels, title = st.model, st.reasoning_label, st.reasoning_levels, None
        if len(levels) == 0:
            self._host.append_error(f"Model '{spec}' does not support reasoning effort.")
            return
        modal = ThinkingPickerModal(levels, current, model=spec, title=title)
        self._host.app.push_screen(modal, self._on_thinking_picked)

    def _on_thinking_picked(self, result: ThinkingSelectionResult | None) -> None:
        if result is None:
            return
        h = self._host
        h.append_notice(apply_thinking_selection(h.state, h.settings, result))
        h.refresh_status()

    async def open_session_picker(self) -> None:
        """Open the searchable `/resume` session picker with rename and delete support."""
        sessions = await self._host.runtime.list_sessions()
        if len(sessions) == 0:
            self._host.append_notice("No persisted sessions yet.")
            return
        modal = session_picker(sessions, self._host.state.turn_state.session_id, self._host.runtime)
        self._host.app.push_screen(modal, self._host.on_session_selected)

    async def perform_reload(self) -> ReloadSummary | None:
        await self._host.startup.invalidate()
        before = self._host.client_inventory()
        try:
            summary = await self._host.runtime.catalog.reload()
            self._host.settings = await self._host.reload_extensions()
        except (RuntimeError, OSError, ValueError, ImportError, SyntaxError, TypeError) as exc:
            self._reload_error = str(exc)
            self._host.append_error(f"Reload failed: {exc}")
            return None
        info = await self._host.startup.hydrate_reload(summary)
        if summary.theme in self._host.app.available_themes:
            self._host.app.theme = summary.theme
        self._host.append_notice(
            reload_notice(summary, before, self._host.client_inventory(), info.plugin_inventory)
        )
        self._host.refresh_status()
        settings = self._host.settings
        if not settings.project_trusted and project_resources(settings.resolved_workspace):
            self._host.append_notice(
                "Local project resources skipped. Use /trust and restart Py to enable them."
            )
        return summary

    def schedule_self_reload(self, request: ReloadRequest) -> None:
        if request.mode == "restart":
            token = encode_restart_handoff(
                self._host.state.turn_state.session_id, request.continuation
            )
            self._host.app.exit(token)
            return
        self._host.app.call_later(self._run_self_reload_continuation, request)

    async def _run_self_reload_continuation(self, request: ReloadRequest) -> None:
        try:
            summary = await self.perform_reload()
            if summary is None:
                prompt = build_reload_failure_prompt(request, self._reload_error)
            else:
                prompt = build_reload_continuation_prompt(request, summary)
        except (RuntimeError, OSError, ValueError) as exc:
            prompt = build_reload_failure_prompt(request, str(exc))
        bound = BoundPrompt(prompt, session_choice(self._host.state))
        await self._host.start_turn(bound, f"[self-reload] {request.continuation}")

    def build_command_callbacks(self) -> CommandCallbacks:
        """Assemble CommandCallbacks bound to this modal/reload controller and host app."""
        h = self._host

        async def _clear() -> None:
            await h.app.query_one("#transcript", VerticalScroll).remove_children()

        async def _hydrate() -> None:
            await h.stream.hydrate_thread(
                h.runtime,
                h.state.turn_state.session_id,
                h.app.query_one("#transcript", VerticalScroll),
            )

        def _open_tree(modal: SessionTreeModal) -> None:
            h.app.push_screen(modal, h.on_session_selected)

        def show_stats(text: str) -> None:
            h.app.query_one("#transcript", VerticalScroll).mount(SessionStatsCard(text))

        return CommandCallbacks(
            runtime=h.runtime,
            settings=h.settings,
            state=h.state,
            stream=h.stream,
            get_theme=lambda: (h.app.theme, list(h.app.available_themes)),
            set_theme=lambda name: setattr(h.app, "theme", name),
            exit_app=h.app.exit,
            append_notice=h.append_notice,
            show_stats=show_stats,
            append_error=h.append_error,
            refresh_status=h.refresh_status,
            reset_session=h.reset_session,
            open_tree=_open_tree,
            open_queue=lambda modal: open_or_sync_queue(h.app, modal),
            ensure_models=h.startup.refresh_models,
            open_model_picker=self.open_model_picker,
            open_scoped_models=self.open_scoped_models,
            open_thinking_picker=self.open_thinking_picker,
            set_thinking_hidden=lambda hide: thinking_view.set_thinking_hidden(
                h.app, h.state, h.stream, h.settings, hidden=hide
            ),
            open_session_picker=self.open_session_picker,
            copy_last_response=self.copy_last_response,
            open_trust=lambda: manage_trust(h.app, h.settings, h.append_notice, h.append_error),
            perform_reload=self.perform_reload,
            clear_transcript=_clear,
            hydrate_thread=_hydrate,
            start_turn=h.start_turn,
        )
