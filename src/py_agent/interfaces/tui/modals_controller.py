"""Modal screen openers, model cycling, and runtime reload controller for PyApp."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from textual.app import App
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll

from py_agent.config import (
    PySettings,
    resolve_config_target,
    update_default_model,
    update_default_reasoning,
    update_scoped_models,
)
from py_agent.interfaces.tui.actions import CommandCallbacks, apply_model_change
from py_agent.interfaces.tui.chrome import cycle_reasoning_label
from py_agent.interfaces.tui.file_index import scan_workspace_files
from py_agent.interfaces.tui.lifecycle import (
    TranscriptScroll,
    TuiSessionState,
    scroll_transcript,
    toggle_all_tools,
)
from py_agent.interfaces.tui.model_modal import (
    ModelPickerModal,
    ModelSelectionResult,
    ScopedModelsModal,
    ThinkingPickerModal,
    ThinkingSelectionResult,
    cycle_scoped_model,
)
from py_agent.interfaces.tui.session_modal import SessionPickerModal
from py_agent.interfaces.tui.session_ops import (
    CompletionCatalog,
    build_reload_continuation_prompt,
    build_reload_failure_prompt,
    copy_text_to_clipboard,
    encode_restart_handoff,
    refresh_slash_completions,
)
from py_agent.interfaces.tui.slash_menu import SlashCommandMenu, build_slash_command_specs
from py_agent.interfaces.tui.stream import TranscriptStreamController
from py_agent.interfaces.tui.thinking_view import set_thinking_hidden, toggle_all_thinking
from py_agent.interfaces.tui.tree_modal import SessionTreeModal
from py_agent.plugins import TuiExtension
from py_agent.protocol import (
    AgentRuntime,
    ReloadRequest,
    ReloadSummary,
    switch_session,
)

PY_APP_BINDINGS: list[BindingType] = [
    Binding("ctrl+c", "ctrl_c", "Quit (2x)"),
    Binding("escape", "shortcut('cancel')", "Cancel"),
    Binding("shift+tab", "shortcut('reasoning')", "Cycle Reasoning", priority=True),
    Binding("ctrl+l", "shortcut('model')", "Models", priority=True),
    Binding("ctrl+p", "shortcut('cycle_model_next')", "Next Model", priority=True),
    Binding("alt+p", "shortcut('cycle_model_prev')", "Prev Model", priority=True),
    Binding("ctrl+o", "shortcut('toggle_tools')", "Toggle Tools", priority=True),
    Binding("ctrl+t", "shortcut('toggle_thinking')", "Toggle Thinking", priority=True),
    Binding("ctrl+n", "shortcut('new_session')", "New Session"),
    Binding("pageup", "shortcut('page_up')", "Scroll Up"),
    Binding("pagedown", "shortcut('page_down')", "Scroll Down"),
    Binding("ctrl+home", "shortcut('scroll_home')", "Top"),
    Binding("ctrl+end", "shortcut('scroll_end')", "Bottom"),
]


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
    start_turn: Callable[[str, str], Awaitable[None]]
    reload_extensions: Callable[[], PySettings]


class TuiModalController:
    """Coordinates model/scoped/thinking/session pickers and in-process/restart reloads."""

    def __init__(self, host: ModalHost) -> None:
        self._host = host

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

    async def dispatch_shortcut(self, name: str, *, on_cancel: Callable[[], None]) -> None:
        """Route a top-level TUI keyboard shortcut to the appropriate handler."""
        h = self._host
        if name == "cancel":
            on_cancel()
        elif name == "reasoning":
            if len(h.state.reasoning_levels) == 0:
                h.append_error(f"Model '{h.state.model}' does not support reasoning effort.")
                return
            h.state.reasoning_label = cycle_reasoning_label(
                h.state.reasoning_label, h.state.reasoning_levels
            )
            h.refresh_status()
        elif name == "model":
            await self.open_model_picker("")
        elif name == "cycle_model_next":
            await self.cycle_model(delta=1)
        elif name == "cycle_model_prev":
            await self.cycle_model(delta=-1)
        elif name == "toggle_tools":
            toggle_all_tools(h.app, h.state, h.stream)
        elif name == "toggle_thinking":
            toggle_all_thinking(h.app, h.state, h.stream, h.settings)
        elif name == "new_session":
            await self._start_new_session()
        else:
            scroll_transcript(h.app.query_one("#transcript", TranscriptScroll), name)

    async def cycle_model(self, *, delta: int) -> None:
        """Cycle forward or backward through configured scoped models."""
        st = self._host.state
        if len(st.models_cache) == 0:
            st.models_cache = await self._host.runtime.catalog.list_models()
        target = cycle_scoped_model(st.model, st.models_cache, st.scoped_models, delta=delta)
        if target is None:
            self._host.append_error("No models available to cycle.")
            return
        apply_model_change(st, target.spec, reasoning_levels=target.reasoning_levels)
        self._host.append_notice(f"Switched model to: {target.spec}")
        self._host.refresh_status()

    async def open_model_picker(self, initial_query: str = "") -> None:
        """Open the fuzzy `/model` picker modal."""
        st = self._host.state
        st.models_cache = await self._host.runtime.catalog.list_models()
        modal = ModelPickerModal(
            st.models_cache,
            st.model,
            scoped_models=st.scoped_models,
            initial_query=initial_query,
        )
        self._host.app.push_screen(modal, self._on_model_picked)

    def _on_model_picked(self, result: ModelSelectionResult | None) -> None:
        if result is None:
            return
        apply_model_change(
            self._host.state,
            result.spec,
            reasoning_levels=result.reasoning_levels if len(result.reasoning_levels) > 0 else None,
        )
        suffix = ""
        if result.save_default:
            target = resolve_config_target(
                self._host.settings.resolved_workspace, global_scope=True
            )
            update_default_model(target, result.spec)
            suffix = f" (saved default to {target})"
        self._host.append_notice(f"Switched model to: {result.spec}{suffix}")
        self._host.refresh_status()

    async def open_scoped_models(self) -> None:
        """Open the `/scoped-models` multi-select cycle configurator."""
        st = self._host.state
        st.models_cache = await self._host.runtime.catalog.list_models()
        modal = ScopedModelsModal(st.models_cache, st.scoped_models)
        self._host.app.push_screen(modal, self._on_scoped_saved)

    def _on_scoped_saved(self, selected: list[str] | None) -> None:
        if selected is None:
            return
        target = resolve_config_target(self._host.settings.resolved_workspace, global_scope=True)
        self._host.state.scoped_models = update_scoped_models(target, selected)
        count = len(self._host.state.scoped_models)
        self._host.append_notice(f"Saved {count} scoped model(s) for Ctrl+P cycling in {target}.")

    def open_thinking_picker(self) -> None:
        """Open the `/thinking` effort picker for the active model."""
        st = self._host.state
        if len(st.reasoning_levels) == 0:
            self._host.append_error(f"Model '{st.model}' does not support reasoning effort.")
            return
        modal = ThinkingPickerModal(st.reasoning_levels, st.reasoning_label, model=st.model)
        self._host.app.push_screen(modal, self._on_thinking_picked)

    def _on_thinking_picked(self, result: ThinkingSelectionResult | None) -> None:
        if result is None:
            return
        self._host.state.reasoning_label = result.level
        suffix = ""
        if result.save_default:
            target = resolve_config_target(
                self._host.settings.resolved_workspace, global_scope=True
            )
            update_default_reasoning(target, result.level)
            suffix = f" (saved default to {target})"
        self._host.append_notice(f"Switched reasoning effort to: {result.level}{suffix}")
        self._host.refresh_status()

    async def open_session_picker(self) -> None:
        """Open the searchable `/resume` session picker with rename and delete support."""
        sessions = await self._host.runtime.list_sessions()
        if len(sessions) == 0:
            self._host.append_notice("No persisted sessions yet.")
            return
        modal = SessionPickerModal(
            sessions,
            self._host.state.turn_state.session_id,
            on_rename=self._host.runtime.catalog.rename_session,
            on_delete=self._host.runtime.catalog.delete_session,
        )
        self._host.app.push_screen(modal, self._host.on_session_selected)

    async def perform_reload(self) -> ReloadSummary | None:
        try:
            summary = await self._host.runtime.catalog.reload()
            self._host.settings = self._host.reload_extensions()
        except (RuntimeError, OSError, ValueError, ImportError, SyntaxError, TypeError) as exc:
            self._host.append_error(f"Reload failed: {exc}")
            return None
        st = self._host.state
        info = self._host.runtime.session_info(st.turn_state.session_id)
        if st.model == st.base_model:
            apply_model_change(st, summary.model, reasoning_levels=info.reasoning_levels)
        st.base_model = summary.model
        if st.reasoning_label == st.base_reasoning_label:
            st.reasoning_label = info.reasoning_effort
        st.base_reasoning_label = info.reasoning_effort
        st.scoped_models = tuple(summary.scoped_models)
        st.models_cache = await self._host.runtime.catalog.list_models()
        st.workspace_files = scan_workspace_files(self._host.settings.resolved_workspace)
        skills = await self._host.runtime.list_skill_summaries()
        sessions = await self._host.runtime.list_sessions()
        self._host.slash_menu.set_commands(
            build_slash_command_specs(
                self._host.contributions, skills, skills_enabled=info.skills_enabled
            )
        )
        refresh_slash_completions(
            self._host.slash_menu,
            CompletionCatalog(
                models=st.models_cache,
                reasoning_levels=st.reasoning_levels,
                available_themes=list(self._host.app.available_themes),
                sessions=sessions,
                workspace_files=st.workspace_files,
            ),
        )
        if summary.theme in self._host.app.available_themes:
            self._host.app.theme = summary.theme
        self._host.append_notice(
            f"Reloaded: {summary.skills_count} skills · {summary.agents_count} agents · "
            f"{summary.models_count} models · plugins: {', '.join(summary.plugins) or 'none'}"
        )
        self._host.refresh_status()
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
                prompt = build_reload_failure_prompt(request, "Reload returned no summary.")
            else:
                prompt = build_reload_continuation_prompt(request, summary)
        except (RuntimeError, OSError, ValueError) as exc:
            prompt = build_reload_failure_prompt(request, str(exc))
        await self._host.start_turn(prompt, f"[self-reload] {request.continuation}")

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

        return CommandCallbacks(
            runtime=h.runtime,
            settings=h.settings,
            state=h.state,
            stream=h.stream,
            get_theme=lambda: (h.app.theme, list(h.app.available_themes)),
            set_theme=lambda name: setattr(h.app, "theme", name),
            exit_app=h.app.exit,
            append_notice=h.append_notice,
            append_error=h.append_error,
            refresh_status=h.refresh_status,
            reset_session=h.reset_session,
            open_tree=_open_tree,
            open_model_picker=self.open_model_picker,
            open_scoped_models=self.open_scoped_models,
            open_thinking_picker=self.open_thinking_picker,
            set_thinking_hidden=lambda hide: set_thinking_hidden(
                h.app, h.state, h.stream, h.settings, hidden=hide
            ),
            open_session_picker=self.open_session_picker,
            copy_last_response=self.copy_last_response,
            perform_reload=self.perform_reload,
            clear_transcript=_clear,
            hydrate_thread=_hydrate,
            start_turn=h.start_turn,
        )
