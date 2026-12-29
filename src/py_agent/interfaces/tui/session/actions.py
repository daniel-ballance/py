"""Command-action execution and modal dispatch for Py's Textual TUI."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from py_agent.config import PySettings, resolve_config_target, update_theme
from py_agent.config.providers import canonical_model_spec, display_model_spec
from py_agent.interfaces.tui.input.steering import queue_notice
from py_agent.interfaces.tui.modals.model_modal import resolve_model_query
from py_agent.interfaces.tui.modals.queue_modal import QueueModal
from py_agent.interfaces.tui.modals.tree_modal import SessionTreeModal
from py_agent.interfaces.tui.session.commands import (
    CommandAction,
    apply_reasoning_command,
    apply_theme_command,
)
from py_agent.interfaces.tui.session.export import (
    SessionStatsContext,
    format_session_stats,
    write_session_export,
)
from py_agent.interfaces.tui.session.ops import (
    build_reload_continuation_prompt,
    build_reload_failure_prompt,
    encode_restart_handoff,
)
from py_agent.interfaces.tui.session.picker_apply import clear_once_for_session_model
from py_agent.interfaces.tui.session.selection import clear_once
from py_agent.interfaces.tui.transcript.lifecycle import (
    MountContext,
    TranscriptScroll,
    TuiSessionState,
    TurnRunner,
    build_run_request,
    execute_turn,
    handle_mouse_release,
    hydrate_mounted_session,
)
from py_agent.interfaces.tui.transcript.stream import TranscriptStreamController
from py_agent.protocol import (
    AgentRuntime,
    LifecycleError,
    ModelCatalogEntry,
    ReloadSummary,
    switch_session,
)
from py_agent.protocol.runtime import CachedSessionInfo


@dataclass(slots=True)
class CommandCallbacks:
    """Host callbacks invoked while applying a CommandAction."""

    runtime: AgentRuntime
    settings: PySettings
    state: TuiSessionState
    stream: TranscriptStreamController
    get_theme: Callable[[], tuple[str, Sequence[str]]]
    set_theme: Callable[[str], None]
    exit_app: Callable[[str | None], None]
    append_notice: Callable[[str], None]
    show_stats: Callable[[str], None]
    append_error: Callable[[str], None]
    refresh_status: Callable[[], None]
    reset_session: Callable[[], None]
    open_tree: Callable[[SessionTreeModal], None]
    open_queue: Callable[[QueueModal], None]
    ensure_models: Callable[[], Awaitable[list[ModelCatalogEntry]]]
    open_model_picker: Callable[[str], Awaitable[None]]
    open_scoped_models: Callable[[], Awaitable[None]]
    open_thinking_picker: Callable[[], None]
    set_thinking_hidden: Callable[[bool], None]
    open_session_picker: Callable[[], Awaitable[None]]
    copy_last_response: Callable[[], None]
    open_trust: Callable[[], None]
    perform_reload: Callable[[], Awaitable[ReloadSummary | None]]
    clear_transcript: Callable[[], Awaitable[None]]
    hydrate_thread: Callable[[], Awaitable[None]]
    start_turn: Callable[[str, str], Awaitable[None]]


def _emit(cb: CommandCallbacks, text: str, *, is_error: bool) -> None:
    if is_error:
        cb.append_error(text)
    else:
        cb.append_notice(text)


async def _handle_model_action(cb: CommandCallbacks, query: str) -> None:
    st = cb.state
    cleaned = query.strip()
    if len(cleaned) == 0:
        await cb.open_model_picker("")
        return
    if len(st.models_cache) == 0:
        st.models_cache = await cb.ensure_models()
    base, _, effort = canonical_model_spec(cleaned).rpartition(":")
    with_effort = next(
        (m for m in st.models_cache if m.spec == base and effort in m.reasoning_levels), None
    )
    exact, matches = resolve_model_query(cleaned, st.models_cache)
    if with_effort and not any(m.spec == canonical_model_spec(cleaned) for m in matches):
        exact = with_effort
        st.reasoning_label = effort
    if exact is None and (":" not in cleaned or matches):
        await cb.open_model_picker(cleaned)
        return
    clear_once(st)
    st.select(exact.spec if exact else cleaned, cb.stream)
    cb.append_notice(f"Switched model to: {display_model_spec(st.model)}")
    cb.refresh_status()


async def _emit_session_stats(cb: CommandCallbacks) -> None:
    st = cb.state
    if isinstance(cb.runtime.catalog, CachedSessionInfo):
        await cb.runtime.catalog.refresh_session_info(st.turn_state.session_id)
    info = cb.runtime.session_info(st.turn_state.session_id)
    ctx_used = (
        round(cb.stream.context_fraction * cb.stream.context_window_tokens)
        if cb.stream.context_window_tokens is not None and cb.stream.context_fraction is not None
        else None
    )
    stats = format_session_stats(
        SessionStatsContext(
            thread_id=st.turn_state.session_id,
            label=st.session_label or info.session_label,
            workspace=info.workspace,
            db_path=info.session_db or "Managed by runtime",
            model=st.model,
            reasoning=st.reasoning_label,
            selection=st.selected,
            fast_requested=st.fast_requested,
            tools_pending=canonical_model_spec(st.model)
            != (info.tool_model or canonical_model_spec(info.model)),
            agent_name=info.agent_name,
            completed_turns=st.turn_state.completed_turns,
            input_tokens=st.turn_state.tokens.input_tokens,
            output_tokens=st.turn_state.tokens.output_tokens,
            cached_tokens=cb.stream.session_cached_input_tokens,
            context_used=ctx_used,
            context_window=cb.stream.context_window_tokens,
            tool_names=tuple(info.tool_names),
            nested_tool_names=info.nested_tool_names,
            native_tool_names=info.native_tool_names,
            tool_notes=info.tool_notes,
            deferred_capabilities=info.deferred_capabilities,
            background_compaction=info.background_compaction,
            diagnostics=info.diagnostics,
        )
    )
    cb.show_stats(stats)


async def _handle_modal_or_utility(cb: CommandCallbacks, action: CommandAction) -> bool:
    st = cb.state
    handled = True
    if action.open_model_picker is not None:
        await _handle_model_action(cb, action.open_model_picker)
    elif action.open_scoped_models:
        await cb.open_scoped_models()
    elif action.open_thinking_picker:
        cb.open_thinking_picker()
    elif action.open_session_picker:
        await cb.open_session_picker()
    elif action.copy_last_assistant:
        cb.copy_last_response()
    elif action.show_session_stats:
        await _emit_session_stats(cb)
    elif action.export_path is not None:
        snapshot = await cb.runtime.load_messages_snapshot(st.turn_state.session_id)
        out_path = write_session_export(
            cb.settings.resolved_workspace,
            snapshot,
            thread_id=st.turn_state.session_id or "session",
            model=st.model,
            label=st.session_label,
            destination=action.export_path,
        )
        cb.append_notice(f"Exported session to: {out_path}")
    elif action.open_trust:
        cb.open_trust()
    elif action.trigger_reload:
        await cb.perform_reload()
    else:
        handled = False
    return handled


async def _handle_queue_action(cb: CommandCallbacks, *, clear: bool) -> None:
    st = cb.state
    cb.append_notice(await queue_notice(cb.runtime, st, clear=clear))
    cb.refresh_status()
    if not clear and len(st.editable_followups()) > 0:
        cb.open_queue(
            QueueModal(st, refresh_status=cb.refresh_status, append_notice=cb.append_notice)
        )


def _handle_reasoning_action(cb: CommandCallbacks, raw: str) -> None:
    cleaned = raw.strip().lower()
    if cleaned in {"show", "hide"}:
        hide = cleaned == "hide"
        cb.set_thinking_hidden(hide)
        cb.append_notice(f"Thinking blocks: {'hidden' if hide else 'shown'} (saved default).")
        return
    st = cb.state
    lvl, note, is_err = apply_reasoning_command(
        raw,
        current=st.reasoning_label,
        allowed=st.reasoning_levels,
        model=st.model,
    )
    if lvl is not None:
        st.reasoning_label = lvl
        clear_once_for_session_model(st)
    _emit(cb, note, is_error=is_err)
    cb.refresh_status()


async def _apply_immediate(cb: CommandCallbacks, action: CommandAction) -> bool:
    st = cb.state
    handled = True
    if action.should_quit:
        cb.exit_app(st.turn_state.session_id or None)
    elif await _handle_modal_or_utility(cb, action):
        pass
    elif action.open_tree:
        sessions = await cb.runtime.list_sessions()
        if len(sessions) == 0:
            cb.append_notice("No persisted sessions to display in tree.")
        else:
            cb.open_tree(
                SessionTreeModal(
                    sessions, st.turn_state.session_id, cb.runtime.catalog.rename_session
                )
            )
    elif action.show_queue:
        await _handle_queue_action(cb, clear=action.clear_queue)
    elif action.new_reasoning is not None:
        _handle_reasoning_action(cb, action.new_reasoning)
    elif action.new_theme is not None:
        theme, available_themes = cb.get_theme()
        chosen, note, is_err = apply_theme_command(
            action.new_theme, current=theme, available=available_themes
        )
        if chosen is not None:
            cb.set_theme(chosen)
            target = resolve_config_target(cb.settings.resolved_workspace, global_scope=True)
            update_theme(target, chosen)
        _emit(cb, note, is_error=is_err)
    else:
        handled = False
    return handled


def _echo_command(notice: str, command: str) -> str:
    """Head multi-line command output with its command so it can't pass for a model reply."""
    if len(command.strip()) == 0 or "\n" not in notice:
        return notice
    return f"▸ {command.strip()}\n\n{notice}"


async def apply_command_action(
    cb: CommandCallbacks, action: CommandAction, command: str = ""
) -> None:
    """Apply a CommandAction cleanly against the provided host callbacks."""
    if await _apply_immediate(cb, action):
        return
    st = cb.state
    if action.new_thread_id is not None:
        try:
            st.turn_state = switch_session(st.turn_state, action.new_thread_id)
            st.session_label = None
            cb.reset_session()
        except LifecycleError as exc:
            cb.append_error(str(exc))
            return
    if action.new_session_label is not None:
        st.session_label = action.new_session_label
    if action.clear_transcript:
        await cb.clear_transcript()
    if action.hydrate_thread:
        await cb.hydrate_thread()
    if action.notice is not None:
        notice = action.notice if action.is_error else _echo_command(action.notice, command)
        _emit(cb, notice, is_error=action.is_error)
    cb.refresh_status()
    if action.submit_prompt is not None:
        display = action.submit_display or action.submit_prompt
        await cb.start_turn(action.submit_prompt, display)


__all__ = [
    "CommandCallbacks",
    "MountContext",
    "TranscriptScroll",
    "TuiSessionState",
    "TurnRunner",
    "apply_command_action",
    "build_reload_continuation_prompt",
    "build_reload_failure_prompt",
    "build_run_request",
    "encode_restart_handoff",
    "execute_turn",
    "handle_mouse_release",
    "hydrate_mounted_session",
]
