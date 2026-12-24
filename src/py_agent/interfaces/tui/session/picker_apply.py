"""Apply model and thinking picker outcomes to session or one-prompt TUI state."""

from py_agent.config import (
    PySettings,
    resolve_config_target,
    update_default_model,
    update_default_reasoning,
)
from py_agent.config.providers import canonical_model_spec, display_model_spec
from py_agent.interfaces.tui.modals.model_modal import (
    ModelSelectionResult,
    ThinkingSelectionResult,
)
from py_agent.interfaces.tui.session.selection import (
    TuiSessionState,
    catalog_entry,
    clear_once,
    stage_once,
)
from py_agent.interfaces.tui.transcript.stream import TranscriptStreamController


def apply_model_selection(
    state: TuiSessionState,
    stream: TranscriptStreamController,
    settings: PySettings,
    result: ModelSelectionResult,
) -> str:
    """Apply a ModelPickerModal result to session or one-prompt state and return notice."""
    if result.use_once:
        choice = stage_once(state, result.spec, fast_mode=result.fast_mode)
        entry = catalog_entry(state, choice.spec)
        fast = (
            choice.fast_mode
            if choice.fast_mode is not None
            else (entry.fast_mode if entry else False)
        )
        suffix = " · Fast requested (premium usage)" if fast else ""
        model = display_model_spec(choice.spec)
        return f"Next prompt will use: {model} ({choice.reasoning_label}){suffix}"
    clear_once(state)
    state.select(result.spec, stream, fast_mode=result.fast_mode)
    suffix = " · Fast requested (premium usage)" if state.fast_requested else ""
    if result.save_default:
        target = resolve_config_target(settings.resolved_workspace, global_scope=True)
        update_default_model(target, result.spec)
        suffix += f" (saved default model to {target})"
    return f"Switched model to: {display_model_spec(result.spec)}{suffix}"


def apply_thinking_selection(
    state: TuiSessionState,
    settings: PySettings,
    result: ThinkingSelectionResult,
) -> str:
    """Apply a ThinkingPickerModal result to session or one-prompt state and return notice."""
    if result.use_once:
        pending = state.pending_once
        spec = pending.spec if pending is not None else state.model
        fast = pending.fast_mode if pending is not None else state.fast_mode
        choice = stage_once(state, spec, reasoning_label=result.level, fast_mode=fast)
        model = display_model_spec(choice.spec)
        return f"Next prompt will use reasoning effort: {choice.reasoning_label} ({model})"
    state.reasoning_label = result.level
    clear_once_for_session_model(state)
    suffix = ""
    if result.save_default:
        target = resolve_config_target(settings.resolved_workspace, global_scope=True)
        update_default_reasoning(target, result.level)
        suffix = f" (saved default to {target})"
    return f"Switched reasoning effort to: {result.level}{suffix}"


def clear_once_for_session_model(state: TuiSessionState) -> None:
    """Clear a reasoning-only pending override targeting the active session model."""
    if state.pending_once is not None and canonical_model_spec(
        state.pending_once.spec
    ) == canonical_model_spec(state.model):
        clear_once(state)
