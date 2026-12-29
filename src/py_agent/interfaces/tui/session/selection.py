"""The local selection for the next turn, independent of server configuration defaults."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import islice

from py_agent.config import PySettings, reasoning_level_to_label
from py_agent.config.providers import canonical_model_spec
from py_agent.interfaces.tui.chrome.chrome import (
    cycle_reasoning_label,
    reasoning_label_to_level,
)
from py_agent.interfaces.tui.input.file_index import FilePrompt, TurnPrompt, prompt_images
from py_agent.interfaces.tui.input.pending import PendingPrompt
from py_agent.interfaces.tui.modals.model_modal import ModelSelectionResult
from py_agent.interfaces.tui.session.ops import clamp_reasoning_label
from py_agent.interfaces.tui.session.turn_choice import (
    SubmittedPrompt,
    TurnChoice,
    choice_for_prompt,
    unwrap_prompt,
)
from py_agent.interfaces.tui.transcript.stream import TranscriptStreamController
from py_agent.plugins import PromptHook
from py_agent.protocol import ModelCatalogEntry, RunRequest, TurnState


@dataclass(slots=True)
class TuiSessionState:
    """Mutable interactive session state shared between PyApp and command actions."""

    turn_state: TurnState
    model: str
    base_model: str
    reasoning_label: str
    base_reasoning_label: str
    reasoning_levels: tuple[str, ...] = ("off", "low", "medium", "high")
    fast_mode: bool | None = None
    scoped_models: tuple[str, ...] = ()
    tools_expanded: bool = False
    thinking_collapsed: bool = False
    session_label: str | None = None
    models_cache: list[ModelCatalogEntry] = field(default_factory=list)
    workspace_files: list[str] = field(default_factory=list)
    queued_prompts: deque[PendingPrompt] = field(default_factory=deque)
    steering: dict[str, PendingPrompt] = field(default_factory=dict)
    missed_steers: int = 0
    active_run_id: str | None = None
    pending_once: TurnChoice | None = None
    active_choice: TurnChoice | None = None
    prompt_hooks: tuple[PromptHook, ...] = ()
    on_levels_changed: Callable[[tuple[str, ...]], None] | None = None

    @property
    def choice(self) -> ModelSelectionResult:
        return ModelSelectionResult(self.model, fast_mode=self.fast_mode)

    @property
    def selected(self) -> ModelCatalogEntry | None:
        return catalog_entry(self, self.model)

    @property
    def fast_requested(self) -> bool:
        if self.fast_mode is not None:
            return self.fast_mode
        entry = self.selected
        return entry.fast_mode if entry else False

    def _reconcile_pending_once(self) -> str | None:
        pending = self.pending_once
        if pending is None:
            return None
        entry = catalog_entry(self, pending.spec)
        if entry is None:
            return None
        if not entry.available:
            self.pending_once = None
            return f"Cleared pending one-prompt model '{pending.spec}': model is unavailable."
        clamped = clamp_reasoning_label(pending.reasoning_label, tuple(entry.reasoning_levels))
        fast = pending.fast_mode
        if fast is True and entry.fast_supported is False:
            fast = False if entry.fast_mode else None
        if clamped != pending.reasoning_label or fast != pending.fast_mode:
            self.pending_once = TurnChoice(
                spec=pending.spec,
                reasoning_label=clamped,
                fast_mode=fast,
                use_once=True,
            )
        return None

    def select(
        self, spec: str, stream: TranscriptStreamController, *, fast_mode: bool | None = None
    ) -> None:
        """Apply the new selection before the first turn supplies authoritative usage."""
        changed = canonical_model_spec(spec) != canonical_model_spec(self.model)
        self.model, self.fast_mode = spec, fast_mode
        entry = self.selected
        window = entry.context_window if entry else None
        if changed or window != stream.context_window_tokens:
            stream.context_fraction = stream.context_percent = None
            stream.context_window_tokens = window
        if entry is not None:
            self.reasoning_levels = tuple(entry.reasoning_levels)
        elif changed:
            self.reasoning_levels = ()
        self.reasoning_label = clamp_reasoning_label(self.reasoning_label, self.reasoning_levels)
        if self.on_levels_changed is not None:
            self.on_levels_changed(self.reasoning_levels)

    def apply_models_catalog(
        self, models: list[ModelCatalogEntry], stream: TranscriptStreamController
    ) -> str | None:
        """Apply a refreshed model catalog without overwriting deliberate user choices."""
        self.models_cache = models
        notice = self._reconcile_pending_once()
        entry = self.selected
        if entry is None:
            return notice
        window = entry.context_window
        if stream.context_fraction is None and window != stream.context_window_tokens:
            stream.context_window_tokens = window
        self.reasoning_levels = tuple(entry.reasoning_levels)
        self.reasoning_label = clamp_reasoning_label(self.reasoning_label, self.reasoning_levels)
        if self.fast_mode is True and entry.fast_supported is False:
            self.fast_mode = None
        if self.on_levels_changed is not None:
            self.on_levels_changed(self.reasoning_levels)
        return notice

    def enqueue_prompt(
        self, prompt: TurnPrompt, display: str, *, choice: TurnChoice | None = None
    ) -> PendingPrompt:
        """Append a new follow-up record to the queue and return it."""
        item = PendingPrompt(prompt, display, choice=choice)
        self.queued_prompts.append(item)
        return item

    def late_steers(self) -> list[PendingPrompt]:
        """Return queued late-steer records ahead of the editable follow-up suffix."""
        return list(islice(self.queued_prompts, self.missed_steers))

    def editable_followups(self) -> list[PendingPrompt]:
        """Return queued follow-up records positioned after any late steers."""
        return list(islice(self.queued_prompts, self.missed_steers, None))

    def find_followup(self, item_id: str) -> PendingPrompt | None:
        """Find a queued follow-up record by ID, ignoring late steers."""
        for item in islice(self.queued_prompts, self.missed_steers, None):
            if item.id == item_id:
                return item
        return None

    def edit_followup(self, item_id: str, text: str) -> bool:
        """Revise an eligible queued follow-up in place by ID."""
        item = self.find_followup(item_id)
        return False if item is None else item.revise(text)

    def remove_followup(self, item_id: str) -> PendingPrompt | None:
        """Remove an eligible queued follow-up by ID without altering late steers."""
        for idx, item in enumerate(self.queued_prompts):
            if idx >= self.missed_steers and item.id == item_id:
                del self.queued_prompts[idx]
                return item
        return None


def catalog_entry(state: TuiSessionState, spec: str) -> ModelCatalogEntry | None:
    """Look up a cached catalog row by canonical model spec."""
    canonical = canonical_model_spec(spec)
    return next((entry for entry in state.models_cache if entry.spec == canonical), None)


def session_choice(state: TuiSessionState) -> TurnChoice:
    """Snapshot the active session model, reasoning effort, and speed."""
    return TurnChoice(
        spec=state.model,
        reasoning_label=state.reasoning_label,
        fast_mode=state.fast_mode,
        use_once=False,
    )


def stage_once(
    state: TuiSessionState,
    spec: str,
    *,
    reasoning_label: str | None = None,
    fast_mode: bool | None = None,
) -> TurnChoice:
    """Arm a one-prompt override without altering session defaults."""
    levels = levels_for_spec(state, spec)
    desired = reasoning_label if reasoning_label is not None else state.reasoning_label
    clamped = clamp_reasoning_label(desired, levels)
    choice = TurnChoice(
        spec=spec,
        reasoning_label=clamped,
        fast_mode=fast_mode,
        use_once=True,
    )
    state.pending_once = choice
    return choice


def take_choice(state: TuiSessionState) -> TurnChoice:
    """Consume any armed one-prompt override, else snapshot the active session choice."""
    if state.pending_once is not None:
        choice, state.pending_once = state.pending_once, None
        return choice
    return session_choice(state)


def clear_once(state: TuiSessionState) -> bool:
    """Disarm any staged one-prompt override and report whether one was armed."""
    if state.pending_once is None:
        return False
    state.pending_once = None
    return True


def cycle_reasoning(state: TuiSessionState) -> tuple[bool, str]:
    """Cycle reasoning effort on the armed one-prompt override when set, else session."""
    if state.pending_once is not None:
        pending = state.pending_once
        levels = levels_for_spec(state, pending.spec)
        if len(levels) == 0:
            return False, f"Model '{pending.spec}' does not support reasoning effort."
        next_level = cycle_reasoning_label(pending.reasoning_label, levels)
        state.pending_once = TurnChoice(
            spec=pending.spec,
            reasoning_label=next_level,
            fast_mode=pending.fast_mode,
            use_once=True,
        )
        return True, next_level
    if len(state.reasoning_levels) == 0:
        return False, f"Model '{state.model}' does not support reasoning effort."
    state.reasoning_label = cycle_reasoning_label(state.reasoning_label, state.reasoning_levels)
    return True, state.reasoning_label


def levels_for_spec(state: TuiSessionState, spec: str) -> tuple[str, ...]:
    """Return supported reasoning levels for spec from cache or active session state."""
    entry = catalog_entry(state, spec)
    if entry is not None:
        return tuple(entry.reasoning_levels)
    if canonical_model_spec(spec) == canonical_model_spec(state.model):
        return state.reasoning_levels
    return ()


def create_session_state(settings: PySettings, thread_id: str | None) -> TuiSessionState:
    """Initialize interactive TUI session state from settings and an optional thread ID."""
    reasoning = reasoning_level_to_label(settings.reasoning_effort)
    return TuiSessionState(
        turn_state=TurnState(session_id=thread_id if thread_id is not None else ""),
        model=settings.model,
        base_model=settings.model,
        reasoning_label=reasoning,
        base_reasoning_label=reasoning,
        scoped_models=tuple(settings.scoped_models),
        thinking_collapsed=settings.hide_thinking,
    )


def prepare_prompt_text(
    state: TuiSessionState, prompt: SubmittedPrompt
) -> tuple[str, tuple[str, ...]]:
    """Apply plugin prompt hooks and extract file references without mutating state."""
    inner = unwrap_prompt(prompt)
    final_prompt = str(inner)
    for hook in state.prompt_hooks:
        final_prompt = hook(final_prompt)
    refs = inner.references if isinstance(inner, FilePrompt) else ()
    return final_prompt, refs


def build_run_request(state: TuiSessionState, prompt: SubmittedPrompt) -> RunRequest:
    """Build a RunRequest applying plugin prompt hooks plus model/reasoning overrides."""
    final_prompt, refs = prepare_prompt_text(state, prompt)
    choice = choice_for_prompt(prompt, session_choice(state))
    same_base = canonical_model_spec(choice.spec) == canonical_model_spec(state.base_model)
    model_override = None if same_base else choice.spec
    reasoning_override = (
        reasoning_label_to_level(choice.reasoning_label)
        if choice.use_once
        or model_override is not None
        or choice.reasoning_label != state.base_reasoning_label
        else None
    )
    return RunRequest(
        thread_id=state.turn_state.session_id,
        prompt=final_prompt,
        file_references=refs,
        images=tuple(image.source for image in prompt_images(unwrap_prompt(prompt))),
        model_override=model_override,
        reasoning_effort=reasoning_override,
        fast_mode=choice.fast_mode,
    )
