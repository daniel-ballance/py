"""The local selection for the next turn, independent of server configuration defaults."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import islice

from py_agent.config import PySettings, reasoning_level_to_label
from py_agent.config.providers import canonical_model_spec
from py_agent.interfaces.tui.chrome.chrome import reasoning_label_to_level
from py_agent.interfaces.tui.input.file_index import FilePrompt, TurnPrompt
from py_agent.interfaces.tui.input.pending import PendingPrompt
from py_agent.interfaces.tui.modals.model_modal import ModelSelectionResult
from py_agent.interfaces.tui.session.ops import clamp_reasoning_label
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
    prompt_hooks: tuple[PromptHook, ...] = ()
    on_levels_changed: Callable[[tuple[str, ...]], None] | None = None

    @property
    def choice(self) -> ModelSelectionResult:
        return ModelSelectionResult(self.model, fast_mode=self.fast_mode)

    @property
    def selected(self) -> ModelCatalogEntry | None:
        spec = canonical_model_spec(self.model)
        return next((entry for entry in self.models_cache if entry.spec == spec), None)

    @property
    def fast_requested(self) -> bool:
        if self.fast_mode is not None:
            return self.fast_mode
        entry = self.selected
        return entry.fast_mode if entry else False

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
    ) -> None:
        """Apply a refreshed model catalog without overwriting deliberate user choices."""
        self.models_cache = models
        entry = self.selected
        if entry is None:
            return
        window = entry.context_window
        if stream.context_fraction is None and window != stream.context_window_tokens:
            stream.context_window_tokens = window
        self.reasoning_levels = tuple(entry.reasoning_levels)
        self.reasoning_label = clamp_reasoning_label(self.reasoning_label, self.reasoning_levels)
        if self.fast_mode is True and entry.fast_supported is False:
            self.fast_mode = None
        if self.on_levels_changed is not None:
            self.on_levels_changed(self.reasoning_levels)

    def enqueue_prompt(self, prompt: TurnPrompt, display: str) -> PendingPrompt:
        """Append a new follow-up record to the queue and return it."""
        item = PendingPrompt(prompt, display)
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


def build_run_request(state: TuiSessionState, prompt: TurnPrompt) -> RunRequest:
    """Build a RunRequest applying plugin prompt hooks plus model/reasoning overrides."""
    final_prompt = str(prompt)
    for hook in state.prompt_hooks:
        final_prompt = hook(final_prompt)
    reasoning_override = (
        reasoning_label_to_level(state.reasoning_label)
        if state.model != state.base_model or state.reasoning_label != state.base_reasoning_label
        else None
    )
    return RunRequest(
        thread_id=state.turn_state.session_id,
        prompt=final_prompt,
        file_references=prompt.references if isinstance(prompt, FilePrompt) else (),
        model_override=state.model if state.model != state.base_model else None,
        reasoning_effort=reasoning_override,
        fast_mode=state.fast_mode,
    )
