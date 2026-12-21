"""Immutable per-turn model/effort/speed bindings and queue preview projections."""

from collections.abc import Sequence
from dataclasses import dataclass

from py_agent.config.providers import canonical_model_spec
from py_agent.interfaces.tui.input.file_index import TurnPrompt


@dataclass(frozen=True, slots=True)
class TurnChoice:
    """Frozen model, reasoning effort, and speed selection bound to a submitted prompt."""

    spec: str
    reasoning_label: str
    fast_mode: bool | None = None
    use_once: bool = False

    def compatibility_key(self) -> tuple[str, str, bool | None, bool]:
        """Return a canonical grouping key used to decide whether queued turns may merge."""
        return (
            canonical_model_spec(self.spec),
            self.reasoning_label,
            self.fast_mode,
            self.use_once,
        )

    def short_label(self) -> str:
        """Render a compact badge label for pending-queue previews of one-prompt turns."""
        model_id = self.spec.split(":", maxsplit=1)[-1]
        parts = [f"once: {model_id}", self.reasoning_label]
        if self.fast_mode is True:
            parts.append("Fast*")
        return " · ".join(parts)


@dataclass(frozen=True, slots=True)
class BoundPrompt:
    """Prompt payload paired with the immutable TurnChoice captured at submission time."""

    prompt: TurnPrompt
    choice: TurnChoice

    def __str__(self) -> str:
        return str(self.prompt)


type SubmittedPrompt = TurnPrompt | BoundPrompt
type QueueItem = tuple[SubmittedPrompt, str]


@dataclass(frozen=True, slots=True)
class PendingSubmission[T]:
    """Pre-boot composer submission paired with the TurnChoice captured at submit time."""

    message: T
    choice: TurnChoice | None


def bind_prompt(prompt: SubmittedPrompt, choice: TurnChoice) -> BoundPrompt:
    """Return prompt as-is when already bound, otherwise bind it to choice."""
    return prompt if isinstance(prompt, BoundPrompt) else BoundPrompt(prompt, choice)


def unwrap_prompt(prompt: SubmittedPrompt) -> TurnPrompt:
    """Return the underlying text or FilePrompt without any TurnChoice wrapper."""
    return prompt.prompt if isinstance(prompt, BoundPrompt) else prompt


def choice_for_prompt(prompt: SubmittedPrompt, fallback: TurnChoice) -> TurnChoice:
    """Return the prompt's bound TurnChoice, falling back for legacy unbound prompts."""
    return prompt.choice if isinstance(prompt, BoundPrompt) else fallback


def choice_compatibility_key(
    choice: TurnChoice | None,
) -> tuple[str, str, bool | None, bool] | None:
    """Return the choice's compatibility key, or None for legacy unbound records."""
    return choice.compatibility_key() if choice is not None else None


def is_use_once_choice(choice: TurnChoice | None) -> bool:
    """Return True when the choice carries a staged one-prompt override."""
    return choice is not None and choice.use_once


def format_queue_preview_items(items: Sequence[QueueItem]) -> list[tuple[object, str]]:
    """Project queued items for PendingQueueStrip without altering stored prompt text."""
    projected: list[tuple[object, str]] = []
    for raw, display in items:
        if isinstance(raw, BoundPrompt) and raw.choice.use_once:
            text = display if display.strip() else str(raw)
            projected.append((raw, f"[{raw.choice.short_label()}] {text}"))
        else:
            projected.append((raw, display))
    return projected
