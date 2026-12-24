"""Stable identity and in-place revision model for queued TUI prompts."""

from dataclasses import dataclass, field
from uuid import uuid4

from py_agent.interfaces.tui.input.clipboard import selected_images
from py_agent.interfaces.tui.input.file_index import FilePrompt, TurnPrompt, prompt_images
from py_agent.interfaces.tui.session.turn_choice import (
    BoundPrompt,
    QueueItem,
    SubmittedPrompt,
    TurnChoice,
)
from py_agent.plugins.workspace_files import referenced_paths


@dataclass(slots=True, eq=False)
class PendingPrompt:
    """A queued follow-up or steering prompt with stable identity across queue updates."""

    prompt: TurnPrompt
    display: str
    choice: TurnChoice | None = None
    id: str = field(default_factory=lambda: uuid4().hex, init=False)
    claimed: bool = field(default=False, init=False)

    @property
    def pair(self) -> tuple[TurnPrompt, str]:
        """Return the raw (prompt, display) tuple expected by queue strips and turn runners."""
        return self.prompt, self.display

    @property
    def submitted(self) -> QueueItem:
        """Return the submitted payload paired with any bound TurnChoice and display text."""
        payload: SubmittedPrompt = (
            BoundPrompt(self.prompt, self.choice) if self.choice is not None else self.prompt
        )
        return payload, self.display

    @property
    def is_editable(self) -> bool:
        """Return True when the visible display text is a clean suffix of the full prompt."""
        return len(self.display) > 0 and str(self.prompt).endswith(self.display)

    def revise(self, text: str) -> bool:
        """Rewrite the prompt in place while preserving its identity, prefix, and extra refs."""
        cleaned = text.strip()
        if not cleaned or not self.is_editable:
            return False
        prefix = str(self.prompt).removesuffix(self.display)
        old_inline = referenced_paths(self.display)
        new_inline = referenced_paths(cleaned)
        if isinstance(self.prompt, FilePrompt):
            if new_inline == old_inline:
                refs = self.prompt.references
            else:
                extra = tuple(path for path in self.prompt.references if path not in old_inline)
                refs = tuple(dict.fromkeys((*new_inline, *extra)))
        else:
            refs = new_inline
        new_text = prefix + cleaned
        images = selected_images(cleaned, prompt_images(self.prompt))
        self.prompt = FilePrompt(new_text, refs, images) if refs or images else new_text
        self.display = cleaned
        return True
