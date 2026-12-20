"""Extract a bounded, single-line session title from a user prompt."""

import re
from collections.abc import Sequence

from pydantic_ai.messages import ModelMessage, UserContent, UserPromptPart

_PREVIEW_LIMIT = 160
_SHELL_END = re.compile(r"\n\(exit code: -?\d+\)\n\n")


def first_prompt(messages: Sequence[ModelMessage], *, latest: bool = False) -> str | None:
    """Read only user-authored text, including prompts with image attachments."""
    for message in reversed(messages) if latest else messages:
        for part in reversed(message.parts) if latest else message.parts:
            if (
                isinstance(part, UserPromptPart)
                and (title := prompt_preview(part.content)) is not None
            ):
                return title
    return None


def prompt_preview(prompt: str | Sequence[UserContent]) -> str | None:
    """Keep text only, omitting injected client shell output and file bodies."""
    parts = [prompt] if isinstance(prompt, str) else prompt
    for part in parts:
        if not isinstance(part, str):
            continue
        text = part.partition("\n\n<referenced_file path=")[0]
        if text.startswith("[User shell command on the TUI client]\n"):
            text = _SHELL_END.split(text)[-1]
        if title := " ".join(text.split()):
            return title[:_PREVIEW_LIMIT]
    return None
