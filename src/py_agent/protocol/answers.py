"""Protocol contract for provisional assistant answers and their dispositions."""

from collections.abc import Mapping
from typing import Literal

from ag_ui.core import CustomEvent
from pydantic import BaseModel, ConfigDict, Field, ValidationError

PROVISIONAL_TEXT_KEY = "py.provisional"
EVENT_ANSWER = "py.answer"

type AnswerStatus = Literal["superseded", "commentary", "accepted"]


class AnswerDisposition(BaseModel):
    """Typed disposition payload emitted as a `py.answer` AG-UI custom event."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    status: AnswerStatus
    message_ids: tuple[str, ...] = Field(alias="messageIds", min_length=1)


def is_provisional_text(metadata: Mapping[str, object] | None) -> bool:
    """Return whether message metadata marks an assistant text stream as provisional."""
    return metadata is not None and metadata.get(PROVISIONAL_TEXT_KEY) is True


def parse_answer_disposition(event: CustomEvent) -> AnswerDisposition | None:
    """Parse a `py.answer` custom event into a validated disposition, if applicable."""
    if event.name != EVENT_ANSWER:
        return None
    try:
        return AnswerDisposition.model_validate(event.value)
    except ValidationError:
        return None
