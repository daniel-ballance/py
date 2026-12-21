"""Plain-mode headless CLI renderer with provisional answer buffering."""

from dataclasses import dataclass, field
from typing import TextIO

from ag_ui.core import (
    BaseEvent,
    CustomEvent,
    RunErrorEvent,
    RunFinishedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
)

from py_agent.protocol import (
    AnswerDisposition,
    is_provisional_text,
    parse_answer_disposition,
)
from py_agent.protocol.sources import source_text


@dataclass
class PlainAnswerRenderer:
    """Streams safe text live while buffering provisional answers until accepted and finished."""

    stdout: TextIO
    stderr: TextIO
    wrote_text: bool = False
    exit_code: int = 0
    _provisional: dict[str, list[str]] = field(default_factory=dict)
    _accepted: list[str] = field(default_factory=list)

    def _write(self, text: str) -> None:
        if text:
            self.stdout.write(text)
            self.stdout.flush()
            self.wrote_text = True

    def _append_or_write(self, message_id: str, text: str) -> None:
        if (buf := self._provisional.get(message_id)) is not None:
            buf.append(text)
        else:
            self._write(text)

    def _apply_disposition(self, disposition: AnswerDisposition) -> None:
        match disposition.status:
            case "superseded":
                for message_id in disposition.message_ids:
                    self._provisional.pop(message_id, None)
            case "commentary":
                for message_id in disposition.message_ids:
                    chunks = self._provisional.pop(message_id, None)
                    if chunks is not None:
                        self._write("".join(chunks))
            case "accepted":
                for message_id in disposition.message_ids:
                    chunks = self._provisional.pop(message_id, None)
                    if chunks is not None and (text := "".join(chunks)):
                        self._accepted.append(text)

    def _clear(self) -> None:
        self._provisional.clear()
        self._accepted.clear()

    def _finish(self, event: RunFinishedEvent) -> None:
        if event.outcome is None or event.outcome.type == "success":
            self._write("".join(self._accepted))
        self._clear()

    def _fail(self, message: str) -> None:
        self._clear()
        self.stderr.write(f"\nError: {message}\n")
        self.stderr.flush()
        self.exit_code = 1

    def handle(self, event: BaseEvent) -> None:
        """Process a single AG-UI event for headless plain output."""
        match event:
            case TextMessageStartEvent(message_id=message_id, metadata=metadata):
                if is_provisional_text(metadata):
                    self._provisional.setdefault(message_id, [])
            case TextMessageContentEvent(message_id=message_id, delta=delta):
                self._append_or_write(message_id, delta)
            case TextMessageEndEvent(message_id=message_id, metadata=metadata):
                if sources := source_text(metadata):
                    self._append_or_write(message_id, sources)
            case CustomEvent():
                if (disposition := parse_answer_disposition(event)) is not None:
                    self._apply_disposition(disposition)
            case RunFinishedEvent():
                self._finish(event)
            case RunErrorEvent(message=message):
                self._fail(message)
