"""Interactive questions presented to the user during a live AG-UI turn."""

from collections import deque
from collections.abc import AsyncIterator, Callable
from typing import ClassVar

from ag_ui.core import BaseEvent, CustomEvent
from pydantic import TypeAdapter
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
lazy from pydantic_ai_harness.ask_user import AskUserRequest, Question

from py_agent.interfaces.tui.keys.hotkeys import picker_hint
from py_agent.interfaces.tui.prompts.approvals import ApprovalDialog
from py_agent.protocol import (
    EVENT_APPROVAL,
    EVENT_QUESTION,
    AgentRuntime,
    ApprovalReply,
    ApprovalRequest,
    QuestionReply,
    RunRequest,
    SessionApprovals,
    SessionQuestions,
)


class QuestionDialog(ModalScreen[QuestionReply]):
    """Step through a batch of choices. Escape declines the whole request."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "decline", "Decline", priority=True),
        Binding("enter", "confirm", "Answer", priority=True),
        Binding("space", "toggle_choice", "Toggle"),
    ]

    def __init__(self, request: AskUserRequest) -> None:
        super().__init__()
        self._request = request
        self._answers: dict[str, list[str] | str] = {}
        self._selected: set[int] = set()

    @property
    def question(self) -> Question:
        return self._request.questions[len(self._answers)]

    def compose(self) -> ComposeResult:
        with Vertical(id="question-dialog"):
            yield Static(classes="modal-title", markup=False)
            with VerticalScroll(id="question-prompt"):
                yield Static(id="question-text", markup=False)
            yield OptionList(id="question-options")
            yield Input(placeholder="Or type your own answer", max_length=4096)
            yield Static(classes="modal-hint", markup=False)

    def on_mount(self) -> None:
        self._show_question()

    def _option(self, index: int) -> Content:
        option = self.question.options[index]
        prefix = ""
        if self.question.multi_select:
            prefix = "☑ " if index in self._selected else "☐ "
        text = Content(prefix + option.label)
        if option.description is not None:
            text += Content("  " + option.description).stylize("dim")
        return text

    def _show_question(self) -> None:
        question = self.question
        self._selected.clear()
        position = f"{len(self._answers) + 1}/{len(self._request.questions)}"
        title = f"Agent question  ·  {position}  ·  {question.header}"
        self.query_one(".modal-title", Static).update(title)
        self.query_one("#question-text", Static).update(question.question)
        self.query_one("#question-prompt", VerticalScroll).scroll_home(animate=False)
        options = self.query_one(OptionList)
        options.clear_options()
        options.add_options(self._option(i) for i in range(len(question.options)))
        options.highlighted = 0
        self.query_one(Input).value = ""
        toggle = "Space toggle · " if question.multi_select else ""
        hint = picker_hint(f"{toggle}Enter submit · Tab type · Esc decline")
        self.query_one(".modal-hint", Static).update(hint)
        options.focus()

    def action_decline(self) -> None:
        self.dismiss(QuestionReply(id=self._request.id, answers=None))

    def action_toggle_choice(self) -> None:
        if isinstance(self.focused, OptionList):
            self.focused.action_select()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        index = event.option_index
        if self.question.multi_select:
            self._selected.symmetric_difference_update({index})
            event.option_list.replace_option_prompt_at_index(index, self._option(index))
        else:
            self._submit([self.question.options[index].label])

    def action_confirm(self) -> None:
        if isinstance(self.focused, Input):
            text = self.focused.value.strip()
            if text and text.isprintable():
                self._submit(text)
            else:
                self.query_one(".modal-hint", Static).update("Type a nonblank, printable answer.")
        elif not isinstance(self.focused, OptionList):
            return
        elif self.question.multi_select:
            if self._selected:
                self._submit([self.question.options[i].label for i in sorted(self._selected)])
            else:
                self.query_one(".modal-hint", Static).update("Space to select one or more choices.")
        else:
            self.query_one(OptionList).action_select()

    def _submit(self, value: str | list[str]) -> None:
        self._answers[self.question.header] = value
        if len(self._answers) == len(self._request.questions):
            self.dismiss(QuestionReply(id=self._request.id, answers=self._answers))
        else:
            self._show_question()


class _Dialogs:
    """Keep consuming the stream while a dialog is open, including cancellation."""

    def __init__(
        self,
        runtime: AgentRuntime,
        catalog: SessionQuestions | SessionApprovals,
        thread: str,
        transcript: VerticalScroll,
    ) -> None:
        self.runtime = runtime
        self.catalog = catalog
        self.thread = thread
        self.transcript = transcript
        self.pending: deque[AskUserRequest | ApprovalRequest] = deque()
        self.dialog: QuestionDialog | ApprovalDialog | None = None
        self.error: Exception | None = None

    def show_next(self) -> None:
        if self.pending and self.dialog is None:
            request = self.pending.popleft()
            if isinstance(request, ApprovalRequest):
                self.dialog = ApprovalDialog(request)
            else:
                self.dialog = QuestionDialog(request)
            self.transcript.app.push_screen(self.dialog, self._respond)

    async def _respond(self, reply: QuestionReply | ApprovalReply | None) -> None:
        if self.dialog is None or reply is None:
            return
        try:
            if isinstance(reply, ApprovalReply) and isinstance(self.catalog, SessionApprovals):
                await self.catalog.answer_approval(self.thread, reply)
            elif isinstance(reply, QuestionReply) and isinstance(self.catalog, SessionQuestions):
                await self.catalog.answer_question(self.thread, reply)
            else:
                self.error = RuntimeError("This runtime does not accept that reply.")
                self.runtime.cancel(self.thread)
                return
        except (LookupError, RuntimeError, ValueError) as exc:
            self.error = exc
            self.runtime.cancel(self.thread)
            return
        self.dialog = None
        self.show_next()

    def close(self) -> None:
        self.pending.clear()
        if self.dialog is not None and self.dialog.is_current:
            self.dialog.dismiss()
        self.dialog = None


async def _close_stream(stream: AsyncIterator[BaseEvent]) -> None:
    aclose = getattr(stream, "aclose", None)
    if aclose is not None:
        await aclose()


async def interactive_events(
    runtime: AgentRuntime,
    request: RunRequest,
    transcript: VerticalScroll,
    notify: Callable[[str], None],
) -> AsyncIterator[BaseEvent]:
    """Only a connected interface with a reply channel advertises interactive tools."""
    catalog = runtime.catalog
    if not isinstance(catalog, (SessionQuestions, SessionApprovals)):
        raw = runtime.run_stream(request)
        try:
            async for event in raw:
                yield event
        finally:
            await _close_stream(raw)
        return
    dialogs = _Dialogs(runtime, catalog, request.thread_id, transcript)
    raw = runtime.run_stream(request.model_copy(update={"interactive": True}))
    try:
        async for event in raw:
            if isinstance(event, CustomEvent) and event.name == EVENT_APPROVAL:
                dialogs.pending.append(ApprovalRequest.model_validate(event.value))
                dialogs.show_next()
                notify("Waiting for tool approval")
                continue
            if isinstance(event, CustomEvent) and event.name == EVENT_QUESTION:
                dialogs.pending.append(TypeAdapter(AskUserRequest).validate_python(event.value))
                dialogs.show_next()
                notify("Waiting for your answer")
                continue
            yield event
    finally:
        await _close_stream(raw)
        dialogs.close()
    if dialogs.error is not None:
        raise dialogs.error
