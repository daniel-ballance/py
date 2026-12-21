"""A separate, deny-by-default prompt for a concrete tool call."""

import json
from collections.abc import Mapping
from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static

from py_agent.interfaces.tui.chrome.indicators import styled
from py_agent.interfaces.tui.keys.hotkeys import picker_hint
from py_agent.interfaces.tui.tools.format import render_edit_or_write
from py_agent.protocol import ApprovalReply, ApprovalRequest


def approval_body(tool: str, arguments: Mapping[str, object]) -> Content:
    """Show what will change: a diff for edits, the command for shells, JSON otherwise."""
    if tool in {"edit_file", "write_file"}:
        body = render_edit_or_write(tool, dict(arguments), expanded=True)
        if body is not None and len(body) > 0:
            return body
    command = arguments.get("command")
    if isinstance(command, str) and command.strip():
        rest = {k: v for k, v in arguments.items() if k != "command"}
        line = styled(f"$ {command.strip()}", "bold #c0caf5")
        if not rest:
            return line
        return Content.assemble(line, Content("\n"), Content(json.dumps(rest, indent=2)))
    return Content(json.dumps(dict(arguments), indent=2))


class ApprovalDialog(ModalScreen[ApprovalReply]):
    """Never interpret tool arguments as markup or an answer as blanket consent."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "deny", "Deny", priority=True),
    ]

    def __init__(self, request: ApprovalRequest) -> None:
        super().__init__()
        self.request = request

    def compose(self) -> ComposeResult:
        request = self.request
        agent = request.agent
        if request.child_id is not None:
            agent = f"{agent} · child {request.child_id[:8]}"
        choices = ["Deny", "Allow once"]
        if request.remember_subject is not None:
            scope = "command" if "command" in request.arguments else "tool on this path"
            choices.append(f"Allow this {scope} for this conversation")
        with Vertical(id="approval-dialog"):
            yield Static(
                f"Approve {request.tool}?  ·  {agent}", classes="modal-title", markup=False
            )
            with VerticalScroll():
                yield Static(request.reason, markup=False)
                if request.remember_subject is not None:
                    yield Static(f"Remember for · {request.remember_subject!r}", markup=False)
                yield Static(
                    approval_body(request.tool, request.arguments),
                    id="approval-args",
                    markup=False,
                )
            yield OptionList(*choices)
            yield Input(placeholder="Deny with feedback", max_length=4096)
            yield Static(
                picker_hint("Enter choose · Tab feedback · Esc deny"),
                classes="modal-hint",
                markup=False,
            )

    def on_mount(self) -> None:
        options = self.query_one(OptionList)
        options.highlighted = 0
        options.focus()

    def action_deny(self) -> None:
        self.dismiss(ApprovalReply(id=self.request.id, decision="deny"))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(
            ApprovalReply(id=self.request.id, decision="deny", feedback=event.value.strip())
        )

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_index == 0:
            self.action_deny()
        elif event.option_index == 1:
            self.dismiss(ApprovalReply(id=self.request.id, decision="allow"))
        elif self.request.remember_subject is not None:
            self.dismiss(ApprovalReply(id=self.request.id, decision="remember"))
