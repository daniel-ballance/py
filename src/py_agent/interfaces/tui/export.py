"""Session stats formatting, hotkeys reference, and HTML/Markdown session export helpers."""

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape as html_escape
from pathlib import Path
from typing import TypedDict, Unpack

from ag_ui.core import (
    AssistantMessage,
    DeveloperMessage,
    Message,
    MessagesSnapshotEvent,
    ReasoningMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)

from py_agent.interfaces.tui.chrome import (
    format_context_line,
    format_token_count,
    shorten_workspace_path,
)
from py_agent.interfaces.tui.model_choices import model_details
from py_agent.interfaces.tui.tool_card import format_tool_result_content
from py_agent.protocol import BackgroundCompactionStats, ModelCatalogEntry
from py_agent.protocol.sources import source_text

_HTML_STYLES = """
body {
  background: #1a1b26; color: #c0caf5; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  max-width: 960px; margin: 2rem auto; padding: 0 1.25rem; line-height: 1.55;
}
header { border-bottom: 1px solid #292e42; padding-bottom: 1rem; margin-bottom: 1.5rem; }
h1 { color: #7aa2f7; font-size: 1.35rem; margin: 0 0 0.4rem 0; }
.meta { color: #787c99; font-size: 0.9rem; }
.card { border-radius: 6px; padding: 0.9rem 1.1rem; margin-bottom: 1rem; }
.role { font-weight: 700; font-size: 0.85rem; margin-bottom: 0.4rem; text-transform: uppercase; }
.user { background: #242d4c; border-left: 3px solid #7aa2f7; }
.assistant { background: #1f2335; border-left: 3px solid #9ece6a; }
.reasoning { background: #1f2335; border-left: 3px solid #565f89; color: #a9b1d6; }
.tool { background: #222436; border-left: 3px solid #e0af68; }
.tool-error { background: #2d1b24; border-left: 3px solid #f7768e; }
.system { background: #1f2335; border-left: 3px solid #bb9af7; color: #a9b1d6; }
pre { white-space: pre-wrap; word-break: break-word; margin: 0.4rem 0 0 0; }
summary { cursor: pointer; color: #787c99; }
"""


@dataclass(frozen=True, slots=True)
class SessionStatsContext:
    """Snapshot of session metadata, token accounting, and tool availability for `/session`."""

    thread_id: str
    label: str | None
    workspace: str
    db_path: str
    model: str
    reasoning: str
    agent_name: str
    completed_turns: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    context_used: int | None
    context_window: int | None
    tool_names: Sequence[str] = ()
    nested_tool_names: Sequence[str] = ()
    native_tool_names: Sequence[str] = ()
    tool_notes: Sequence[str] = ()
    deferred_capabilities: Sequence[str] = ()
    background_compaction: BackgroundCompactionStats | None = None
    tools_pending: bool = False
    selection: ModelCatalogEntry | None = None
    fast_requested: bool = False


class SessionExportOptions(TypedDict, total=False):
    """Optional keyword arguments accepted by `write_session_export`."""

    label: str | None
    destination: str


def format_session_stats(ctx: SessionStatsContext) -> str:
    """Render a concise Pi-style `/session` status summary."""
    has_label = ctx.label is not None and len(ctx.label) > 0
    session_label = f"{ctx.thread_id} ({ctx.label})" if has_label else ctx.thread_id
    token_parts = [
        f"in {format_token_count(ctx.input_tokens)}",
        f"out {format_token_count(ctx.output_tokens)}",
        f"total {format_token_count(ctx.input_tokens + ctx.output_tokens)}",
    ]
    if ctx.cached_tokens > 0:
        token_parts.append(f"cached {format_token_count(ctx.cached_tokens)}")
    tools_text = (
        f"{len(ctx.tool_names)} ({', '.join(ctx.tool_names)})" if ctx.tool_names else "none"
    )
    if ctx.tools_pending:
        tools_text = "Pending first request with this model"
    reasoning_text = f" · thinking: {ctx.reasoning}" if ctx.reasoning else ""
    lines = [
        f"Session:   {session_label}",
        f"Workspace: {shorten_workspace_path(ctx.workspace)}",
        f"Database:  {shorten_workspace_path(ctx.db_path)}",
        f"Model:     {ctx.model}{reasoning_text}",
        f"Agent:     {ctx.agent_name}",
        f"Turns:     {ctx.completed_turns}",
        f"Tokens:    {' · '.join(token_parts)}",
        f"Context:   {format_context_line(ctx.context_used, ctx.context_window)}",
        f"Tools:     {tools_text}",
    ]
    if ctx.selection and (details := model_details(ctx.selection, fast=ctx.fast_requested)):
        lines.insert(4, "Options:   " + details.replace("\n", "\n           "))
    if (bg := ctx.background_compaction) is not None:
        lines.append(
            f"Background compaction: {bg.state} · applied {bg.applied}"
            f" · discarded {bg.discarded} · in {format_token_count(bg.input_tokens)}"
            f" · out {format_token_count(bg.output_tokens)}"
        )
    if ctx.tools_pending:
        return "\n".join(lines)
    for title, names in (
        ("Code Mode", ctx.nested_tool_names),
        ("Native tools", ctx.native_tool_names),
        ("Deferred", ctx.deferred_capabilities),
    ):
        if names:
            lines.append(f"{title}: {', '.join(names)}")
    lines.extend(ctx.tool_notes)
    return "\n".join(lines)


_HOTKEY_SECTIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "App",
        (
            ("Ctrl+C (2x)", "Exit Py"),
            ("Esc", "Cancel active run"),
            ("Shift+Tab", "Cycle thinking / reasoning effort"),
            ("Ctrl+P / Shift+Ctrl+P", "Cycle scoped models forward / backward"),
            ("Ctrl+L", "Open model picker / clear transcript"),
            ("Ctrl+N", "Start a new session"),
        ),
    ),
    (
        "Composer & Readline",
        (
            ("Enter", "Submit prompt or slash command"),
            ("Shift+Enter / Alt+Enter", "Insert newline"),
            ("Ctrl+A / Ctrl+E", "Move to start / end of line"),
            ("Ctrl+W", "Delete previous word"),
            ("Ctrl+U / Ctrl+K", "Kill to line start / end"),
            ("Up / Down", "Navigate prompt history"),
            ("Tab", "Autocomplete slash command"),
        ),
    ),
    (
        "Model & Thinking Modals",
        (
            ("Up / Down / PgUp / PgDn", "Navigate list while searching"),
            ("Enter", "Select highlighted model or thinking level"),
            ("Ctrl+S", "Select and save as default"),
            ("Tab", "Toggle Scoped-only vs All models"),
            ("Esc", "Close modal"),
        ),
    ),
    (
        "Scoped Models Modal",
        (
            ("Enter / Space", "Toggle highlighted model in cycle"),
            ("Ctrl+A / Ctrl+X", "Enable all / clear all visible models"),
            ("Ctrl+P", "Toggle all models for highlighted provider"),
            ("Alt+Up / Alt+Down", "Reorder enabled model in cycle"),
            ("Ctrl+S", "Save scoped cycle order"),
            ("Esc", "Cancel without saving"),
        ),
    ),
    (
        "Session Picker",
        (
            ("Up / Down / PgUp / PgDn", "Navigate sessions while searching"),
            ("Enter", "Resume highlighted session"),
            ("Ctrl+R", "Inline rename highlighted session"),
            ("Ctrl+D", "Delete highlighted session (inactive only)"),
            ("Ctrl+S", "Cycle sort order (recent / runs / name)"),
            ("Ctrl+N", "Toggle named-only filter"),
            ("Esc", "Cancel rename or close modal"),
        ),
    ),
)


def format_hotkeys_reference() -> str:
    """Return a clean categorized `/hotkeys` reference table for Py's TUI."""
    lines: list[str] = ["Py Keyboard Shortcuts"]
    for title, bindings in _HOTKEY_SECTIONS:
        lines.append("")
        lines.append(title)
        lines.extend(f"  {key:<24} {desc}" for key, desc in bindings)
    return "\n".join(lines)


def _html_card(css_class: str, heading: str, body: str) -> str:
    return (
        f'<section class="card {css_class}">'
        f'<div class="role">{html_escape(heading)}</div>'
        f"<pre>{html_escape(body)}</pre></section>"
    )


def _render_html_message(message: Message) -> list[str]:
    if isinstance(message, UserMessage):
        return [_html_card("user", "User", format_tool_result_content(message.content))]
    if isinstance(message, ReasoningMessage):
        escaped = html_escape(message.content)
        block = (
            '<section class="card reasoning"><details><summary>Thinking</summary>'
            f"<pre>{escaped}</pre></details></section>"
        )
        return [block]
    if isinstance(message, AssistantMessage):
        blocks: list[str] = []
        if message.tool_calls is not None:
            blocks.extend(
                _html_card("tool", f"Tool Call · {call.function.name}", call.function.arguments)
                for call in message.tool_calls
            )
        if message.content is not None and len(message.content) > 0:
            blocks.append(
                _html_card(
                    "assistant", "Assistant", message.content + source_text(message.metadata)
                )
            )
        return blocks
    if isinstance(message, ToolMessage):
        cls = "tool-error" if message.error is not None else "tool"
        rendered = format_tool_result_content(message.content)
        body = rendered if message.error is None else f"{message.error}\n{rendered}"
        return [_html_card(cls, f"Tool Result · {message.tool_call_id}", body)]
    if isinstance(message, (SystemMessage, DeveloperMessage)):
        return [_html_card("system", message.role, message.content or "")]
    return []


def export_session_html(
    snapshot: MessagesSnapshotEvent,
    *,
    thread_id: str,
    model: str,
    label: str | None = None,
) -> str:
    """Render a standalone dark-themed HTML transcript with full HTML escaping."""
    has_label = label is not None and len(label) > 0
    title_raw = f"{label} ({thread_id})" if has_label else thread_id
    title = html_escape(title_raw)
    meta_parts = [f"Thread: {html_escape(thread_id)}", f"Model: {html_escape(model)}"]
    if label is not None and len(label) > 0:
        meta_parts.append(f"Label: {html_escape(label)}")
    sections: list[str] = []
    for message in snapshot.messages:
        sections.extend(_render_html_message(message))
    body = "\n".join(sections) if sections else '<p class="meta">No messages recorded.</p>'
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>Py Session — {title}</title>\n"
        f"<style>{_HTML_STYLES}</style>\n</head>\n<body>\n"
        f"<header><h1>Py Session — {title}</h1>"
        f'<div class="meta">{" · ".join(meta_parts)}</div></header>\n'
        f"<main>\n{body}\n</main>\n</body>\n</html>\n"
    )


def _render_md_message(message: Message) -> list[str]:
    if isinstance(message, UserMessage):
        return [f"## User\n\n{format_tool_result_content(message.content)}"]
    if isinstance(message, ReasoningMessage):
        return [f"### Thinking\n\n{message.content}"]
    if isinstance(message, AssistantMessage):
        blocks: list[str] = []
        if message.tool_calls is not None:
            blocks.extend(
                f"### Tool Call: `{call.function.name}`\n\n```json\n{call.function.arguments}\n```"
                for call in message.tool_calls
            )
        if message.content is not None and len(message.content) > 0:
            blocks.append(f"## Assistant\n\n{message.content}{source_text(message.metadata)}")
        return blocks
    if isinstance(message, ToolMessage):
        rendered = format_tool_result_content(message.content)
        body = rendered if message.error is None else f"Error: {message.error}\n{rendered}"
        return [f"### Tool Result (`{message.tool_call_id}`)\n\n```\n{body}\n```"]
    if isinstance(message, (SystemMessage, DeveloperMessage)):
        return [f"## {message.role.title()}\n\n{message.content or ''}"]
    return []


def export_session_markdown(
    snapshot: MessagesSnapshotEvent,
    *,
    thread_id: str,
    model: str,
    label: str | None = None,
) -> str:
    """Render a clean Markdown transcript from a session MessagesSnapshotEvent."""
    has_label = label is not None and len(label) > 0
    heading = f"{label} ({thread_id})" if has_label else thread_id
    lines = [
        f"# Py Session: {heading}",
        "",
        f"- **Thread**: `{thread_id}`",
        f"- **Model**: `{model}`",
    ]
    if label is not None and len(label) > 0:
        lines.append(f"- **Label**: {label}")
    blocks: list[str] = []
    for message in snapshot.messages:
        blocks.extend(_render_md_message(message))
    if blocks:
        lines.append("")
        lines.extend(f"{block}\n" for block in blocks)
    return "\n".join(lines).rstrip() + "\n"


def write_session_export(
    workspace: Path,
    snapshot: MessagesSnapshotEvent,
    *,
    thread_id: str,
    model: str,
    **options: Unpack[SessionExportOptions],
) -> Path:
    """Write a session transcript as Markdown (`.md`) or standalone HTML (default)."""
    label = options.get("label")
    destination = options.get("destination", "").strip()
    if len(destination) == 0:
        safe_id = thread_id.replace("/", "_").replace("\\", "_")
        target = workspace / ".py" / "exports" / f"{safe_id}.html"
    else:
        raw_path = Path(destination).expanduser()
        target = raw_path if raw_path.is_absolute() else workspace / raw_path
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".md":
        rendered = export_session_markdown(snapshot, thread_id=thread_id, model=model, label=label)
    else:
        rendered = export_session_html(snapshot, thread_id=thread_id, model=model, label=label)
    target.write_text(rendered, encoding="utf-8")
    return target
