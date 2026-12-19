"""Session ops: model/reasoning sync, reload continuations, clipboard, and external editor."""

import asyncio
import json
import shlex
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ag_ui.core import (
    AssistantMessage,
    MessagesSnapshotEvent,
    ReasoningMessage,
    ToolMessage,
    UserMessage,
)
from textual.app import App
from textual.containers import VerticalScroll

from py_agent.config import is_ssh_session, resolve_external_editor
from py_agent.interfaces.tui.composer import write_system_clipboard
from py_agent.interfaces.tui.slash_menu import SlashCommandMenu
from py_agent.interfaces.tui.sources import mount_sources
from py_agent.interfaces.tui.thinking_view import ThinkingBlock
from py_agent.interfaces.tui.widgets import (
    AssistantMessageView,
    ToolCallCard,
    UserMessageCard,
    format_tool_result_content,
)
from py_agent.plugins import ToolHeaderRenderer
from py_agent.protocol import (
    ModelCatalogEntry,
    ReloadRequest,
    ReloadSummary,
    SessionSummary,
)

RESTART_SENTINEL_PREFIX = "__py_restart__:"
_REASONING_ORDER: tuple[str, ...] = ("off", "minimal", "low", "medium", "high", "xhigh", "max")


def encode_restart_handoff(thread_id: str, continuation: str) -> str:
    """Encode a `self_reload(mode="restart")` exit payload for `py` CLI execv handoff."""
    payload = json.dumps({"thread_id": thread_id, "continuation": continuation}, ensure_ascii=False)
    return f"{RESTART_SENTINEL_PREFIX}{payload}"


def decode_restart_handoff(exit_value: str | None) -> tuple[str, str] | None:
    """Decode a restart exit payload into `(thread_id, continuation)`, or None if normal exit."""
    if exit_value is None or not exit_value.startswith(RESTART_SENTINEL_PREFIX):
        return None
    try:
        parsed = json.loads(exit_value.removeprefix(RESTART_SENTINEL_PREFIX))
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    thread_id = parsed.get("thread_id")
    continuation = parsed.get("continuation")
    if isinstance(thread_id, str) and isinstance(continuation, str) and len(thread_id) > 0:
        return thread_id, continuation
    return None


def clamp_reasoning_label(current: str, allowed: Sequence[str]) -> str:
    """Clamp a reasoning label to the nearest level supported by the newly selected model."""
    if len(allowed) == 0:
        return "off"
    cleaned = current.strip().lower()
    if cleaned in allowed:
        return cleaned
    if cleaned not in _REASONING_ORDER:
        return allowed[0]
    req_idx = _REASONING_ORDER.index(cleaned)
    return min(
        allowed,
        key=lambda cand: abs(
            (_REASONING_ORDER.index(cand) if cand in _REASONING_ORDER else 0) - req_idx
        ),
    )


def lookup_model_reasoning_levels(
    spec: str,
    catalog: Sequence[ModelCatalogEntry],
    fallback: Sequence[str],
) -> tuple[str, ...]:
    """Resolve supported reasoning levels for a model spec from the cached catalog."""
    for entry in catalog:
        if entry.spec == spec:
            return tuple(entry.reasoning_levels)
    return tuple(fallback)


@dataclass(frozen=True, slots=True)
class CompletionCatalog:
    """Bundled completion data pushed into SlashCommandMenu on mount and reload."""

    models: Sequence[ModelCatalogEntry]
    reasoning_levels: Sequence[str]
    available_themes: Sequence[str]
    sessions: Sequence[SessionSummary]
    workspace_files: Sequence[str]


def refresh_slash_completions(
    slash_menu: SlashCommandMenu,
    data: CompletionCatalog,
) -> None:
    """Populate inline argument completions and `@` workspace file suggestions."""
    slash_menu.set_arg_candidates(
        "/model",
        [(m.spec, f"[{m.provider}] {m.model_id}") for m in data.models],
    )
    level_items = [
        *((lvl, f"Set thinking effort to {lvl}") for lvl in data.reasoning_levels),
        ("show", "Show thinking blocks inline"),
        ("hide", "Collapse thinking blocks to 1 line"),
    ]
    slash_menu.set_arg_candidates("/thinking", level_items)
    slash_menu.set_arg_candidates("/reasoning", level_items)
    slash_menu.set_arg_candidates(
        "/theme",
        [(name, "Textual theme") for name in sorted(data.available_themes)],
    )
    slash_menu.set_arg_candidates(
        "/resume",
        [(s.thread_id, s.label or f"{s.run_count} run(s)") for s in data.sessions[:20]],
    )
    slash_menu.set_arg_candidates("/queue", [("clear", "Clear all queued follow-ups")])
    slash_menu.set_workspace_files(data.workspace_files)


def copy_text_to_clipboard(app: App[str | None], text: str) -> None:
    """Copy text via OSC 52 plus local OS clipboard when not in headless/SSH mode."""
    app.copy_to_clipboard(text)
    if not app.is_headless and not is_ssh_session():
        app.call_later(write_system_clipboard, text)


def _create_editor_tempfile(initial_text: str) -> Path:
    with tempfile.NamedTemporaryFile(
        mode="w+",
        suffix=".md",
        prefix="py-prompt-",
        encoding="utf-8",
        delete=False,
    ) as handle:
        handle.write(initial_text)
        return Path(handle.name)


def _read_and_remove_tempfile(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None
    finally:
        path.unlink(missing_ok=True)


async def edit_text_in_external_editor(app: App[str | None], initial_text: str) -> str | None:
    """Suspend the Textual app, edit text in `$VISUAL`/`$EDITOR`, and return updated content."""
    editor_cmd = shlex.split(resolve_external_editor())
    if len(editor_cmd) == 0:
        return None
    tmp_path = await asyncio.to_thread(_create_editor_tempfile, initial_text)
    try:
        with app.suspend():
            proc = await asyncio.create_subprocess_exec(*editor_cmd, str(tmp_path))
            await proc.wait()
    except OSError:
        await asyncio.to_thread(tmp_path.unlink, missing_ok=True)
        return None
    return await asyncio.to_thread(_read_and_remove_tempfile, tmp_path)


def build_reload_continuation_prompt(
    request: ReloadRequest,
    summary: ReloadSummary,
) -> str:
    """Build the post-reload continuation prompt checking expected_tools against active tools."""
    active_tools = {
        *summary.tool_names,
        *summary.nested_tool_names,
        *summary.native_tool_names,
    }
    missing = [name for name in request.expected_tools if name not in active_tools]
    if len(request.expected_tools) == 0:
        availability = "Tool availability was not explicitly checked."
    elif len(missing) > 0:
        availability = f"Expected tools not active: {', '.join(missing)}."
    else:
        availability = "All expected tools are active."
    if summary.deferred_capabilities:
        availability += f" Deferred capabilities: {', '.join(summary.deferred_capabilities)}."
    guidance = (
        "Investigate the missing tools before proceeding. Do not automatically reload again.\n\n"
        if len(missing) > 0
        else "Next: "
    )
    return (
        "Reload complete — conversation preserved. "
        f"({summary.skills_count} skills, {summary.agents_count} agents, "
        f"{summary.models_count} models.) {availability} "
        "Verify behavior explicitly before claiming success.\n\n"
        f"{guidance}{request.continuation}"
    )


def build_reload_failure_prompt(request: ReloadRequest, error: str) -> str:
    """Build a non-retrying recovery prompt when an in-process self_reload fails."""
    return (
        f"Reload failed: {error}\n"
        "Inspect the error and runtime before continuing. "
        "Do not automatically retry the reload.\n\n"
        f"Intended next step (not executed): {request.continuation}"
    )


HELP_BUILTIN_LINES: tuple[str, ...] = (
    "Commands:",
    "  /help                     Show this help message",
    "  /hotkeys                  Show keyboard shortcuts reference",
    "  /model [query]            Open model picker or switch model (Ctrl+L)",
    "  /scoped-models            Configure models for Ctrl+P cycling",
    "  /thinking [level]         Open thinking picker or set effort (Shift+Tab)",
    "  /reasoning [level]        Alias for /thinking",
    "  /new                      Start a fresh session thread",
    "  /resume [thread]          Open session picker or resume a thread",
    "  /name [label]             Show or set a display name for this session",
    "  /session                  Show session stats and token usage",
    "  /sessions                 List persisted sessions and forks",
    "  /fork [label]             Fork the current session into a new branch",
    "  /tree                     Open the interactive session branch tree",
    "  /copy                     Copy the last assistant response to clipboard",
    "  /export [path]            Export session transcript to HTML or Markdown",
    "  /plugins                  Inspect active plugins, sources and diagnostics",
    "  /trust                    Manage local folder trust for future launches",
    "  /reload                   Reload config, skills, agents, plugins, and context",
    "  /queue [clear]            Inspect or clear queued follow-up prompts",
    "  /compact [focus]          Compact conversation history",
    "  /skills                   List discovered skills",
    "  /agents                   List active and discovered YAML agent specs",
    "  /skill:<name> [args]      Invoke a skill with optional arguments",
    "  /theme [name]             List or switch the active Textual theme",
    "  /clear                    Clear the transcript view",
    "  /quit                     Exit Py",
)


def apply_reasoning_command(
    requested: str,
    *,
    current: str,
    allowed: Sequence[str],
    model: str,
) -> tuple[str | None, str, bool]:
    """Validate `/reasoning [level]` against the active model's supported effort levels."""
    if len(allowed) == 0:
        return None, f"Model '{model}' does not support reasoning effort.", True
    supported_list = ", ".join(allowed)
    cleaned = requested.strip().lower()
    if len(cleaned) == 0:
        return None, f"Reasoning effort: {current} (supported: {supported_list})", False
    if cleaned not in allowed:
        return (
            None,
            f"Unsupported reasoning effort '{cleaned}' for {model}. Supported: {supported_list}",
            True,
        )
    return cleaned, f"Switched reasoning effort to: {cleaned}", False


def apply_theme_command(
    requested: str,
    *,
    current: str,
    available: Sequence[str],
) -> tuple[str | None, str, bool]:
    """Validate `/theme [name]` against Textual's registered themes."""
    cleaned = requested.strip()
    names = sorted(available)
    if len(cleaned) == 0:
        return None, f"Current theme: {current}\nAvailable: {', '.join(names)}", False
    if cleaned not in available:
        return None, f"Unknown theme: {cleaned}. Available: {', '.join(names)}", True
    return cleaned, f"Switched theme to: {cleaned}", False


async def hydrate_snapshot_messages(
    transcript: VerticalScroll,
    snapshot: MessagesSnapshotEvent,
    *,
    default_thinking_collapsed: bool = True,
    tool_renderers: Mapping[str, ToolHeaderRenderer] | None = None,
) -> tuple[int, str]:
    """Mount persisted AG-UI messages into transcript, returning `(count, last_assistant_text)`."""
    hydrated_tools: dict[str, ToolCallCard] = {}
    rendered = 0
    last_assistant = ""
    for message in snapshot.messages:
        if isinstance(message, UserMessage):
            text = format_tool_result_content(message.content)
            if len(text.strip()) > 0:
                await transcript.mount(UserMessageCard(text))
                rendered += 1
        elif isinstance(message, ReasoningMessage) and len(message.content.strip()) > 0:
            block = ThinkingBlock(message.content, hidden=default_thinking_collapsed)
            await transcript.mount(block)
            rendered += 1
        elif isinstance(message, AssistantMessage):
            if message.tool_calls is not None:
                for call in message.tool_calls:
                    tool_card = ToolCallCard(
                        call.function.name,
                        call.id,
                        collapsed=True,
                        custom_renderer=(tool_renderers or {}).get(call.function.name),
                    )
                    tool_card.append_args(call.function.arguments)
                    await transcript.mount(tool_card)
                    await tool_card.finalize_args()
                    hydrated_tools[call.id] = tool_card
                    rendered += 1
            if message.content is not None and len(message.content.strip()) > 0:
                last_assistant = message.content
                await transcript.mount(AssistantMessageView(message.content))
                await mount_sources(transcript, message.metadata)
                rendered += 1
        elif (
            isinstance(message, ToolMessage)
            and (found := hydrated_tools.get(message.tool_call_id)) is not None
        ):
            found.set_result(
                message.content, metadata=message.metadata, is_error=message.error is not None
            )
    return rendered, last_assistant


def extract_context_usage(content: dict[str, object]) -> tuple[int | None, float | None]:
    window = content.get("windowTokens")
    resolved_window = window if isinstance(window, int) and window > 0 else None
    fraction = content.get("fraction")
    resolved_fraction = (
        max(0.0, min(1.0, float(fraction))) if isinstance(fraction, (int, float)) else None
    )
    return resolved_window, resolved_fraction
