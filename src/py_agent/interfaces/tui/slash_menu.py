"""Pi-style inline slash-command autocomplete popup above the composer."""

from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from textual.content import Content, Span
from textual.widgets import Static

from py_agent.config import PySettings
from py_agent.interfaces.tui.file_index import extract_at_token, fuzzy_filter_paths
from py_agent.plugins import (
    PluginRegistry,
    PromptHook,
    ToolHeaderRenderer,
    TuiExtension,
)
from py_agent.protocol import SkillSummary

MAX_VISIBLE_SLASH_ITEMS = 8
COMMAND_COL_WIDTH = 24
_CompletionKind = Literal["command", "arg", "file"]


@dataclass(slots=True, frozen=True)
class SlashCommandSpec:
    """Single command entry shown in the live-filtering slash popup."""

    command: str
    description: str
    takes_arg: bool = False
    usage: str = ""

    @property
    def display_name(self) -> str:
        """Return display label including optional argument placeholder."""
        return self.usage if len(self.usage) > 0 else self.command


@dataclass(slots=True, frozen=True)
class _CompletionItem:
    kind: _CompletionKind
    label: str
    description: str
    value: str
    spec: SlashCommandSpec | None = None


BUILTIN_SLASH_SPECS: tuple[SlashCommandSpec, ...] = (
    SlashCommandSpec("/help", "Show all slash commands"),
    SlashCommandSpec("/new", "Start a fresh session thread"),
    SlashCommandSpec("/sessions", "List persisted sessions and forks"),
    SlashCommandSpec("/session", "Show current session details and token stats"),
    SlashCommandSpec("/name", "Rename the current session", takes_arg=True, usage="/name <label>"),
    SlashCommandSpec("/resume", "Resume a persisted session", takes_arg=True, usage="/resume <id>"),
    SlashCommandSpec(
        "/fork", "Fork the current session into a new branch", takes_arg=True, usage="/fork [label]"
    ),
    SlashCommandSpec("/tree", "Open the interactive session branch tree"),
    SlashCommandSpec(
        "/queue", "Inspect or clear queued follow-ups", takes_arg=True, usage="/queue [clear]"
    ),
    SlashCommandSpec(
        "/compact", "Compact conversation history", takes_arg=True, usage="/compact [focus]"
    ),
    SlashCommandSpec("/skills", "List discovered skills"),
    SlashCommandSpec("/agents", "List active and discovered YAML agent specs"),
    SlashCommandSpec(
        "/model", "Open model picker or switch model", takes_arg=True, usage="/model [spec]"
    ),
    SlashCommandSpec("/scoped-models", "Configure models for Ctrl+P cycling"),
    SlashCommandSpec(
        "/thinking",
        "Open thinking level picker or set effort",
        takes_arg=True,
        usage="/thinking [level]",
    ),
    SlashCommandSpec(
        "/reasoning",
        "Show or set reasoning effort (off|low|medium|high)",
        takes_arg=True,
        usage="/reasoning [level]",
    ),
    SlashCommandSpec(
        "/theme", "List or switch the active Textual theme", takes_arg=True, usage="/theme [name]"
    ),
    SlashCommandSpec("/copy", "Copy last assistant response to clipboard"),
    SlashCommandSpec(
        "/export",
        "Export session transcript to HTML or Markdown",
        takes_arg=True,
        usage="/export [path]",
    ),
    SlashCommandSpec("/hotkeys", "Show keyboard shortcuts reference"),
    SlashCommandSpec("/plugins", "Inspect active plugins, sources and diagnostics"),
    SlashCommandSpec("/trust", "Manage local folder trust for future launches"),
    SlashCommandSpec("/reload", "Reload config, plugins, skills, models, and agent"),
    SlashCommandSpec("/clear", "Clear the transcript view"),
    SlashCommandSpec("/quit", "Exit Py"),
)


def resolve_tui_contributions(
    plugins: PluginRegistry | None, settings: PySettings
) -> list[TuiExtension]:
    """Collect typed TUI plugin extensions for the active settings."""
    if plugins is None:
        return []
    return plugins.tui_extensions(settings)


def collect_status_items(contributions: Sequence[TuiExtension]) -> tuple[Callable[[], str], ...]:
    """Flatten status-bar providers across all TUI plugin extensions."""
    return tuple(item for contrib in contributions for item in contrib.status_items)


def collect_prompt_hooks(contributions: Sequence[TuiExtension]) -> tuple[PromptHook, ...]:
    """Flatten prompt preprocessor hooks across all TUI plugin extensions."""
    return tuple(hook for contrib in contributions for hook in contrib.prompt_hooks)


def collect_tool_renderers(
    contributions: Sequence[TuiExtension],
) -> dict[str, ToolHeaderRenderer]:
    """Build a tool_name -> header renderer map across all TUI plugin extensions."""
    return {entry.tool_name: entry for contrib in contributions for entry in contrib.tool_renderers}


def build_slash_command_specs(
    contributions: Sequence[TuiExtension],
    skills: Sequence[SkillSummary] = (),
    *,
    skills_enabled: bool = True,
) -> list[SlashCommandSpec]:
    """Assemble built-in, plugin, and user-invocable skill specs for the inline `/` menu."""
    specs = [spec for spec in BUILTIN_SLASH_SPECS if skills_enabled or spec.command != "/skills"]
    for contrib in contributions:
        specs.extend(
            SlashCommandSpec(f"/{cmd.name.lstrip('/')}", cmd.description)
            for cmd in sorted(contrib.commands, key=lambda item: item.name)
        )
    specs.extend(
        SlashCommandSpec(
            f"/skill:{skill.name}",
            skill.description or f"Invoke skill {skill.name}",
            takes_arg=True,
            usage=f"/skill:{skill.name} [args]",
        )
        for skill in sorted(skills, key=lambda item: item.name)
        if skill.user_invocable
    )
    return specs


def format_queue_notice(queued_prompts: Iterable[tuple[str, str]]) -> str:
    """Format queued follow-up prompts for `/queue` inspection."""
    items = list(queued_prompts)
    if len(items) == 0:
        return "Follow-up queue is empty."
    lines = ["Queued follow-up prompts:"]
    lines.extend(f"  {idx}. {display}" for idx, (_prompt, display) in enumerate(items, start=1))
    return "\n".join(lines)


def apply_queue_command(queued_prompts: deque[tuple[str, str]], *, clear: bool) -> str:
    """Clear or format the follow-up queue and return the notice text."""
    if clear:
        count = len(queued_prompts)
        queued_prompts.clear()
        return f"Cleared {count} queued follow-up prompt(s)."
    return format_queue_notice(queued_prompts)


def filter_slash_commands(specs: Sequence[SlashCommandSpec], query: str) -> list[SlashCommandSpec]:
    """Filter slash commands by prefix first, then substring, matching Pi's popup."""
    cleaned = query.strip().lower()
    if len(cleaned) == 0 or not cleaned.startswith("/"):
        return []
    prefix_matches: list[SlashCommandSpec] = []
    other_matches: list[SlashCommandSpec] = []
    needle = cleaned[1:]
    for spec in specs:
        cmd_body = spec.command[1:].lower()
        if cmd_body == needle:
            prefix_matches.insert(0, spec)
        elif cmd_body.startswith(needle):
            prefix_matches.append(spec)
        elif needle in cmd_body or needle in spec.description.lower():
            other_matches.append(spec)
    return [*prefix_matches, *other_matches][:MAX_VISIBLE_SLASH_ITEMS]


def _filter_arg_candidates(
    candidates: Sequence[tuple[str, str]], query: str
) -> list[_CompletionItem]:
    needle = query.strip().lower()
    prefix_matches: list[_CompletionItem] = []
    other_matches: list[_CompletionItem] = []
    for value, description in candidates:
        lower_val = value.lower()
        item = _CompletionItem(kind="arg", label=value, description=description, value=value)
        if len(needle) == 0 or lower_val.startswith(needle):
            prefix_matches.append(item)
        elif needle in lower_val or needle in description.lower():
            other_matches.append(item)
    return [*prefix_matches, *other_matches][:MAX_VISIBLE_SLASH_ITEMS]


class SlashCommandMenu(Static):
    """Non-focusable inline popup for slash commands, arguments, and @file mentions."""

    can_focus = False

    def __init__(self) -> None:
        super().__init__("", id="slash-menu", markup=False)
        self.display = False
        self._all_specs: list[SlashCommandSpec] = list(BUILTIN_SLASH_SPECS)
        self._arg_candidates: dict[str, tuple[tuple[str, str], ...]] = {}
        self._workspace_files: list[str] = []
        self._items: list[_CompletionItem] = []
        self._mode: _CompletionKind | None = None
        self._selected_index = 0

    def set_commands(self, specs: Sequence[SlashCommandSpec]) -> None:
        """Replace the full list of available built-in, plugin, and skill commands."""
        self._all_specs = list(specs)

    def set_arg_candidates(self, command: str, candidates: Sequence[tuple[str, str]]) -> None:
        """Register (value, description) argument completion candidates for a slash command."""
        self._arg_candidates[f"/{command.lstrip('/').lower()}"] = tuple(candidates)

    def set_workspace_files(self, paths: Sequence[str]) -> None:
        """Provide scanned workspace-relative file paths for @file fuzzy completion."""
        self._workspace_files = list(paths)

    @property
    def is_open(self) -> bool:
        """Return True when the menu is visible with at least one matching item."""
        return self.display and len(self._items) > 0

    @property
    def selected_spec(self) -> SlashCommandSpec | None:
        """Return the currently highlighted SlashCommandSpec when in command mode."""
        return self._items[self._selected_index].spec if self.is_open else None

    def _open_items(self, mode: _CompletionKind, items: list[_CompletionItem]) -> bool:
        if len(items) == 0:
            self.close()
            return False
        if self._mode != mode or self._items != items:
            self._selected_index = 0
        self._mode = mode
        self._items = items
        self._selected_index = min(self._selected_index, len(items) - 1)
        self.display = True
        self._render_items()
        return True

    def update_filter(self, composer_text: str, *, cursor_offset: int | None = None) -> bool:
        """Filter commands, command arguments, or @file mentions and show/hide the popup."""
        if "\n" not in composer_text and composer_text.startswith("/"):
            if " " not in composer_text:
                items = [
                    _CompletionItem(
                        "command", spec.display_name, spec.description, spec.command, spec
                    )
                    for spec in filter_slash_commands(self._all_specs, composer_text)
                ]
                return self._open_items("command", items)
            head, arg_query = composer_text.split(" ", maxsplit=1)
            candidates = self._arg_candidates.get(head.lower(), ())
            if len(candidates) > 0:
                return self._open_items("arg", _filter_arg_candidates(candidates, arg_query))

        offset = len(composer_text) if cursor_offset is None else cursor_offset
        at_token = extract_at_token(composer_text, offset)
        if at_token is not None and len(self._workspace_files) > 0:
            paths = fuzzy_filter_paths(
                self._workspace_files, at_token[2], limit=MAX_VISIBLE_SLASH_ITEMS
            )
            items = [_CompletionItem("file", f"@{path}", "", path) for path in paths]
            return self._open_items("file", items)

        self.close()
        return False

    def apply_selection(
        self, composer_text: str, *, cursor_offset: int | None = None
    ) -> tuple[str, bool] | None:
        """Return (new_text, should_submit) for the currently selected completion item."""
        if not self.is_open:
            return None
        item = self._items[self._selected_index]
        if item.kind == "command":
            takes_arg = item.spec is not None and item.spec.takes_arg
            return (f"{item.value} ", False) if takes_arg else (item.value, True)
        if item.kind == "arg":
            head = composer_text.split(" ", maxsplit=1)[0]
            return (f"{head} {item.value}", True)
        offset = len(composer_text) if cursor_offset is None else cursor_offset
        at_token = extract_at_token(composer_text, offset)
        if at_token is None:
            return None
        start, end, _query = at_token
        return (f"{composer_text[:start]}@{item.value} {composer_text[end:]}", False)

    def move_selection(self, delta: int) -> None:
        """Move the highlighted item up (-1) or down (+1) with wrap-around."""
        if not self.is_open:
            return
        self._selected_index = (self._selected_index + delta) % len(self._items)
        self._render_items()

    def close(self) -> None:
        """Hide the popup and clear active completion items."""
        self._items = []
        self._mode = None
        self._selected_index = 0
        self.display = False

    def _render_items(self) -> None:
        rows: list[Content] = []
        for idx, item in enumerate(self._items):
            if idx > 0:
                rows.append(Content("\n"))
            is_selected = idx == self._selected_index
            prefix = "▸ " if is_selected else "  "
            has_desc = len(item.description) > 0
            if has_desc and len(item.label) < COMMAND_COL_WIDTH:
                name_col = f"{item.label:<{COMMAND_COL_WIDTH}}"
            else:
                name_col = f"{item.label} " if has_desc else item.label
            name_style = "bold #7aa2f7" if is_selected else "#c0caf5"
            desc_style = "#a9b1d6" if is_selected else "#565f89"
            prefix_style = "bold #e0af68" if is_selected else "#565f89"
            parts = [
                Content(prefix, [Span(0, len(prefix), prefix_style)]),
                Content(name_col, [Span(0, len(name_col), name_style)]),
            ]
            if has_desc:
                parts.append(
                    Content(item.description, [Span(0, len(item.description), desc_style)])
                )
            rows.append(Content.assemble(*parts))
        self.update(Content.assemble(*rows))
