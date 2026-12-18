"""Pi-style inline slash-command autocomplete popup above the composer."""

from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from textual.content import Content, Span
from textual.widgets import Static

from py_agent.config import PySettings
from py_agent.plugins import (
    PluginContext,
    PluginRegistry,
    PromptHook,
    ToolHeaderRenderer,
    TuiContribution,
)
from py_agent.protocol import SkillSummary

MAX_VISIBLE_SLASH_ITEMS = 8
COMMAND_COL_WIDTH = 24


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


BUILTIN_SLASH_SPECS: tuple[SlashCommandSpec, ...] = (
    SlashCommandSpec("/help", "Show all slash commands"),
    SlashCommandSpec("/new", "Start a fresh session thread"),
    SlashCommandSpec("/sessions", "List persisted sessions and forks"),
    SlashCommandSpec("/resume", "Resume a persisted session", takes_arg=True, usage="/resume <id>"),
    SlashCommandSpec(
        "/fork",
        "Fork the current session into a new branch",
        takes_arg=True,
        usage="/fork [label]",
    ),
    SlashCommandSpec("/tree", "Open the interactive session branch tree"),
    SlashCommandSpec(
        "/queue",
        "Inspect or clear queued follow-ups",
        takes_arg=True,
        usage="/queue [clear]",
    ),
    SlashCommandSpec("/compact", "Compact older tool results in this session"),
    SlashCommandSpec("/skills", "List discovered skills"),
    SlashCommandSpec("/agents", "List active and discovered YAML agent specs"),
    SlashCommandSpec(
        "/model",
        "Show or switch the active model",
        takes_arg=True,
        usage="/model [spec]",
    ),
    SlashCommandSpec(
        "/reasoning",
        "Show or set reasoning effort (off|low|medium|high)",
        takes_arg=True,
        usage="/reasoning [level]",
    ),
    SlashCommandSpec(
        "/theme",
        "List or switch the active Textual theme",
        takes_arg=True,
        usage="/theme [name]",
    ),
    SlashCommandSpec("/clear", "Clear the transcript view"),
    SlashCommandSpec("/quit", "Exit Py"),
)


def resolve_tui_contributions(
    plugins: PluginRegistry | None,
    settings: PySettings,
) -> list[TuiContribution]:
    """Collect typed TUI plugin contributions for the active settings."""
    if plugins is None:
        return []
    raw = plugins.interface_contributions("tui", PluginContext(settings=settings))
    return [item for item in raw if isinstance(item, TuiContribution)]


def collect_status_items(
    contributions: Sequence[TuiContribution],
) -> tuple[Callable[[], str], ...]:
    """Flatten status-bar providers across all TUI plugin contributions."""
    items: list[Callable[[], str]] = []
    for contrib in contributions:
        items.extend(contrib.status_items)
    return tuple(items)


def collect_prompt_hooks(
    contributions: Sequence[TuiContribution],
) -> tuple[PromptHook, ...]:
    """Flatten prompt preprocessor hooks across all TUI plugin contributions."""
    hooks: list[PromptHook] = []
    for contrib in contributions:
        hooks.extend(contrib.prompt_hooks)
    return tuple(hooks)


def collect_tool_renderers(
    contributions: Sequence[TuiContribution],
) -> dict[str, ToolHeaderRenderer]:
    """Build a tool_name -> header renderer map across all TUI plugin contributions."""
    renderers: dict[str, ToolHeaderRenderer] = {}
    for contrib in contributions:
        for entry in contrib.tool_renderers:
            renderers[entry.tool_name] = entry.render_header
    return renderers


def build_slash_command_specs(
    contributions: Sequence[TuiContribution],
    skills: Sequence[SkillSummary] = (),
) -> list[SlashCommandSpec]:
    """Assemble built-in, plugin, and user-invocable skill specs for the inline `/` menu."""
    specs: list[SlashCommandSpec] = list(BUILTIN_SLASH_SPECS)
    for contrib in contributions:
        for cmd in sorted(contrib.commands, key=lambda item: item.name):
            clean_name = f"/{cmd.name.lstrip('/')}"
            specs.append(SlashCommandSpec(clean_name, cmd.description))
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


def filter_slash_commands(
    specs: Sequence[SlashCommandSpec],
    query: str,
) -> list[SlashCommandSpec]:
    """Filter slash commands by prefix first, then substring, matching Pi's popup."""
    cleaned = query.strip().lower()
    if len(cleaned) == 0 or not cleaned.startswith("/"):
        return []
    prefix_matches: list[SlashCommandSpec] = []
    other_matches: list[SlashCommandSpec] = []
    needle = cleaned[1:]
    for spec in specs:
        cmd_body = spec.command[1:].lower()
        if len(needle) == 0 or cmd_body.startswith(needle):
            prefix_matches.append(spec)
        elif needle in cmd_body or needle in spec.description.lower():
            other_matches.append(spec)
    return [*prefix_matches, *other_matches][:MAX_VISIBLE_SLASH_ITEMS]


class SlashCommandMenu(Static):
    """Non-focusable inline popup displaying filtered slash commands above the composer."""

    can_focus = False

    def __init__(self) -> None:
        super().__init__("", id="slash-menu", markup=False)
        self.display = False
        self._all_specs: list[SlashCommandSpec] = list(BUILTIN_SLASH_SPECS)
        self._matches: list[SlashCommandSpec] = []
        self._selected_index = 0

    def set_commands(self, specs: Sequence[SlashCommandSpec]) -> None:
        """Replace the full list of available built-in, plugin, and skill commands."""
        self._all_specs = list(specs)

    @property
    def is_open(self) -> bool:
        """Return True when the menu is visible with at least one matching command."""
        return self.display and len(self._matches) > 0

    @property
    def selected_spec(self) -> SlashCommandSpec | None:
        """Return the currently highlighted SlashCommandSpec, if any."""
        if not self.is_open:
            return None
        return self._matches[self._selected_index]

    def update_filter(self, composer_text: str) -> bool:
        """Filter commands for the current composer text and show/hide the popup."""
        if "\n" in composer_text or " " in composer_text or not composer_text.startswith("/"):
            self.close()
            return False
        matches = filter_slash_commands(self._all_specs, composer_text)
        if len(matches) == 0:
            self.close()
            return False
        self._matches = matches
        self._selected_index = min(self._selected_index, len(matches) - 1)
        self.display = True
        self._render_items()
        return True

    def move_selection(self, delta: int) -> None:
        """Move the highlighted command up (-1) or down (+1) with wrap-around."""
        if not self.is_open:
            return
        self._selected_index = (self._selected_index + delta) % len(self._matches)
        self._render_items()

    def close(self) -> None:
        """Hide the slash menu and clear active matches."""
        self._matches = []
        self._selected_index = 0
        self.display = False

    def _render_items(self) -> None:
        rows: list[Content] = []
        for idx, spec in enumerate(self._matches):
            if idx > 0:
                rows.append(Content("\n"))
            is_selected = idx == self._selected_index
            prefix = "▸ " if is_selected else "  "
            name_col = f"{spec.display_name:<{COMMAND_COL_WIDTH}}"
            name_style = "bold #7aa2f7" if is_selected else "#c0caf5"
            desc_style = "#a9b1d6" if is_selected else "#565f89"
            prefix_style = "bold #e0af68" if is_selected else "#565f89"
            rows.append(
                Content.assemble(
                    Content(prefix, [Span(0, len(prefix), prefix_style)]),
                    Content(name_col, [Span(0, len(name_col), name_style)]),
                    Content(spec.description, [Span(0, len(spec.description), desc_style)]),
                )
            )
        self.update(Content.assemble(*rows))
