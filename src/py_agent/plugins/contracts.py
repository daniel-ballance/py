"""Plugin contracts separating agent capabilities from per-interface extensions."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from py_agent.config import PySettings

if TYPE_CHECKING:
    from pydantic_ai.capabilities import AbstractCapability

    type CoreCapability = AbstractCapability[None]
else:
    type CoreCapability = object

type SlashCommandResult = str | None
type SlashCommandHandler = Callable[[str], Awaitable[SlashCommandResult] | SlashCommandResult]
type PromptHook = Callable[[str], str]
type ToolHeaderRenderer = Callable[[str, Mapping[str, object]], str | None]


def _empty_config() -> Mapping[str, object]:
    return MappingProxyType({})


@dataclass(slots=True, frozen=True)
class PluginContext:
    """Trusted runtime context passed to plugins when building capabilities and extensions."""

    settings: PySettings
    config: Mapping[str, object] = field(default_factory=_empty_config)

    @property
    def workspace(self) -> Path:
        """Return the resolved workspace directory."""
        return self.settings.resolved_workspace


@dataclass(slots=True, frozen=True)
class SlashCommand:
    """Custom slash command contributed by a plugin to an interactive interface."""

    name: str
    description: str
    handler: SlashCommandHandler


@dataclass(slots=True, frozen=True)
class ToolRenderer:
    """Custom single- or multi-line tool card header renderer supplied by a plugin."""

    tool_name: str
    render_header: ToolHeaderRenderer


class TuiExtension:
    """Immutable Textual TUI extension accepting lists or tuples cleanly."""

    __slots__ = ("_commands", "_prompt_hooks", "_status_items", "_tool_renderers")

    def __init__(
        self,
        *,
        commands: Sequence[SlashCommand] = (),
        status_items: Sequence[Callable[[], str]] = (),
        prompt_hooks: Sequence[PromptHook] = (),
        tool_renderers: Sequence[ToolRenderer] = (),
    ) -> None:
        self._commands = tuple(commands)
        self._status_items = tuple(status_items)
        self._prompt_hooks = tuple(prompt_hooks)
        self._tool_renderers = tuple(tool_renderers)

    @property
    def commands(self) -> tuple[SlashCommand, ...]:
        """Return slash commands contributed by this extension."""
        return self._commands

    @property
    def status_items(self) -> tuple[Callable[[], str], ...]:
        """Return footer badge callbacks contributed by this extension."""
        return self._status_items

    @property
    def prompt_hooks(self) -> tuple[PromptHook, ...]:
        """Return prompt preprocessor hooks contributed by this extension."""
        return self._prompt_hooks

    @property
    def tool_renderers(self) -> tuple[ToolRenderer, ...]:
        """Return custom tool-card header renderers contributed by this extension."""
        return self._tool_renderers


class PyPlugin:
    """Base class for Py plugins pairing a Pydantic AI capability with interface extensions.

    Subclass `PyPlugin`, set `name`, and override only the hooks you need:
    - `agent_capability(ctx)` for tools/instructions/hooks via Pydantic AI `AbstractCapability`
    - `tui_extension(ctx)` for TUI commands, status badges, prompt hooks, and tool renderers
    - `interface_extension(interface, ctx)` for custom interfaces beyond `"tui"`
    - `skill_dirs` / `agent_dirs` to bundle companion `SKILL.md` skills or YAML agents
    """

    name: str = ""
    description: str = ""
    skill_dirs: Sequence[Path] = ()
    agent_dirs: Sequence[Path] = ()

    def agent_capability(self, ctx: PluginContext) -> CoreCapability | None:
        """Return an optional Pydantic AI `AbstractCapability` to attach to the agent."""
        _ = ctx
        return None

    def tui_extension(self, ctx: PluginContext) -> TuiExtension | None:
        """Return optional Textual TUI extensions (commands, badges, hooks, renderers)."""
        _ = ctx
        return None

    def interface_extension(self, interface: str, ctx: PluginContext) -> object | None:
        """Return an extension for `interface` (dispatches `'tui'` to `tui_extension`)."""
        if interface == "tui":
            return self.tui_extension(ctx)
        return None
