"""Plugin contracts separating core capabilities from per-interface contributions."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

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


@dataclass(slots=True, frozen=True)
class PluginContext:
    """Trusted context provided to plugins when resolving contributions."""

    settings: PySettings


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


@dataclass(slots=True, frozen=True)
class TuiContribution:
    """Textual TUI extensions supplied lazily by a plugin."""

    commands: tuple[SlashCommand, ...] = ()
    status_items: tuple[Callable[[], str], ...] = ()
    prompt_hooks: tuple[PromptHook, ...] = ()
    tool_renderers: tuple[ToolRenderer, ...] = ()


class PyPlugin(Protocol):
    """Packaging unit contributing both core capabilities and optional interface hooks."""

    @property
    def name(self) -> str:
        """Unique plugin identifier."""
        ...

    def core_capabilities(self, ctx: PluginContext, /) -> Sequence[CoreCapability]:
        """Return Pydantic AI capabilities to attach to the core agent."""
        ...

    def interface_contribution(self, interface: str, ctx: PluginContext, /) -> object | None:
        """Return an interface-specific contribution (for example 'tui'), or None."""
        ...
