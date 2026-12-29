"""Plugin contracts separating agent capabilities from per-interface extensions."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from py_agent.config import PySettings
from py_agent.protocol import ModelCatalogEntry, PanelSpec, PanelView, ReloadRequest

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from fastmcp import FastMCP
    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.models import Model
    from pydantic_ai_harness.ask_user import Answerer

    from py_agent.plugins.session import SessionExtension

    type CoreCapability = AbstractCapability[None]
else:
    type CoreCapability = object

type SlashCommandResult = str | None
type SlashCommandHandler = Callable[[str], Awaitable[SlashCommandResult] | SlashCommandResult]
type ReloadHandler = Callable[[ReloadRequest], None]
type PromptHook = Callable[[str], str]
type ToolHeaderRenderer = Callable[[str, Mapping[str, object]], str | None]
type McpFactory = Callable[[], FastMCP]


def _empty_config() -> Mapping[str, object]:
    return MappingProxyType({})


@runtime_checkable
class IndependentSessions(Protocol):
    """Optional model hook for concurrent work requiring its own provider session."""

    def independent_session(self) -> AbstractAsyncContextManager[Model]: ...


@dataclass(slots=True, frozen=True)
class ProviderExtension:
    """Resolve a model ID and optional account profile, with optional catalog and login hooks."""

    prefix: str
    resolve: Callable[[str, str | None], Model | str]
    models: Callable[[bool], Awaitable[Sequence[ModelCatalogEntry]]] | None = None
    status: Callable[[], str] | None = None
    login: Callable[[str | None], Awaitable[str]] | None = None


@dataclass(slots=True, frozen=True)
class AgentServices:
    """Run-specific host services available during agent composition."""

    model: Model | str
    resolve: Callable[[str], Model | str]
    request_reload: ReloadHandler | None = None
    tool_notes: list[str] = field(default_factory=list)
    tool_summaries: dict[str, ToolHeaderRenderer] = field(default_factory=dict)
    reasoning_levels: Callable[[str], tuple[str, ...]] | None = None
    child_capabilities: list[CoreCapability] = field(default_factory=list)
    request_capabilities: list[CoreCapability] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class PluginContext:
    """Trusted runtime context passed to plugins when building capabilities and extensions."""

    settings: PySettings
    config: Mapping[str, object] = field(default_factory=_empty_config)

    agent: AgentServices | None = None
    session: SessionExtension | None = None
    skill_dirs: tuple[Path, ...] = ()
    agent_dirs: tuple[Path, ...] = ()
    mcp_factories: Callable[[], Mapping[str, McpFactory]] = dict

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
    compact: bool = False

    def __call__(self, name: str, args: Mapping[str, object]) -> str | None:
        return self.render_header(name, args)


@dataclass(frozen=True, slots=True)
class TuiActivity:
    """Public lifecycle metadata only. Never include prompts, replies or credentials."""

    state: Literal["idle", "working", "blocked"]
    model: str
    session_id: str | None
    session_model: str
    effort: str


class ActivitySink(Protocol):
    """Receive the current TUI state without blocking the event loop."""

    def update(self, activity: TuiActivity) -> None: ...
    async def close(self) -> None: ...


class TuiExtension:
    """Immutable Textual TUI extension accepting lists or tuples cleanly."""

    __slots__ = ("_activity", "_commands", "_prompt_hooks", "_status_items", "_tool_renderers")

    def __init__(
        self,
        *,
        activity: ActivitySink | None = None,
        commands: Sequence[SlashCommand] = (),
        status_items: Sequence[Callable[[], str]] = (),
        prompt_hooks: Sequence[PromptHook] = (),
        tool_renderers: Sequence[ToolRenderer] = (),
    ) -> None:
        self._activity = activity
        self._commands = tuple(commands)
        self._status_items = tuple(status_items)
        self._prompt_hooks = tuple(prompt_hooks)
        self._tool_renderers = tuple(tool_renderers)

    @property
    def activity(self) -> ActivitySink | None:
        return self._activity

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
    - `panel` and `session_panel(ctx, thread_id, argument)` for runtime commands and badges
    - `tui_extension(ctx)` for client commands, status badges, prompt hooks, and tool renderers
    - `interface_extension(interface, ctx)` for custom interfaces beyond `"tui"`
    - `resource_root` for bundled `skills/` and `agents/` directories
    - `skill_dirs` / `agent_dirs` for additional or nonstandard resource locations
    - `turn_only_hooks = True` when request hooks only add to a turn, such as listing skills.
      Otherwise they also run for compaction and specialist subagents, so redaction can't be skipped
    - `mcp_servers` to supply named, lazy FastMCP factories for the MCP plugin
    """

    name: str = ""
    description: str = ""
    panel: PanelSpec | None = None
    eager_code_mode: bool = False
    turn_only_hooks: bool = False
    resource_root: Path | None = None
    skill_dirs: Sequence[Path] = ()
    agent_dirs: Sequence[Path] = ()
    mcp_servers: Mapping[str, McpFactory] = MappingProxyType({})

    @property
    def native_capabilities(self) -> tuple[type[CoreCapability], ...]:
        """Capability classes whose tools stay callable outside Code Mode."""
        return ()

    async def session_panel(self, ctx: PluginContext, thread_id: str, argument: str) -> PanelView:
        """Read or update this thread's panel when `panel` is declared."""
        raise NotImplementedError

    def session_extension(self, ctx: PluginContext) -> SessionExtension | None:
        """Bind optional checkpoint and context hooks to this runtime."""
        _ = ctx
        return None

    def provider(self, ctx: PluginContext) -> ProviderExtension | None:
        """Contribute an optional model provider, scoped to this plugin's settings."""
        _ = ctx
        return None

    def agent_capability(self, ctx: PluginContext) -> CoreCapability | None:
        """Return an optional Pydantic AI `AbstractCapability` to attach to the agent."""
        _ = ctx
        return None

    def interactive_capability(self, ctx: PluginContext, ask: Answerer) -> CoreCapability | None:
        """Contribute a native capability only to a turn with an interactive client."""
        _ = ctx, ask
        return None

    def agent_capabilities(self, ctx: PluginContext) -> Sequence[CoreCapability]:
        """Contribute multiple capabilities, or use the single-capability hook."""
        capability = self.agent_capability(ctx)
        return () if capability is None else (capability,)

    def tui_extension(self, ctx: PluginContext) -> TuiExtension | None:
        """Return optional Textual TUI extensions (commands, badges, hooks, renderers)."""
        _ = ctx
        return None

    def interface_extension(self, interface: str, ctx: PluginContext) -> object | None:
        """Return an extension for `interface` (dispatches `'tui'` to `tui_extension`)."""
        if interface == "tui":
            return self.tui_extension(ctx)
        return None
