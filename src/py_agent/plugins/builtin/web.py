"""Provider-hosted web tools with optional, programmable local equivalents."""

from collections.abc import Mapping, Sequence
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
lazy from pydantic_ai import RunContext, Tool
lazy from pydantic_ai.capabilities import Citations, Toolset, WebFetch, WebSearch
lazy from pydantic_ai.common_tools.duckduckgo import duckduckgo_search_tool
lazy from pydantic_ai.common_tools.web_fetch import web_fetch_tool
lazy from pydantic_ai.models import Model, ModelRequestParameters
lazy from pydantic_ai.native_tools import AbstractNativeTool, WebFetchTool, WebSearchTool
lazy from pydantic_ai.tools import ToolDefinition
lazy from pydantic_ai.toolsets import FunctionToolset

from py_agent.plugins.contracts import (
    CoreCapability,
    PluginContext,
    PyPlugin,
    ToolRenderer,
    TuiExtension,
)

MAX_HEADER_CHARS = 100
WEB_TOOLS = ("web_search", "web_fetch")

type Domain = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\s/:?#@]+$")
]
type Domains = Annotated[list[Domain], Field(min_length=1)]


class WebOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    search: bool = True
    fetch: bool = True
    native: bool = True
    local: bool = True
    allowed_domains: Domains | None = None
    blocked_domains: Domains | None = None

    @property
    def restricted(self) -> bool:
        return self.allowed_domains is not None or self.blocked_domains is not None

    @model_validator(mode="after")
    def validate_selection(self) -> Self:
        if not self.native and not self.local:
            msg = "Enable native or local under [plugins.web], or disable the web plugin."
            raise ValueError(msg)
        if not self.search and not self.fetch:
            msg = "Enable search or fetch under [plugins.web], or disable the web plugin."
            raise ValueError(msg)
        if self.allowed_domains is not None and self.blocked_domains is not None:
            msg = "Set only one of allowed_domains and blocked_domains under [plugins.web]."
            raise ValueError(msg)
        if self.search and self.restricted and not self.native:
            msg = "Local search cannot apply domain filters. Enable native or set search = false."
            raise ValueError(msg)
        return self


def _native_tools(options: WebOptions) -> list[AbstractNativeTool]:
    tools: list[AbstractNativeTool] = []
    if options.native and options.search:
        tools.append(
            WebSearchTool(
                optional=True,
                allowed_domains=options.allowed_domains,
                blocked_domains=options.blocked_domains,
            )
        )
    if options.native and options.fetch:
        tools.append(
            WebFetchTool(
                optional=True,
                allowed_domains=options.allowed_domains,
                blocked_domains=options.blocked_domains,
            )
        )
    return tools


def _local_tools(options: WebOptions, ctx: PluginContext) -> list[Tool[None]]:
    tools: list[Tool[None]] = []
    missing = []
    if options.search and not options.restricted:
        try:
            tools.append(duckduckgo_search_tool())
        except ImportError:
            missing.append("search")
    if options.fetch:
        try:
            tools.append(
                web_fetch_tool(
                    allowed_domains=options.allowed_domains, blocked_domains=options.blocked_domains
                )
            )
        except ImportError:
            missing.append("fetch")
    if missing:
        msg = (
            f"Local web {' and '.join(missing)} unavailable. "
            "Install the web extra or run `uv run --extra web py`."
        )
        if not options.native:
            raise ValueError(msg)
        if ctx.agent is not None:
            ctx.agent.tool_notes.append(msg)
    return tools


def _code_mode_tools(tools: list[Tool[None]], native: list[AbstractNativeTool]) -> Toolset[None]:
    """Resolve fallback before Harness partitions tools, retaining the local return schemas."""

    async def select(
        ctx: RunContext[None], definitions: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        if not native or not isinstance(ctx.model, Model):
            return definitions
        _, params = ctx.model.prepare_request(None, ModelRequestParameters(native_tools=native))
        selected = {tool.unique_id for tool in params.native_tools}
        return [definition for definition in definitions if definition.name not in selected]

    local = FunctionToolset[None](tools, id="py_web")
    names = (
        {"web_search": "duckduckgo_search"}
        if any(t.name == "duckduckgo_search" for t in tools)
        else {}
    )
    return Toolset(local.renamed(names).prepared(select))


def web_header(name: str, args: Mapping[str, object]) -> str:
    label, key = ("Search", "query") if name == "web_search" else ("Fetch", "url")
    value = args.get(key)
    if not isinstance(value, str) and isinstance(action := args.get("action"), dict):
        value = action.get(key)
    if not isinstance(value, str):
        return label
    text = " ".join(value.split())
    return f"{label}  {text[:MAX_HEADER_CHARS]}" + ("…" if len(text) > MAX_HEADER_CHARS else "")


class WebPlugin(PyPlugin):
    name = "web"
    description = "Native web search and fetch with Code Mode fallback."

    def agent_capabilities(self, ctx: PluginContext) -> Sequence[CoreCapability]:
        options = WebOptions.model_validate(ctx.config)
        caps: list[CoreCapability] = [Citations()]
        native = _native_tools(options)
        for tool in native:
            if isinstance(tool, WebSearchTool):
                caps.append(WebSearch(native=tool, local=False))
            elif isinstance(tool, WebFetchTool):
                caps.append(WebFetch(native=tool, local=False))
        if options.local and (local := _local_tools(options, ctx)):
            caps.append(_code_mode_tools(local, native))
            if ctx.agent is not None:
                ctx.agent.tool_summaries.update(dict.fromkeys(WEB_TOOLS, web_header))
        return caps

    def tui_extension(self, ctx: PluginContext) -> TuiExtension:
        _ = ctx
        return TuiExtension(
            tool_renderers=[ToolRenderer(name, web_header, compact=True) for name in WEB_TOOLS]
        )
