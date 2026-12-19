"""Opt-in extensions for Code Mode and external tools."""

from collections.abc import Sequence
from typing import TypedDict

from pydantic import BaseModel, ConfigDict
lazy from pydantic_ai.capabilities import MCP, AbstractCapability, Citations, WebFetch, WebSearch
lazy from pydantic_ai.native_tools import WebFetchTool, WebSearchTool
lazy from pydantic_ai_harness.repair_tool_arguments import RepairToolArguments

from py_agent.config import PySettings
from py_agent.plugins.contracts import CoreCapability, PluginContext, PyPlugin


class EagerPlugin(PyPlugin):
    name = "eager"
    description = "Run streamed code before generation finishes, including side effects."
    eager_code_mode = True


class RepairToolArgumentsPlugin(PyPlugin):
    name = "repair_tool_arguments"
    description = "Repair malformed JSON arguments before tool validation."

    def agent_capability(self, ctx: PluginContext) -> CoreCapability:
        _ = ctx
        return RepairToolArguments()


class _DomainFilters(TypedDict):
    allowed_domains: list[str] | None
    blocked_domains: list[str] | None


class _WebOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    search: bool = True
    fetch: bool = True
    local: bool = False
    allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None


class WebPlugin(PyPlugin):
    name = "web"
    description = "Native web search and fetch with optional local fallback."

    def agent_capabilities(self, ctx: PluginContext) -> Sequence[CoreCapability]:
        options = _WebOptions.model_validate(ctx.config)
        caps: list[CoreCapability] = [Citations()]
        filters: _DomainFilters = {
            "allowed_domains": options.allowed_domains,
            "blocked_domains": options.blocked_domains,
        }
        if options.search:
            caps.append(
                WebSearch(
                    native=WebSearchTool(optional=True, **filters), local=options.local, **filters
                )
            )
        if options.fetch:
            caps.append(
                WebFetch(
                    native=WebFetchTool(optional=True, **filters), local=options.local, **filters
                )
            )
        return caps


class McpPlugin(PyPlugin):
    name = "mcp"
    description = "Configured MCP servers."

    def agent_capabilities(self, ctx: PluginContext) -> Sequence[CoreCapability]:
        return build_mcp_capabilities(ctx.settings)


def build_mcp_capabilities(settings: PySettings) -> list[AbstractCapability[None]]:
    """Build configured MCP capabilities from PySettings.mcp_servers."""
    mcp_caps: list[AbstractCapability[None]] = []
    for name, cfg in sorted(settings.mcp_servers.items()):
        prefix = cfg.tool_prefix if cfg.tool_prefix is not None else name
        mcp_caps.append(
            MCP(
                url=cfg.url,
                id=f"mcp_{name}",
                headers=cfg.headers if len(cfg.headers) > 0 else None,
                allowed_tools=cfg.allowed_tools,
                tool_prefix=prefix,
                defer_loading=cfg.defer_loading,
                native=cfg.native,
                local=cfg.local,
            )
        )
    return mcp_caps
