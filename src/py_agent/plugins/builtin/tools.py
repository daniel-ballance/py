"""Opt-in extensions for Code Mode and external tools."""

from collections.abc import Mapping, Sequence

lazy from pydantic_ai.capabilities import MCP, AbstractCapability
lazy from pydantic_ai_harness.ask_user import Answerer, AskUser
lazy from pydantic_ai_harness.repair_tool_arguments import RepairToolArguments

from py_agent.config import PySettings
from py_agent.plugins.builtin.web import WebPlugin
from py_agent.plugins.contracts import (
    CoreCapability,
    PluginContext,
    PyPlugin,
    ToolRenderer,
    TuiExtension,
)


def _question_header(_name: str, args: Mapping[str, object]) -> str | None:
    questions = args.get("questions")
    if not isinstance(questions, list) or not questions or not isinstance(questions[0], dict):
        return None
    first = questions[0].get("question")
    if not isinstance(first, str):
        return None
    more = f" (+{len(questions) - 1} more)" if len(questions) > 1 else ""
    return f"Question  {first}{more}"


class AskUserPlugin(PyPlugin):
    name = "ask_user"
    description = "Ask the user multiple-choice questions during interactive turns."

    def interactive_capability(self, ctx: PluginContext, ask: Answerer) -> CoreCapability:
        _ = ctx
        return AskUser(answerer=ask)

    def tui_extension(self, ctx: PluginContext) -> TuiExtension:
        _ = ctx
        return TuiExtension(tool_renderers=[ToolRenderer("ask_user_question", _question_header)])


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


__all__ = [
    "AskUserPlugin",
    "EagerPlugin",
    "McpPlugin",
    "RepairToolArgumentsPlugin",
    "WebPlugin",
    "build_mcp_capabilities",
]
