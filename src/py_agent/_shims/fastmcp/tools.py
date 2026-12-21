"""SHIM(fastmcp): Bind an async handler to a dynamically defined bridge tool.

FastMCP's Tool base class validates fields via Pydantic, so the bridge needs an untyped
slot for its handler.

Remove when: review-by: 2027-06-01
"""

from collections.abc import Awaitable, Callable
from typing import Any

lazy from fastmcp.tools import Tool, ToolResult
lazy from mcp.types import ImageContent, TextContent

type BridgedToolOutput = tuple[str, tuple[tuple[str, str], ...], bool]


def create_bridged_fastmcp_tool(
    *,
    name: str,
    description: str,
    parameters: dict[str, object],
    handler: Callable[[str, dict[str, object]], Awaitable[BridgedToolOutput]],
) -> Tool:
    """Construct a FastMCP Tool delegating to a suspended async handler.

    The handler returns text, `(media_type, base64)` images, and whether the call failed.
    """

    class _DynamicBridgedTool(Tool):
        _handler: Any = None

        async def run(self, arguments: dict[str, Any]) -> ToolResult:
            content, images, is_error = await self._handler(self.name, arguments)
            blocks: list[TextContent | ImageContent] = [TextContent(type="text", text=content)]
            blocks.extend(
                ImageContent(type="image", data=data, mime_type=media_type)
                for media_type, data in images
            )
            return ToolResult(
                content=blocks,
                meta={"is_error": True} if is_error else None,
                is_error=is_error,
            )

    tool = _DynamicBridgedTool(name=name, description=description, parameters=parameters)
    object.__setattr__(tool, "_handler", handler)
    return tool
