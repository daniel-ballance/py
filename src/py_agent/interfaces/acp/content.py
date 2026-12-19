"""Translate ACP input without fetching arbitrary resources or expanding injected mentions."""

import base64
from collections.abc import Sequence
from html import escape
from pathlib import Path

from acp import RequestError
from acp.experimental.v2 import schema as acp
from ag_ui.core import DataSource
from pydantic import ValidationError

from py_agent.config import McpServerConfig
from py_agent.interfaces.acp.config import Controls
from py_agent.plugins.workspace_files import referenced_paths
from py_agent.protocol import RunRequest, parse_reasoning_level
from py_agent.protocol.models import MAX_REFERENCES

type Block = (
    acp.TextContentBlock
    | acp.ImageContentBlock
    | acp.ResourceContentBlock
    | acp.EmbeddedResourceContentBlock
    | acp.AudioContentBlock
    | acp.OtherContentBlock
)

type Server = acp.StdioMcpServer | acp.HttpMcpServer | acp.AcpMcpServer | acp.OtherMcpServer


def mcp_configs(servers: Sequence[Server] | None) -> dict[str, McpServerConfig]:
    try:
        return _configs(servers or ())
    except ValidationError as exc:
        raise RequestError(-32602, "Invalid ACP MCP server configuration.") from exc


def _configs(servers: Sequence[Server]) -> dict[str, McpServerConfig]:
    configs: dict[str, McpServerConfig] = {}
    for server in servers:
        if not isinstance(server, (acp.StdioMcpServer, acp.HttpMcpServer)):
            raise RequestError(-32602, "Py supports stdio and HTTP MCP servers.")
        if server.name in configs:
            raise RequestError(-32602, "Duplicate MCP server name.")
        if isinstance(server, acp.StdioMcpServer):
            configs[server.name] = McpServerConfig(
                command=server.command,
                args=server.args or [],
                env={item.name: item.value for item in server.env or ()},
            )
        else:
            configs[server.name] = McpServerConfig.model_validate(
                {
                    "url": str(server.url),
                    "headers": {item.name: item.value for item in server.headers or ()},
                }
            )
    return configs


def _link(uri: str, root: Path) -> str:
    if not uri.startswith("file:"):
        return uri
    try:
        path = Path.from_uri(uri).resolve().relative_to(root)
    except (ValueError, OSError) as exc:
        raise RequestError(-32602, "File reference outside the session workspace.") from exc
    return path.as_posix()


def _image(block: acp.ImageContentBlock) -> DataSource:
    try:
        if block.mime_type.startswith("image/") and base64.b64decode(block.data, validate=True):
            return DataSource(value=block.data, mime_type=block.mime_type)
    except ValueError as exc:
        raise RequestError(-32602, "Invalid base64 image.") from exc
    raise RequestError(-32602, "Expected a nonempty image.")


def make_request(controls: Controls, prompt: Sequence[Block], *, message_id: str) -> RunRequest:
    text: list[str] = []
    files: list[str] = []
    images: list[DataSource] = []
    for block in prompt:
        match block:
            case acp.TextContentBlock(text=value):
                text.append(value)
                files.extend(referenced_paths(value))
            case acp.ResourceContentBlock(uri=uri):
                ref = _link(str(uri), Path(controls.info.workspace))
                if uri.scheme == "file":
                    files.append(ref)
                    ref = f"@{ref}"
                text.append(ref)
            case acp.EmbeddedResourceContentBlock(resource=acp.TextResourceContents() as data):
                text.append(f'<resource uri="{escape(str(data.uri))}">\n{data.text}\n</resource>')
            case acp.ImageContentBlock():
                images.append(_image(block))
            case _:
                raise RequestError(
                    -32602, "Unsupported ACP content. Use text, images or text resources."
                )
    body = "\n".join(text)
    if not body.strip() and not images:
        raise RequestError(-32602, "Empty prompt.")
    try:
        return RunRequest(
            thread_id=controls.info.thread_id,
            prompt=body,
            user_message_id=message_id,
            images=tuple(images),
            file_references=tuple(dict.fromkeys(files))[:MAX_REFERENCES],
            model_override=controls.override,
            reasoning_effort=parse_reasoning_level(controls.effort),
            fast_mode=controls.fast,
            interactive=True,
        )
    except ValidationError as exc:
        raise RequestError(-32602, "Invalid prompt or file reference.") from exc
