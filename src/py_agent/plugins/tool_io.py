"""Full, bounded input and output of nested Code Mode calls, for live clients only.

`CodeCall` rows are saved in snapshots and replayed, so they keep only narrow card fields.
`LiveCall` carries what the user's own live client may show in full. It travels on a separate
AG-UI activity type that nothing saving a turn reads, so replay always shows less than live.
"""

import json
from collections.abc import Mapping
from types import NoneType

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from pydantic.alias_generators import to_camel
from pydantic_ai.messages import BinaryContent, ToolReturn

from py_agent.plugins.tool_activity import MAX_CALL_OUTPUT

MCP_CALL = "mcp_call"
MCP_DISPATCHER = "tool_call"
MAX_IMAGE_BYTES = 1_000_000
MAX_IMAGES = 4
_MAX_DEPTH = 32
_CAMEL = ConfigDict(alias_generator=to_camel, populate_by_name=True, serialize_by_alias=True)
_ANY = TypeAdapter(object)


class LiveImage(BaseModel):
    model_config = _CAMEL

    data: str
    mime_type: str


class LiveCall(BaseModel):
    """One step of a public nested call. Never store it in history, snapshots or the work log."""

    model_config = _CAMEL

    name: str
    input: JsonValue = None
    output: JsonValue = None
    error: str | None = None
    images: list[LiveImage] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def call_target(name: str, args: object) -> tuple[str, object]:
    """Name a call by the tool that actually ran and pass on that tool's own arguments.

    `mcp_call(server, tool, arguments)` becomes `server.tool` with `arguments`. A generic MCP
    dispatcher, a tool named `tool_call` taking only `name` and `arguments`, becomes `server.name`.
    """
    if name != MCP_CALL or not isinstance(args, Mapping):
        return name, args
    server, tool, inner = args.get("server"), args.get("tool"), args.get("arguments") or {}
    if not isinstance(server, str) or not isinstance(tool, str):
        return name, args
    if (
        tool == MCP_DISPATCHER
        and isinstance(inner, Mapping)
        and isinstance(inner.get("name"), str)
        and isinstance(inner.get("arguments", {}), Mapping)
        and inner.keys() <= {"name", "arguments"}
    ):
        return f"{server}.{inner['name']}", inner.get("arguments", {})
    return f"{server}.{tool}", inner


def clip(text: str, *, tail: bool = False) -> str:
    if len(text) <= MAX_CALL_OUTPUT:
        return text
    if tail:
        return "… earlier output omitted\n" + text[-MAX_CALL_OUTPUT:]
    return text[:MAX_CALL_OUTPUT] + "\n… later output omitted"


def bounded(value: JsonValue, *, tail: bool = False) -> JsonValue:
    """Keep structured JSON as JSON when it fits, otherwise send marked, clipped text."""
    if isinstance(value, str):
        return clip(value, tail=tail)
    text = json.dumps(value, ensure_ascii=False)
    return value if len(text) <= MAX_CALL_OUTPUT else clip(text, tail=tail)


def _fallback(value: object) -> str:
    return f"<{type(value).__name__}>"


def _jsonable(value: object) -> object:
    try:
        return _ANY.dump_python(value, mode="json", fallback=_fallback, warnings=False)
    except ValueError, TypeError:
        return _fallback(value)


def _plain(value: object, images: list[BinaryContent], depth: int = 0) -> JsonValue:
    """Convert a result to JSON, collecting images instead of inlining their bytes."""
    if isinstance(value, BinaryContent):
        if value.is_image:
            images.append(value)
        return {"type": "image" if value.is_image else "binary", "mediaType": value.media_type}
    if isinstance(value, (bytes, bytearray)):
        return {"type": "bytes", "size": len(value)}
    if not isinstance(value, (Mapping, list, tuple, str, int, float, bool, NoneType)):
        value = _jsonable(value)
    if depth > _MAX_DEPTH:
        return "…"
    if isinstance(value, Mapping):
        return {str(key): _plain(item, images, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item, images, depth + 1) for item in value]
    return value if isinstance(value, (str, int, float, bool, NoneType)) else _fallback(value)


def started(name: str, args: object) -> LiveCall:
    target, inner = call_target(name, args)
    return LiveCall(name=target, input=bounded(_plain(inner, [])))


def finished(name: str, result: object, *, tail: bool = False) -> LiveCall:
    found: list[BinaryContent] = []
    value = result.return_value if isinstance(result, ToolReturn) else result
    output = bounded(_plain(value, found), tail=tail)
    if isinstance(result, ToolReturn) and result.content is not None:
        _plain(result.content, found)
    images, notes = [], []
    for item in found:
        if len(images) == MAX_IMAGES:
            notes.append(f"{item.media_type} image omitted (more than {MAX_IMAGES} images)")
        elif len(item.data) > MAX_IMAGE_BYTES:
            notes.append(
                f"{item.media_type} image omitted ({len(item.data):,} bytes, "
                f"limit {MAX_IMAGE_BYTES:,})"
            )
        else:
            images.append(LiveImage(data=item.base64, mime_type=item.media_type))
    return LiveCall(name=name, output=output, images=images, notes=notes)


def failed(name: str, error: BaseException) -> LiveCall:
    return LiveCall(name=name, error=clip(str(error)))
