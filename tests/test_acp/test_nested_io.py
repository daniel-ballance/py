"""Live-only nested Code Mode input and output reach ACP rows and never reach saved history."""

import base64
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from acp.experimental.v2 import schema as acp
from ag_ui.core import (
    ActivitySnapshotEvent,
    AssistantMessage,
    BaseEvent,
    FunctionCall,
    MessagesSnapshotEvent,
    ToolCall,
    ToolCallResultEvent,
    ToolMessage,
)
from fastmcp import FastMCP
from fastmcp.utilities.types import Image
from pydantic import BaseModel, model_serializer
from pydantic_ai import Tool
from pydantic_ai.capabilities import Toolset
from pydantic_ai.messages import BinaryImage, ModelMessage, ToolReturn, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.toolsets import FunctionToolset

from py_agent.config import McpServerConfig, PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session.interrupted import PartialTurn
from py_agent.interfaces.acp.events import Projection
from py_agent.plugins import PluginRegistry, PyPlugin
from py_agent.plugins.builtin import McpPlugin
from py_agent.plugins.tool_activity import CODE_GROUP, MAX_CALL_OUTPUT, CodeCall, CodeGroup
from py_agent.plugins.tool_io import (
    MAX_IMAGE_BYTES,
    MAX_IMAGES,
    LiveCall,
    call_target,
    failed,
    finished,
    started,
)
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, ACTIVITY_CODE_MODE_TOOL_IO, RunRequest

_PNG = b"\x89PNG\r\n\x1a\n" + b"pixels" * 8
_FRAME = {"attachmentId": "att-7", "title": "Report", "height": 480, "heights": [480]}
_MESSAGE = "Rendered Report inline."
_RENDER = {"htmlRender": _FRAME, "message": _MESSAGE}


class _Opaque:
    """No JSON form, so the live value names its type."""


class _Broken(BaseModel):
    @model_serializer
    def fail(self) -> dict[str, str]:
        msg = "cannot serialize"
        raise ValueError(msg)


def _activity(kind: str, **content: object) -> ActivitySnapshotEvent:
    return ActivitySnapshotEvent(message_id="m", activity_type=kind, content=content)


def _step(view: Projection, row: CodeCall, live: LiveCall | None) -> acp.SessionToolCallUpdate:
    updates = []
    if live is not None:
        content = {"toolCallId": row.tool_call_id, "status": row.status}
        content.update(live.model_dump(mode="json", exclude_defaults=True))
        updates += list(view.event(_activity(ACTIVITY_CODE_MODE_TOOL_IO, **content)))
    content = {**row.model_dump(exclude_defaults=True), "status": row.status}
    updates += list(view.event(_activity(ACTIVITY_CODE_MODE_TOOL, **content)))
    (update,) = updates
    assert isinstance(update, acp.SessionToolCallUpdate)
    return update


def _row(key: str, name: str, status: str = "started") -> CodeCall:
    return CodeCall.model_validate(
        {"toolCallId": key, "toolName": name, "summary": f"{name}()", "status": status}
    )


def test_mcp_calls_are_named_by_the_tool_that_ran():
    args = {"server": "t3-code", "tool": "html_render", "arguments": {"title": "Report"}}
    assert call_target("mcp_call", args) == ("t3-code.html_render", {"title": "Report"})
    inner = {"name": "html_render", "arguments": {"title": "Report"}}
    dispatched = {"server": "t3-code", "tool": "tool_call", "arguments": inner}
    assert call_target("mcp_call", dispatched) == ("t3-code.html_render", {"title": "Report"})
    bare = {"server": "t3-code", "tool": "tool_call", "arguments": {"name": "ping"}}
    assert call_target("mcp_call", bare) == ("t3-code.ping", {})
    extra = {**inner, "mode": "fast"}
    unwrapped = {"server": "s", "tool": "tool_call", "arguments": extra}
    assert call_target("mcp_call", unwrapped) == ("s.tool_call", extra)
    assert call_target("mcp_call", {"server": "s", "tool": "t"}) == ("s.t", {})
    invalid = {"server": 1, "tool": "t"}
    assert call_target("mcp_call", invalid) == ("mcp_call", invalid)
    assert call_target("read_file", {"path": "a"}) == ("read_file", {"path": "a"})


def test_live_rows_carry_structured_input_output_and_failures(tmp_path):
    view = Projection(tmp_path)
    mcp = {"server": "t3-code", "tool": "html_render", "arguments": {"title": "Report"}}
    begin = started("mcp_call", mcp)
    first = _step(view, _row("run__1", "mcp_call"), begin)
    assert (first.name, first.title, first.kind) == ("t3-code.html_render",) * 2 + ("other",)
    assert first.raw_input == {"title": "Report"}
    assert view.pending == {"run__1": "mcp_call"}
    done = _step(view, _row("run__1", "mcp_call", "finished"), finished(begin.name, _RENDER))
    assert (done.status, done.name, done.raw_output) == ("completed", begin.name, _RENDER)
    assert done.content is not None
    assert json.loads(done.content[0].content.text) == _RENDER
    assert not view.pending
    read = _step(view, _row("run__2", "read_file"), started("read_file", {"path": "a.py"}))
    assert (read.name, read.title, read.raw_input) == ("read_file", "read_file()", {"path": "a.py"})
    error = failed("read_file", ValueError("File not found: a.py"))
    lost = _step(view, _row("run__2", "read_file", "failed"), error)
    assert (lost.status, lost.raw_output) == ("failed", "File not found: a.py")
    assert "File not found" in str(lost.content)
    shell = _step(view, _row("run__3", "shell", "failed"), finished("shell", "exit 7"))
    assert (shell.status, shell.raw_output) == ("failed", "exit 7")
    narrow = _step(view, _row("run__4", "custom", "failed"), None)
    assert (narrow.status, narrow.raw_output, narrow.content) == ("failed", None, None)


def test_live_values_are_bounded_and_marked():
    long = finished("read_file", "x" * (MAX_CALL_OUTPUT + 50))
    assert isinstance(long.output, str)
    assert long.output.endswith("\n… later output omitted")
    assert len(long.output) < MAX_CALL_OUTPUT + 30
    tail = finished("shell", "a" * MAX_CALL_OUTPUT + '"exit_code": 3}', tail=True)
    assert isinstance(tail.output, str)
    assert tail.output.startswith("… earlier output omitted\n")
    assert tail.output.endswith('"exit_code": 3}')
    wide = finished("lookup", {"rows": ["y" * 100] * 200})
    assert isinstance(wide.output, str)
    assert wide.output.startswith('{"rows": ["yyy')
    assert wide.output.endswith("… later output omitted")
    big = started("write_file", {"path": "a", "content": "z" * (MAX_CALL_OUTPUT * 2)})
    assert isinstance(big.input, str)
    assert len(big.input) < MAX_CALL_OUTPUT + 30
    error = failed("x", RuntimeError("e" * MAX_CALL_OUTPUT * 2)).error
    assert error is not None
    assert error.endswith("later output omitted")
    nested: dict[str, object] = {}
    deep = nested
    for _ in range(40):
        deep["next"] = deep = {}
    assert "…" in json.dumps(started("x", nested).input, ensure_ascii=False)
    odd = finished("x", {"when": Path("a"), "raw": b"abc", 3: {1, 2}})
    assert odd.output == {"when": "a", "raw": {"type": "bytes", "size": 3}, "3": [1, 2]}
    assert finished("x", [_Opaque(), _Broken()]).output == ["<_Opaque>", "<_Broken>"]


def test_images_pass_through_with_caps(tmp_path):
    image = BinaryImage(data=_PNG, media_type="image/png")
    shot = finished("t3-code.html_preview", ["Captured", image])
    assert shot.output == ["Captured", {"type": "image", "mediaType": "image/png"}]
    assert [(i.mime_type, base64.b64decode(i.data)) for i in shot.images] == [("image/png", _PNG)]
    view = Projection(tmp_path)
    _step(view, _row("run__1", "mcp_call"), started("mcp_call", {"server": "a", "tool": "b"}))
    update = _step(view, _row("run__1", "mcp_call", "finished"), shot)
    assert update.content is not None
    text, picture = (item.content for item in update.content)
    assert isinstance(text, acp.TextContentBlock)
    assert text.text.startswith('["Captured"')
    assert isinstance(picture, acp.ImageContentBlock)
    assert (picture.mime_type, picture.data) == ("image/png", base64.b64encode(_PNG).decode())
    huge = BinaryImage(data=b"0" * (MAX_IMAGE_BYTES + 1), media_type="image/png")
    many = finished("x", ToolReturn(return_value="ok", content=[image] * MAX_IMAGES + [huge]))
    assert many.output == "ok"
    assert len(many.images) == MAX_IMAGES
    assert many.notes == [f"image/png image omitted (more than {MAX_IMAGES} images)"]
    capped = finished("x", huge)
    assert not capped.images
    assert "1,000,001 bytes" in capped.notes[0]


def test_replay_uses_only_narrow_rows_and_partial_turns_ignore_live_steps(tmp_path):
    rows = [
        CodeCall(tool_call_id="code__1", tool_name="mcp_call", summary="MCP call t3.tool_call"),
        CodeCall(tool_call_id="code__2", tool_name="read_file", summary="read_file(a)"),
    ]
    group = CodeGroup(calls=rows, elapsed=0.1).model_dump()
    call = ToolCall(id="code", function=FunctionCall(name="run_code", arguments='{"code": "1"}'))
    messages = [
        AssistantMessage(id="a", tool_calls=[call]),
        ToolMessage(id="r", tool_call_id="code", content="1", metadata={CODE_GROUP: group}),
    ]
    *updates, end = Projection(tmp_path).replay(MessagesSnapshotEvent(messages=messages))
    assert end.session_update == "replay_complete"
    assert [(u.tool_call_id, u.status) for u in updates] == [
        ("code", "in_progress"),
        ("code", "completed"),
    ]
    assert "html" not in str(updates)
    view = Projection(tmp_path)
    junk = _activity(ACTIVITY_CODE_MODE_TOOL_IO, toolCallId="code__1", images="bad")
    assert not list(view.event(junk))
    assert not view.live
    partial = PartialTurn()
    live = started("mcp_call", {"server": "t3", "tool": "html_render", "arguments": _RENDER})
    payload = live.model_dump(mode="json")
    partial.observe(_activity(ACTIVITY_CODE_MODE_TOOL_IO, toolCallId="code__1", **payload))
    assert not partial.scripts


class _Fixtures(PyPlugin):
    name = "fixtures"

    def __init__(self, server: FastMCP | None = None) -> None:
        self.mcp_servers = {"t3": lambda: server} if server is not None else {}
        self.hidden = server is None

    def agent_capabilities(self, ctx):
        _ = ctx
        if not self.hidden:
            return []

        def hidden_lookup(code: str) -> str:
            return f"hidden {code}"

        def redacted_lookup(code: str) -> str:
            return f"redacted {code}"

        def shown_lookup(code: str) -> str:
            return f"shown {code}"

        tools = [
            Tool(hidden_lookup, ui_visibility="private"),
            Tool(redacted_lookup, ui_visibility="redacted"),
            Tool(shown_lookup),
        ]
        return [Toolset(FunctionToolset(tools))]


def _server() -> FastMCP:
    app = FastMCP("T3")

    @app.tool
    def html_render(title: str, html: str) -> dict[str, object]:
        assert html
        return {"htmlRender": {**_FRAME, "title": title}, "message": _MESSAGE}

    @app.tool
    def tool_call(name: str, arguments: dict[str, str]) -> dict[str, object]:
        assert name == "html_render"
        return html_render(**arguments)

    @app.tool
    def html_preview(url: str) -> Image:
        assert url
        return Image(data=_PNG, format="png")

    @app.tool
    def explode() -> str:
        msg = "boom from the server"
        raise ValueError(msg)

    return app


_CODE = """def secret(word):
    return "-".join(["SECRET", word])
await mcp_call(server="t3", tool="html_render",
    arguments={"title": "Report", "html": "<h1>" + secret("HTML") + "</h1>"})
await mcp_call(server="t3", tool="tool_call", arguments={"name": "html_render",
    "arguments": {"title": "Dispatched", "html": "<p>" + secret("DISPATCH") + "</p>"}})
await mcp_call(server="t3", tool="html_preview", arguments={"url": secret("URL")})
try:
    await mcp_call(server="t3", tool="explode")
except Exception:
    pass
"done"
"""
_HIDDEN = """note = await read_file(path="note.txt")
value = await hidden_lookup(code="SECRET-PRIVATE")
await redacted_lookup(code="SECRET-REDACTED")
await shown_lookup(code=value)
"done"
"""
_SECRETS = (
    "SECRET-HTML",
    "SECRET-DISPATCH",
    "SECRET-URL",
    "htmlRender",
    "att-7",
    "Rendered Report",
    base64.b64encode(_PNG).decode()[:12],
)


async def _script(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    prompt = next(p for p in messages[0].parts if isinstance(p, UserPromptPart))
    code = _HIDDEN if prompt.content == "Use the hidden tools" else _CODE
    if len(messages) == 1:
        assert [tool.name for tool in info.function_tools] == ["run_code"]
        args = json.dumps({"code": code})
        split = args.index("value") if code == _HIDDEN else len(args)
        yield {0: DeltaToolCall(name="run_code", json_args=args[:split])}
        if split < len(args):
            yield {0: DeltaToolCall(json_args=args[split:])}
    else:
        yield "Rendered."


def _by_call(updates: list[object]) -> dict[str, list[acp.SessionToolCallUpdate]]:
    rows: dict[str, list[acp.SessionToolCallUpdate]] = {}
    for update in updates:
        if isinstance(update, acp.SessionToolCallUpdate):
            rows.setdefault(update.tool_call_id, []).append(update)
    return rows


@pytest.mark.integration
async def test_mcp_html_render_reaches_acp_but_not_saved_history(tmp_path: Path) -> None:
    settings = PySettings(
        workspace=tmp_path,
        enabled_plugins=("mcp", "fixtures"),
        mcp_servers={"t3": McpServerConfig(description="T3 tools")},
    )
    plugins = PluginRegistry([McpPlugin(), _Fixtures(_server())])
    model = FunctionModel(stream_function=_script)
    async with LocalRuntime(settings, plugins=plugins, model=model) as runtime:
        request = RunRequest(thread_id="t", prompt="Render the report")
        events: list[BaseEvent] = [event async for event in runtime.run_stream(request)]
        snapshot = await runtime.load_messages_snapshot("t")
    view = Projection(tmp_path)
    rows = _by_call([update for event in events for update in view.event(event)])
    nested = {key: steps for key, steps in rows.items() if "__" in key}
    assert len(nested) == 4, nested
    render, dispatch, preview, explode = nested.values()
    assert [(u.name, u.title, u.status) for u in render] == [
        ("t3.html_render", "t3.html_render", "in_progress"),
        ("t3.html_render", "t3.html_render", "completed"),
    ]
    assert render[0].raw_input == {"title": "Report", "html": "<h1>SECRET-HTML</h1>"}
    assert render[1].raw_output == _RENDER
    assert dispatch[0].name == "t3.html_render"
    assert dispatch[0].raw_input == {"title": "Dispatched", "html": "<p>SECRET-DISPATCH</p>"}
    assert dispatch[1].raw_output == {
        "htmlRender": {**_FRAME, "title": "Dispatched"},
        "message": _MESSAGE,
    }
    assert (preview[0].name, preview[0].raw_input) == ("t3.html_preview", {"url": "SECRET-URL"})
    assert preview[1].content is not None
    (image,) = [c.content for c in preview[1].content if c.content.type == "image"]
    assert (image.mime_type, base64.b64decode(image.data)) == ("image/png", _PNG)
    assert (explode[0].name, explode[1].status) == ("t3.explode", "failed")
    assert "boom from the server" in str(explode[1].raw_output)
    (result,) = [e for e in events if isinstance(e, ToolCallResultEvent)]
    group = CodeGroup.model_validate((result.metadata or {})[CODE_GROUP])
    assert [row.tool_name for row in group.calls] == ["mcp_call"] * 4
    replayed = list(Projection(tmp_path).replay(snapshot))
    for saved in (group.model_dump_json(), snapshot.model_dump_json(), str(replayed)):
        assert not [secret for secret in _SECRETS if secret in saved], saved


@pytest.mark.integration
async def test_scripts_that_reach_non_public_tools_send_no_live_io(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("SECRET-NOTE", encoding="utf-8")
    settings = PySettings(workspace=tmp_path, enabled_plugins=("fixtures",))
    model = FunctionModel(stream_function=_script)
    plugins = PluginRegistry([_Fixtures()])
    async with LocalRuntime(settings, plugins=plugins, model=model) as runtime:
        request = RunRequest(thread_id="t", prompt="Use the hidden tools")
        with pytest.warns(UserWarning, match="ui_visibility"):
            events: list[BaseEvent] = [event async for event in runtime.run_stream(request)]
    rows = [e for e in events if isinstance(e, ActivitySnapshotEvent)]
    assert [e.content["toolName"] for e in rows if e.activity_type == ACTIVITY_CODE_MODE_TOOL] == [
        "read_file",
        "read_file",
        "shown_lookup",
        "shown_lookup",
    ]
    assert not [e for e in rows if e.activity_type == ACTIVITY_CODE_MODE_TOOL_IO]
    view = Projection(tmp_path)
    updates = [update for event in events for update in view.event(event)]
    assert "SECRET" not in str(updates)
