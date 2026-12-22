"""Model-facing token economies: compact shell handles, plain code output and slim catalog types."""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from pydantic_ai import ModelMessage, RunContext, ToolReturn
from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness import FileSystem

from py_agent._shims.pydantic_ai_harness.code_mode_catalog import (
    SlimReturnSchemas,
    slim_return_schema,
)
from py_agent._shims.pydantic_ai_harness.code_mode_output import PlainCodeOutput, plain_code_output
from py_agent._shims.pydantic_ai_harness.shell_text import compact_shell_text
from py_agent.config import PySettings
from py_agent.core.agent.lean import CompactShellResults
from py_agent.core.session import LocalRuntime
from py_agent.core.session.store import create_step_store, load_thread_history
from py_agent.plugins import CoreCapability, PluginContext, PluginRegistry, PyPlugin
from py_agent.plugins.builtin.recall import RECALL_DESCRIPTION, SEARCH_DESCRIPTION
from py_agent.plugins.workspace import host_file_system
from py_agent.protocol import RunRequest

HANDLES = (
    "PID: 41 (supervisor; use `kill -- -41` to stop the whole process tree)\n"
    "Output: /w/.pydantic-ai-harness/shell/ab/output.log\n"
    "Status: /w/.pydantic-ai-harness/shell/ab/status.json\n"
)
FINISHED = "hello\n" + HANDLES + '{"pid": 41, "exit_code": 0}'
CTX = RunContext(deps=None, model=TestModel(), usage=RunUsage())


def test_compact_shell_text():
    assert compact_shell_text(FINISHED) == 'hello\n{"pid": 41, "exit_code": 0}'
    truncated = "[... output truncated, 9 earlier bytes omitted]\n" + FINISHED
    assert compact_shell_text(truncated) == truncated
    running = "hello\n" + HANDLES + '{"pid": 41, "exit_code": null}'
    assert compact_shell_text(running) == running


async def _after(name: str, args: dict[str, Any], result: object) -> object:
    call = ToolCallPart(tool_name=name, args=args)
    return await CompactShellResults().after_tool_execute(
        CTX, call=call, tool_def=ToolDefinition(name=name), args=args, result=result
    )


async def test_compact_shell_results_only_for_finished_foreground_commands():
    done = ToolReturn(FINISHED, metadata={"exit_code": 0})
    compact = await _after("shell", {"command": "x"}, done)
    assert isinstance(compact, ToolReturn)
    assert compact.return_value == 'hello\n{"pid": 41, "exit_code": 0}'
    assert compact.metadata == {"exit_code": 0}
    kept: list[tuple[str, dict[str, Any], object]] = [
        ("read_file", {}, done),
        ("shell", {"mode": "background"}, done),
        ("shell", {}, FINISHED),
        ("shell", {}, ToolReturn(["parts"], metadata={"exit_code": 0})),
        ("shell", {}, ToolReturn(FINISHED, metadata=None)),
        ("shell", {}, ToolReturn(FINISHED, metadata={"exit_code": None})),
        ("shell", {}, ToolReturn(FINISHED, metadata={"exit_code": 0, "truncated": True})),
    ]
    for name, args, result in kept:
        assert await _after(name, args, result) is result


def _code_return(content: object, name: str = "run_code") -> ToolReturnPart:
    return ToolReturnPart(tool_name=name, content=content, tool_call_id="c")


async def test_plain_code_output_rewrites_only_the_request():
    plain = _code_return({"output": "line\n"})
    mixed = _code_return({"output": "a", "result": 1})
    other = [_code_return({"output": 1}), _code_return({"output": "x"}, name="grep"), mixed]
    history = [
        ModelRequest(parts=[UserPromptPart(content="go")]),
        ModelResponse(parts=[TextPart(content="ok")]),
        ModelRequest(parts=[plain, *other]),
        ModelRequest(parts=other),
    ]
    request = ModelRequestContext(
        model=TestModel(),
        messages=list(history),
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )
    sent = (await PlainCodeOutput().prepare_model_request(CTX, request)).messages
    assert [sent[0], sent[1], sent[3]] == [history[0], history[1], history[3]]
    assert sent[3] is history[3]
    assert isinstance(sent[2], ModelRequest)
    first = sent[2].parts[0]
    assert isinstance(first, ToolReturnPart)
    assert first.content == "line\n"
    assert sent[2].parts[1:] == other
    assert plain.content == {"output": "line\n"}
    assert plain_code_output(history[1]) is history[1]


def test_slim_return_schema():
    assert slim_return_schema(None) is None
    for schema in ({"type": "string"}, {"$defs": []}, {"$defs": {"Other": {}}}):
        assert slim_return_schema(schema) == schema
    binary = {
        "description": "Binary.",
        "properties": {"data": {}, "kind": {}},
        "required": ["data"],
    }
    slim = slim_return_schema({"$defs": {"BinaryContent": binary, "Other": {}}, "anyOf": []})
    assert slim == {
        "$defs": {
            "BinaryContent": {
                "properties": {"data": {"type": "string"}},
                "required": ["data"],
            },
            "Other": {},
        },
        "anyOf": [],
    }


async def test_slim_return_schemas_wraps_the_toolset():
    toolset = SlimReturnSchemas(FileSystem(tools=["read_file"])).get_toolset()
    assert isinstance(toolset, AbstractToolset)
    schema = (await toolset.get_tools(CTX))["read_file"].tool_def.return_schema
    assert schema is not None
    binary = schema["$defs"]["BinaryContent"]
    assert set(binary["properties"]) == {"data", "media_type", "identifier"}
    assert SlimReturnSchemas(AbstractCapability()).get_toolset() is None


async def test_lean_requests_end_to_end(tmp_path: Path):
    requests: list[list[ModelMessage]] = []
    catalogs: list[str] = []

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        requests.append(messages)
        catalogs.append(info.instructions or "")
        if len(requests) == 1:
            code = "print(await shell(command='echo hi'))"
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
            return
        yield "done"

    settings = PySettings(workspace=tmp_path)
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as runtime:
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="t", prompt="go"))]
    assert events[-1].type == "RUN_FINISHED"
    sent = requests[1][-1].parts[0]
    assert isinstance(sent, ToolReturnPart)
    assert isinstance(sent.content, str)
    assert sent.content.startswith("hi\n{")
    assert "Output:" not in sent.content
    assert "PID:" not in sent.content
    assert '"exit_code": 0}' in sent.content
    history = await load_thread_history(create_step_store(settings), "t")
    assert history is not None
    stored = [
        part for message in history for part in message.parts if isinstance(part, ToolReturnPart)
    ]
    assert [part.content for part in stored] == [{"output": sent.content}]
    assert "media_type: str" in catalogs[0]
    assert "Identifier for the binary content" not in catalogs[0]
    assert SEARCH_DESCRIPTION not in catalogs[0]
    assert RECALL_DESCRIPTION in catalogs[0]


def _extract_catalog(instructions: str) -> str:
    start = instructions.index('<pyai:context id="toolset:code_mode:catalog">')
    end = instructions.index("</pyai:context>", start) + len("</pyai:context>")
    return instructions[start:end]


EXPECTED_BUILTIN_SIGNATURES = (
    "async def read_file(*, path: str, offset: int = 1, limit: int | None = None)",
    "async def write_file(*, path: str, content: str, expected_hash: str | None = None)",
    (
        "async def edit_file(*, path: str, old_text: str | None = None, "
        "new_text: str | None = None, replacements: list[Replacement] | "
        "list[dict[str, Any]] | None = None, "
        "expected_hash: str | None = None)"
    ),
    "async def list_files(*, path: str = '.', glob: str | None = None)",
    (
        "async def grep(*, pattern: str, path: str = '.', glob: str | None = None, "
        "file_type: str | None = None, ignore_case: bool = False, literal: bool = False, "
        "context: int = 0)"
    ),
    (
        "async def shell(*, command: str, mode: Literal['foreground', 'background'] = "
        "'foreground', timeout: float | None = None)"
    ),
)


async def test_code_mode_catalog_deduplication_and_size_reduction(tmp_path: Path):
    catalogs: list[str] = []

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        _ = messages
        catalogs.append(info.instructions or "")
        yield "done"

    settings = PySettings(workspace=tmp_path)
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as runtime:
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="t", prompt="go"))]
    assert events[-1].type == "RUN_FINISHED"

    catalog = _extract_catalog(catalogs[0])
    assert "class BinaryContent(TypedDict):" in catalog
    assert "class Replacement(TypedDict):" in catalog
    assert "One exact replacement:" not in catalog
    assert "Args:" not in catalog
    for sig in EXPECTED_BUILTIN_SIGNATURES:
        assert sig in catalog

    raw_fs = host_file_system(settings.filesystem_tools)
    raw_tools = await raw_fs.get_toolset().get_tools(CTX)
    wrapped_ts = SlimReturnSchemas(raw_fs).get_toolset()
    assert isinstance(wrapped_ts, AbstractToolset)
    wrapped_tools = await wrapped_ts.get_tools(CTX)
    for name in settings.filesystem_tools:
        assert wrapped_tools[name].args_validator is raw_tools[name].args_validator
    # The previous six-tool catalog used 5,697 characters with its replacement note.
    assert len(catalog) < 3650


async def test_code_mode_deduplicated_tools_execute_and_type_check(tmp_path: Path):
    returns: list[str] = []
    step = 0

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal step
        _ = info
        step += 1
        if step == 1:
            bad = "await read_file(path=123)"
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": bad}))}
            return
        part = messages[-1].parts[0]
        assert isinstance(part, ToolReturnPart)
        returns.append(str(part.content))
        if step == 2:
            code = (
                'await write_file(path="a.txt", content="alpha\\nbeta\\ngamma\\n")\n'
                'await edit_file(path="a.txt", replacements=['
                '{"old_text": "alpha", "new_text": "ALPHA"}, '
                '{"old_text": "ALPHA\\nbeta", "new_text": "ALPHA\\nBETA"}])\n'
                'print(await read_file(path="a.txt", offset=1, limit=5))\n'
                'print(await list_files(path="."))\n'
                'print(await grep(pattern="BETA", path="a.txt", context=1))\n'
                'print(await shell(command="echo ok"))'
            )
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
            return
        yield "done"

    settings = PySettings(workspace=tmp_path)
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as runtime:
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="t", prompt="go"))]
    assert events[-1].type == "RUN_FINISHED"
    assert "invalid-argument-type" in returns[0]
    assert "ALPHA" in returns[1]
    assert "BETA" in returns[1]
    assert "ok" in returns[1]


class _CustomCatalogPlugin(PyPlugin):
    name = "custom-catalog"
    description = "Contributes one custom tool folded into Code Mode."

    def agent_capability(self, ctx: PluginContext) -> CoreCapability:
        _ = ctx

        def lookup_widget(widget_id: str, *, include_archived: bool = False) -> str:
            """Look up a widget by identifier.

            Args:
                widget_id: Stable widget identifier from inventory.
                include_archived: Whether to include archived widgets.

            """
            return f"{widget_id}:{include_archived}"

        return Capability(id="custom-catalog", tools=[lookup_widget])


async def test_plugin_tool_in_code_mode_catalog_is_not_modified(tmp_path: Path):
    catalogs: list[str] = []

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        _ = messages
        catalogs.append(info.instructions or "")
        yield "done"

    settings = PySettings(workspace=tmp_path)
    plugins = PluginRegistry([_CustomCatalogPlugin()])
    async with LocalRuntime(
        settings, model=FunctionModel(stream_function=stream), plugins=plugins
    ) as runtime:
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="t", prompt="go"))]
    assert events[-1].type == "RUN_FINISHED"
    catalog = _extract_catalog(catalogs[0])
    assert "def lookup_widget(*, widget_id: str, include_archived: bool = False)" in catalog
    assert "Stable widget identifier from inventory." in catalog
    assert "Whether to include archived widgets." in catalog
