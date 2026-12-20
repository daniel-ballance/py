"""Real harness transcripts and boundaries for public nested activity."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import ActivitySnapshotEvent, ToolCallResultEvent, ToolMessage
from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.file_system import FileEditedEvent

from py_agent.config import PySettings
from py_agent.core.agent.activity import CodeModeActivityCapability
from py_agent.core.agent.code_group import Script, public_args
from py_agent.core.session import LocalRuntime
from py_agent.plugins.tool_activity import CODE_GROUP, MAX_GROUP_OUTPUT, CodeCall, CodeGroup
from py_agent.protocol import RunRequest


@pytest.mark.integration
@pytest.mark.parametrize("cancel", [False, True])
async def test_live_group_survives_restart(tmp_path: Path, *, cancel: bool) -> None:
    (tmp_path / "calc.py").write_text("header\n" * 9 + "old\n")
    code = """await read_file(path='calc.py')
await edit_file(path='calc.py', old_text='old', new_text='new')
try:
    await edit_file(path='absent.py', old_text='a', new_text='b')
except Exception:
    print('caught')
await write_file(path='note.txt', content='sample')
"""
    code += "await shell(command='sleep 5')" if cancel else "await shell(command='exit 7')"

    async def run(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        else:
            yield "done"

    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    model = FunctionModel(stream_function=run)
    group = None
    async with LocalRuntime(settings, model=model) as runtime:
        async for event in runtime.run_stream(RunRequest(thread_id="s", prompt="edit")):
            if (
                cancel
                and isinstance(event, ActivitySnapshotEvent)
                and event.content.get("toolName") == "shell"
            ):
                assert runtime.cancel("s")
            if isinstance(event, ToolCallResultEvent):
                group = (event.metadata or {})[CODE_GROUP]
    assert group is not None
    async with LocalRuntime(settings, model=model) as reopened:
        saved = await reopened.load_messages_snapshot("s")
        result = next(m for m in saved.messages if isinstance(m, ToolMessage))
        assert (result.metadata or {})[CODE_GROUP] == group
    calls = CodeGroup.model_validate(group).calls
    assert all(row.elapsed is not None and row.elapsed >= 0 for row in calls[:4])
    assert [row.order for row in calls] == list(range(1, 6))
    assert [row.status for row in calls] == [
        "finished",
        "finished",
        "failed",
        "finished",
        "interrupted" if cancel else "failed",
    ]
    assert "calc.py" in calls[0].card_output
    assert "@@ -7,4 +7,4 @@" in calls[1].diff
    assert "File not found" in calls[2].card_output
    assert calls[3].card_args["content"] == "sample"


def test_public_output_budget_preserves_outcomes_and_shell_tail() -> None:
    script = Script()
    unknown = ToolCallPart(tool_name="custom", args={"secret": "hidden"})
    assert public_args(unknown) == {}
    listing = ToolCallPart(tool_name="list_files", tool_kind="file_system.list_files", args={})
    assert public_args(listing) == {"path": "."}
    for i in range(40):
        name = "read_file" if i else "shell"
        key = f"part__{i + 1}"
        row = CodeCall(tool_call_id=key, tool_name=name, summary=name, card_args={"path": "a"})
        script.calls[key] = row
        script.finish(
            row, ToolCallPart(tool_name=name, args={}), "a" * MAX_GROUP_OUTPUT + "end", ""
        )
    assert script.remaining == 0
    assert script.calls["part__1"].card_output.endswith("end")
    assert "later output omitted" in script.calls["part__2"].card_output
    assert "limit reached" in script.calls["part__4"].card_output
    assert len(CodeGroup.model_validate(script.group(interrupted=False)).calls) == 40


@pytest.mark.integration
async def test_edit_diff_survives_a_slow_event_consumer(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("old\n")
    code = "await edit_file(path='calc.py', old_text='old', new_text='new')\n"
    code += "await shell(command='sleep 1')"

    async def run(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        else:
            yield "done"

    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    rows: list[CodeCall] = []
    group = None
    async with LocalRuntime(settings, model=FunctionModel(stream_function=run)) as runtime:
        async for event in runtime.run_stream(RunRequest(thread_id="s", prompt="edit")):
            await asyncio.sleep(0.05)
            if (
                isinstance(event, ActivitySnapshotEvent)
                and event.content.get("toolName") == "edit_file"
            ):
                rows.append(CodeCall.model_validate(event.content))
            if isinstance(event, ToolCallResultEvent):
                group = CodeGroup.model_validate((event.metadata or {})[CODE_GROUP])
    assert group is not None
    assert "+new" in group.calls[0].diff
    assert "+new" in rows[-1].diff


async def test_late_diffs_attach_once_and_unattributed_edits_are_ignored() -> None:
    script = Script()
    row = CodeCall(tool_call_id="a__1", tool_name="edit_file", summary="edit", status="finished")
    script.calls[row.tool_call_id] = row
    assert script.attach_diff("a__2", "-x") is None
    assert script.attach_diff("a__1", "-old") is row
    assert script.attach_diff("a__1", "-again") is None
    assert row.diff == "-old"
    capability = CodeModeActivityCapability()
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id="run-1")
    event = FileEditedEvent(path="a", root_dir="/", content_hash="h", diff="-a", truncated=False)
    await capability.edited(ctx, event)
    assert capability._diffs == {}
