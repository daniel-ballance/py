"""Fresh-REPL Code Mode tests for widened `list[TypedDict]` tool stubs."""

import json
from collections.abc import AsyncIterator
from copy import deepcopy
from pathlib import Path

import pytest
from ag_ui.core import EventType
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness import FileSystem, Planning
from pydantic_ai_harness.planning import PlanItem, SqlitePlanStore, TaskStatus

from py_agent._shims.pydantic_ai_harness.code_mode_typed_dict_lists import (
    AcceptDictLists,
    widen_list_typed_dict_params,
)
from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.protocol import RunRequest


class _CodeModel(FunctionModel):
    def __init__(self) -> None:
        super().__init__(
            stream_function=self.stream,
            profile=ModelProfile(context_window=200000),
        )
        self.history: list[list[ModelMessage]] = []
        self.code: str | None = None

    async def stream(
        self, messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        self.history.append(messages)
        if self.code is not None:
            code, self.code = self.code, None
            yield {
                0: DeltaToolCall(
                    name="run_code", json_args=json.dumps({"code": code}), tool_call_id="call_1"
                )
            }
        else:
            yield "Done"


async def _run_code(runtime: LocalRuntime, model: _CodeModel, code: str, thread: str) -> str:
    model.code = code
    events = [
        ev async for ev in runtime.run_stream(RunRequest(thread_id=thread, prompt="Run snippet"))
    ]
    assert events[-1].type == EventType.RUN_FINISHED, events[-1]
    for message in reversed(model.history[-1]):
        for part in reversed(message.parts):
            if isinstance(part, ToolReturnPart):
                return str(part.content)
    pytest.fail("No ToolReturnPart found in model history")


async def _stored_plan(settings: PySettings, thread: str) -> list[PlanItem]:
    return await SqlitePlanStore(str(settings.resolved_plan_db), session=thread).get_items()


async def test_widen_list_typed_dict_params_preserves_originals_and_validators(
    tmp_path: Path,
) -> None:
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    planning = Planning()
    raw_plan_ts = planning.get_toolset()
    wrapped_plan_ts = AcceptDictLists(planning).get_toolset()
    assert isinstance(raw_plan_ts, AbstractToolset)
    assert isinstance(wrapped_plan_ts, AbstractToolset)
    raw_plan_tools = await raw_plan_ts.get_tools(ctx)
    wrapped_plan_tools = await wrapped_plan_ts.get_tools(ctx)

    for name, expected in (
        ("write_plan", "items: list[PlanItem] | list[dict[str, Any]]"),
        ("update_task_statuses", "updates: list[PlanStatusUpdate] | list[dict[str, Any]]"),
    ):
        raw_td = raw_plan_tools[name].tool_def
        before = deepcopy(raw_td.parameters_json_schema)
        widened = widen_list_typed_dict_params(raw_td)
        assert raw_td.parameters_json_schema == before
        assert widened is not raw_td
        assert expected in widened.render_signature("...", is_async=True)
        assert widen_list_typed_dict_params(widened) is widened
        assert wrapped_plan_tools[name].args_validator is raw_plan_tools[name].args_validator

    add_td = raw_plan_tools["add_task"].tool_def
    assert widen_list_typed_dict_params(add_td) is add_td
    assert AcceptDictLists(AbstractCapability()).get_toolset() is None

    fs_tools = await FileSystem(root_dir=tmp_path, tools=["edit_file"]).get_toolset().get_tools(ctx)
    edit_td = fs_tools["edit_file"].tool_def
    widened_edit = widen_list_typed_dict_params(edit_td)
    assert (
        "replacements: list[Replacement] | list[dict[str, Any]] | None = None"
        in widened_edit.render_signature("...", is_async=True)
    )
    assert widen_list_typed_dict_params(widened_edit) is widened_edit

    inline_td = ToolDefinition(
        name="batch_tags",
        description="Apply tag pairs.",
        parameters_json_schema={
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "description": "Tag items.",
                    "items": {
                        "type": "object",
                        "title": "TagItem",
                        "properties": {"key": {"type": "string"}},
                        "required": ["key"],
                    },
                }
            },
            "required": ["tags"],
        },
    )
    widened_inline = widen_list_typed_dict_params(inline_td)
    assert "tags: list[TagItem] | list[dict[str, Any]]" in widened_inline.render_signature(
        "...", is_async=True
    )

    no_props_td = ToolDefinition(
        name="noop",
        description="No properties.",
        parameters_json_schema={"type": "object"},
    )
    assert widen_list_typed_dict_params(no_props_td) is no_props_td

    non_typed_dict_td = ToolDefinition(
        name="misc",
        description="Non-TypedDict params.",
        parameters_json_schema={
            "type": "object",
            "properties": {
                "allow_any": True,
                "untyped_array": {"type": "array"},
                "strings": {"type": "array", "items": {"type": "string"}},
            },
        },
    )
    assert widen_list_typed_dict_params(non_typed_dict_td) is non_typed_dict_td


def test_widen_list_typed_dict_params_leaves_one_of_untouched() -> None:
    one_of_td = ToolDefinition(
        name="exclusive_items",
        description="Exclusive union with a list of TypedDict items.",
        parameters_json_schema={
            "$defs": {
                "Entry": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                }
            },
            "type": "object",
            "properties": {
                "entries": {
                    "oneOf": [
                        {"type": "array", "items": {"$ref": "#/$defs/Entry"}},
                        {"type": "null"},
                    ]
                }
            },
            "required": ["entries"],
        },
    )
    before = deepcopy(one_of_td.parameters_json_schema)
    widened = widen_list_typed_dict_params(one_of_td)
    assert widened is one_of_td
    assert one_of_td.parameters_json_schema == before


async def test_fresh_repl_accepts_list_dict_variables_for_plan_and_edit_file(
    tmp_path: Path,
) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=("plan",))
    target = tmp_path / "notes.txt"
    target.write_text("alpha\nbeta\n", encoding="utf-8")
    model = _CodeModel()

    async with LocalRuntime(settings, model=model) as runtime:
        first_snippet = (
            "plan = [\n"
            '    {"id": "s1", "content": "Audit tools", "status": "in_progress"},\n'
            '    {"id": "s2", "content": "Add shim", "status": "pending"},\n'
            "]\n"
            "await write_plan(items=plan)\n"
            "updates = [\n"
            '    {"task_id": "s1", "status": "completed"},\n'
            '    {"task_id": "s2", "status": "in_progress"},\n'
            "]\n"
            "await update_task_statuses(updates=updates)\n"
            "edits = [\n"
            '    {"old_text": "alpha", "new_text": "ALPHA"},\n'
            '    {"old_text": "beta", "new_text": "BETA"},\n'
            "]\n"
            'print(await edit_file(path="notes.txt", replacements=edits))\n'
        )
        output = await _run_code(runtime, model, first_snippet, thread="fresh-vars")
        assert "Type error" not in output
        assert "Edited notes.txt." in output
        assert target.read_text(encoding="utf-8") == "ALPHA\nBETA\n"
        stored = await _stored_plan(settings, "fresh-vars")
        assert [(item.id, item.content, item.status) for item in stored] == [
            ("s1", "Audit tools", TaskStatus.completed),
            ("s2", "Add shim", TaskStatus.in_progress),
        ]

        comp_snippet = (
            'labels = ["One", "Two"]\n'
            'plan = [{"content": label, "status": "pending"} for label in labels]\n'
            'plan.append({"content": "Three", "status": "in_progress"})\n'
            "print(await write_plan(items=plan))\n"
        )
        comp_out = await _run_code(runtime, model, comp_snippet, thread="fresh-comp")
        assert "Type error" not in comp_out
        stored_comp = await _stored_plan(settings, "fresh-comp")
        assert [(item.content, item.status) for item in stored_comp] == [
            ("One", TaskStatus.pending),
            ("Two", TaskStatus.pending),
            ("Three", TaskStatus.in_progress),
        ]

        mixed_snippet = (
            "plan = [\n"
            '    {"content": "Alpha", "status": "in_progress", "active_form": "Running alpha"},\n'
            '    {"content": "Beta", "status": "pending", "parent_id": None},\n'
            "]\n"
            "print(await write_plan(items=plan))\n"
        )
        mixed_out = await _run_code(runtime, model, mixed_snippet, thread="fresh-mixed")
        assert "Type error" not in mixed_out
        stored_mixed = await _stored_plan(settings, "fresh-mixed")
        assert [(item.content, item.status) for item in stored_mixed] == [
            ("Alpha", TaskStatus.in_progress),
            ("Beta", TaskStatus.pending),
        ]


async def test_fresh_repl_keeps_strict_runtime_and_static_validation(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=("plan",))
    target = tmp_path / "keep.txt"
    target.write_text("original\n", encoding="utf-8")
    model = _CodeModel()

    async with LocalRuntime(settings, model=model) as runtime:
        bad_status = await _run_code(
            runtime,
            model,
            'plan = [{"content": "Step 1", "status": "bogus"}]\nawait write_plan(items=plan)',
            thread="bad-status",
        )
        assert "validation error" in bad_status.lower()
        assert "in_progress" in bad_status
        assert await _stored_plan(settings, "bad-status") == []

        missing_content = await _run_code(
            runtime,
            model,
            'plan = [{"status": "pending"}]\nawait write_plan(items=plan)',
            thread="missing-content",
        )
        assert "Field required" in missing_content
        assert "content" in missing_content
        assert await _stored_plan(settings, "missing-content") == []

        bad_batch = await _run_code(
            runtime,
            model,
            (
                'plan = [{"id": "a", "content": "Seed", "status": "pending"}]\n'
                "await write_plan(items=plan)\n"
                'updates = [{"task_id": "a", "status": "bogus"}]\n'
                "await update_task_statuses(updates=updates)"
            ),
            thread="bad-batch-status",
        )
        assert "validation error" in bad_batch.lower()
        assert [(i.id, i.status) for i in await _stored_plan(settings, "bad-batch-status")] == [
            ("a", TaskStatus.pending)
        ]

        bad_edit = await _run_code(
            runtime,
            model,
            (
                'edits = [{"old_text": "original"}]\n'
                'await edit_file(path="keep.txt", replacements=edits)'
            ),
            thread="bad-edit",
        )
        assert "Field required" in bad_edit
        assert "new_text" in bad_edit
        assert target.read_text(encoding="utf-8") == "original\n"

        for thread, snippet in (
            ("static-str", 'await write_plan(items="not a list")'),
            ("static-ints", "await write_plan(items=[1, 2])"),
            ("static-updates-ints", "await update_task_statuses(updates=[1])"),
            ("static-edits-strs", 'await edit_file(path="keep.txt", replacements=["bad"])'),
        ):
            out = await _run_code(runtime, model, snippet, thread=thread)
            assert "invalid-argument-type" in out
