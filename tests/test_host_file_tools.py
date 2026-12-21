"""File tools reach the whole host, as shell does, under the same Permissions as before."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

import pytest
from ag_ui.core import CustomEvent, EventType
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness import FileSystem

from py_agent.config import PySettings
from py_agent.config.paths import workspace_state_dir
from py_agent.core.agent import build_capabilities, resolve_agent_spec
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui.chrome.indicators import render_unified_diff
from py_agent.plugins.builtin.subagents import _build_subagent_capabilities
from py_agent.protocol import EVENT_APPROVAL, ApprovalReply, RunRequest


def _script(code: str, results: list[str]) -> FunctionModel:
    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        else:
            results.append(str(messages[-1]))
            yield "done"

    return FunctionModel(stream_function=stream)


async def _approvals(
    runtime: LocalRuntime, decision: Literal["allow", "deny"] = "allow"
) -> list[str]:
    asked: list[str] = []
    request = RunRequest(thread_id="main", prompt="go", interactive=True)
    async with asyncio.timeout(6):
        async for event in runtime.run_stream(request):
            assert event.type != EventType.RUN_ERROR, event
            if isinstance(event, CustomEvent) and event.name == EVENT_APPROVAL:
                asked.append(event.value["arguments"]["path"])
                reply = ApprovalReply(id=event.value["id"], decision=decision)
                await runtime.catalog.answer_approval("main", reply)
    return asked


def _layout(tmp_path: Path) -> tuple[Path, Path]:
    workspace, outside = tmp_path / "project", tmp_path / "etc"
    workspace.mkdir()
    outside.mkdir()
    (outside / "app.conf").write_text("port = 80\n")
    return workspace, outside


async def test_file_tools_reach_outside_paths_and_resolve_relative_ones_in_the_workspace(
    tmp_path: Path,
) -> None:
    workspace, outside = _layout(tmp_path)
    code = (
        f"print(await read_file(path='{outside}/app.conf'))\n"
        f"await edit_file(path='{outside}/app.conf', old_text='80', new_text='8080')\n"
        f"await write_file(path='{outside}/site.conf', content='on')\n"
        "await write_file(path='notes.txt', content='local')\n"
        "print(await read_file(path='notes.txt'))"
    )
    results: list[str] = []
    settings = PySettings(workspace=workspace, enabled_plugins=(), reasoning_effort=False)
    async with LocalRuntime(settings, model=_script(code, results)) as runtime:
        assert await _approvals(runtime) == []
    assert (outside / "app.conf").read_text() == "port = 8080\n"
    assert (outside / "site.conf").read_text() == "on"
    assert (workspace / "notes.txt").read_text() == "local"
    assert "port = 80" in results[0], results


async def test_default_read_only_patterns_still_guard_secrets_inside_and_outside(
    tmp_path: Path,
) -> None:
    workspace, outside = _layout(tmp_path)
    targets = [".env", f"{outside}/.env.local", f"{outside}/server.key", f"{outside}/.git/config"]
    code = "\n".join(
        f"try:\n    await write_file(path='{path}', content='x')\n"
        f"except Exception as error:\n    print('refused', {path!r}, error)"
        for path in targets
    )
    results: list[str] = []
    settings = PySettings(workspace=workspace, enabled_plugins=(), reasoning_effort=False)
    async with LocalRuntime(settings, model=_script(code, results)) as runtime:
        await _approvals(runtime)
    assert not (workspace / ".env").exists()
    assert not [path for path in outside.rglob("*") if path.name != "app.conf"]
    assert results[0].count("refused") == len(targets), results


@pytest.mark.parametrize(
    ("policy", "decision", "asked", "written"),
    [
        ({"mode": "auto"}, "allow", [], {"free", "guarded"}),
        (
            {"mode": "auto", "protected_paths": ["**/etc/guarded.conf"]},
            "deny",
            ["guarded"],
            {"free"},
        ),
        ({"mode": "read-only"}, "allow", ["free", "guarded"], {"free", "guarded"}),
    ],
    ids=["auto", "protected", "read-only"],
)
async def test_permissions_govern_outside_writes_as_they_govern_workspace_writes(
    tmp_path: Path,
    policy: dict[str, object],
    decision: Literal["allow", "deny"],
    asked: list[str],
    written: set[str],
) -> None:
    workspace, outside = _layout(tmp_path)
    code = "\n".join(
        f"await write_file(path='{outside}/{name}.conf', content='x')"
        for name in ("free", "guarded")
    )
    settings = PySettings(
        workspace=workspace,
        enabled_plugins=("permissions",),
        reasoning_effort=False,
        plugins={"permissions": policy},
    )
    async with LocalRuntime(settings, model=_script(code, [])) as runtime:
        held = await _approvals(runtime, decision)
    assert held == [f"{outside}/{name}.conf" for name in asked]
    assert {path.stem for path in outside.glob("*.conf")} == {"app", *written}


def test_parent_and_specialists_share_the_host_file_tools(tmp_path: Path) -> None:
    agents = tmp_path / "py-home" / "agents"
    agents.mkdir(parents=True)
    (agents / "reader.yaml").write_text(
        "name: reader\ninstructions: Read.\nmetadata:\n  read_only: true\n"
    )
    settings = PySettings(workspace=tmp_path, no_plugins=True, project_trusted=True)
    specialist = _build_subagent_capabilities(settings, resolve_agent_spec(settings, "reader"))
    for caps, tools in [
        (build_capabilities(settings), set(settings.filesystem_tools)),
        (specialist, {"read_file", "list_files", "grep"}),
    ]:
        unwrapped = [getattr(cap, "wrapped", cap) for cap in caps]
        (system,) = (cap for cap in unwrapped if isinstance(cap, FileSystem))
        assert system.root_dir == "/"
        assert "**/.env" in system.read_only_patterns
        assert set(system.tools or ()) == tools


def test_edit_cards_name_absolute_paths_without_a_doubled_slash() -> None:
    outside, _ = render_unified_diff("port = 80\n", "port = 8080\n", path="/etc/app.conf")
    inside, _ = render_unified_diff("a\n", "b\n", path="src/app.py")
    assert outside.plain.splitlines()[:2] == ["--- /etc/app.conf", "+++ /etc/app.conf"]
    assert inside.plain.splitlines()[:2] == ["--- a/src/app.py", "+++ b/src/app.py"]


async def test_shell_jobs_use_private_state_and_leave_legacy_files_alone(tmp_path: Path) -> None:
    workspace, _ = _layout(tmp_path)
    legacy = workspace / ".pydantic-ai-harness"
    legacy.mkdir()
    (legacy / "old.log").write_text("old")
    results: list[str] = []
    settings = PySettings(workspace=workspace, enabled_plugins=())
    code = """print(await shell(command="pwd"))
print(await shell(command="echo background", mode="background"))"""
    async with LocalRuntime(settings, model=_script(code, results)) as runtime:
        await _approvals(runtime)
    state = workspace_state_dir(workspace) / ".pydantic-ai-harness"
    assert str(workspace) in results[0]
    assert str(state / "shell") in results[0]
    assert state.stat().st_mode & 0o777 == 0o700
    assert list(legacy.iterdir()) == [legacy / "old.log"]
    assert (legacy / "old.log").read_text() == "old"
    # The detached supervisor runs in another process and writes after the turn returns.
    for _ in range(100):
        if any("background" in path.read_text() for path in state.rglob("*.log")):
            return
        await asyncio.sleep(0.05)
    pytest.fail(f"Background command never wrote its log under {state}")
