"""Exercise the scoped POSIX launch shim and Harness job contracts."""

import asyncio
import json
import os
import shlex
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Literal, TypedDict, Unpack

import pytest
from ag_ui.core import CustomEvent, EventType
from pydantic_ai import Agent, ModelMessage
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    CommandResult,
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceRef,
    WrapperWorkspace,
)
from pydantic_ai_harness.shell._events import (
    CommandBackgroundedEvent,
    CommandFinishedEvent,
    CommandOutputEvent,
    CommandStartedEvent,
)
from pydantic_ai_harness.shell._jobs import Job

from py_agent._shims.pydantic_ai_harness.shell_jobs import StateShell
from py_agent._shims.pydantic_ai_harness.shell_local_launch import (
    FastLocalJobWorkspace,
    is_local_posix_workspace,
    rewrite_local_launch_command,
)
from py_agent.config import PySettings
from py_agent.config.paths import workspace_state_dir
from py_agent.core.session import LocalRuntime
from py_agent.plugins.state_workspace import StateWorkspace
from py_agent.protocol import EVENT_APPROVAL, ApprovalReply, RunRequest


class _RunOpts(TypedDict, total=False):
    shell: bool
    env: Mapping[str, str] | None
    timeout: float | None
    cwd: str | None


def _script(code: str, results: list[str]) -> FunctionModel:
    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        _ = info
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        else:
            results.append(str(messages[-1]))
            yield "done"

    return FunctionModel(stream_function=stream)


def _tool_script(tool_name: str, args: dict[str, object]) -> FunctionModel:
    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        _ = info
        if len(messages) == 1:
            yield {0: DeltaToolCall(name=tool_name, json_args=json.dumps(args))}
        else:
            yield "done"

    return FunctionModel(stream_function=stream)


async def _run_turn(
    runtime: LocalRuntime,
    thread_id: str = "main",
    decision: Literal["allow", "deny"] = "allow",
) -> list[str]:
    asked: list[str] = []
    request = RunRequest(thread_id=thread_id, prompt="go", interactive=True)
    async with asyncio.timeout(10):
        async for event in runtime.run_stream(request):
            assert event.type != EventType.RUN_ERROR, event
            if isinstance(event, CustomEvent) and event.name == EVENT_APPROVAL:
                asked.append(event.value["arguments"]["command"])
                reply = ApprovalReply(id=event.value["id"], decision=decision)
                await runtime.catalog.answer_approval(thread_id, reply)
    return asked


def test_workspace_eligibility_and_launch_rewrite_fall_back_safely(tmp_path: Path) -> None:
    local = Workspace(LocalWorkspaceBackend(tmp_path))
    auth = AuthorityWorkspace(local, authority="none")
    readonly = ReadOnlyWorkspace(local)

    class _CustomWorkspace(WrapperWorkspace):
        pass

    assert is_local_posix_workspace(local)
    assert is_local_posix_workspace(auth)
    assert not is_local_posix_workspace(readonly)
    assert not is_local_posix_workspace(_CustomWorkspace(local))

    class _FakeBackend(WorkspaceBackend):
        def __init__(self, provider: str, platform: Literal["posix", "windows"]) -> None:
            self._ref = WorkspaceRef(provider=provider, id="fake")
            self.platform = platform

        @property
        def ref(self) -> WorkspaceRef:
            return self._ref

        async def working_dir(self) -> str:
            return "/work"

    assert not is_local_posix_workspace(Workspace(_FakeBackend("docker", "posix")))
    assert not is_local_posix_workspace(Workspace(_FakeBackend("local", "windows")))

    user_cmd = "printf 'sleep 0.1 2> /dev/null || sleep 1'"
    script = Job._launch_script(
        str(tmp_path / "job"),
        str(tmp_path),
        exclusive=True,
        combined=True,
        file_limit=None,
        log_limit=100_000,
        wait=30.0,
    )
    argv = ["sh", "-c", script, "sh", user_cmd]
    rewritten = rewrite_local_launch_command(argv)
    assert isinstance(rewritten, list)
    assert rewritten != argv
    assert rewritten[4] == user_cmd
    assert rewritten[2].count("__py_poll=0") == 2
    assert "sleep 0.1 " not in rewritten[2]
    assert "sleep 0.01 " not in rewritten[2]

    assert rewrite_local_launch_command("printf hi") == "printf hi"
    assert rewrite_local_launch_command(["true", "sh", "-c", script]) == [
        "true",
        "sh",
        "-c",
        script,
    ]
    drifted = ["sh", "-c", script + "\n# upstream change", "sh", user_cmd]
    assert rewrite_local_launch_command(drifted) == drifted


async def test_streaming_events_and_custom_wrapper_fallback(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    shell_cap = StateShell(state=StateWorkspace(workspace), tools=("shell",), denied_commands=[])
    agent = Agent(
        _tool_script("shell", {"command": "printf live-one; sleep 0.12; printf live-two"}),
        capabilities=[LocalWorkspace(workspace), shell_cap],
    )
    async with agent.run_stream_events("go") as stream:
        events = [ev async for ev in stream]
    started = [e for e in events if isinstance(e, CommandStartedEvent)]
    outputs = [e for e in events if isinstance(e, CommandOutputEvent)]
    finished = [e for e in events if isinstance(e, CommandFinishedEvent)]
    assert len(started) == 1
    assert "".join(e.text for e in outputs) == "live-onelive-two"
    assert len(finished) == 1
    assert finished[0].exit_code == 0

    # Custom WrapperWorkspace falls back to stock without rewriting the launch script.
    seen: list[WorkspaceCommand] = []

    class _Recorder(WrapperWorkspace):
        async def run(
            self, command: WorkspaceCommand, **options: Unpack[_RunOpts]
        ) -> CommandResult:
            seen.append(command)
            return await super().run(command, **options)

    rec_ws = _Recorder(Workspace(LocalWorkspaceBackend(workspace)))
    cap_bg = StateShell(state=StateWorkspace(workspace), tools=("shell",), denied_commands=[])
    rec_agent = Agent(
        _tool_script("shell", {"command": "printf ok"}),
        capabilities=[cap_bg],
    )
    async with rec_agent.run_stream_events("go", workspace=rec_ws) as stream:
        _ = [ev async for ev in stream]
    assert any(
        isinstance(c, list) and len(c) == 5 and "sleep 0.1" in c[2] and "__py_poll" not in c[2]
        for c in seen
    )


async def test_exactly_once_claim_truncation_and_background_tools(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    ws = FastLocalJobWorkspace(Workspace(LocalWorkspaceBackend(workspace)))
    base = str(tmp_path / "jobs")
    marker = workspace / "count.txt"

    first = await Job.launch(
        ws,
        f"printf x >> {shlex.quote(str(marker))}; sleep 0.15",
        base=base,
        cwd=str(workspace),
        env=None,
        combined=True,
        job_id="ab" * 16,
        wait=0.0,
    )
    second = await Job.launch(
        ws,
        f"printf x >> {shlex.quote(str(marker))}; sleep 0.15",
        base=base,
        cwd=str(workspace),
        env=None,
        combined=True,
        job_id="ab" * 16,
        wait=0.0,
    )
    assert second.claimed
    assert second.pid == first.pid
    for _ in range(200):
        if marker.exists() and marker.read_text() == "x":
            break
        await asyncio.sleep(0.01)
    await first.kill()
    await first.cleanup()
    assert marker.read_text() == "x"

    results: list[str] = []
    code = "print(await shell(command=\"python3 -c 'print(chr(65)*25000)'\"))"
    settings = PySettings(workspace=workspace, enabled_plugins=(), reasoning_effort=False)
    async with LocalRuntime(settings, model=_script(code, results)) as runtime:
        await _run_turn(runtime)
    assert "[... output truncated," in results[0]


async def test_foreground_timeout_detaches_process_group_and_cleanup_works(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    done_file = workspace / "later.txt"
    cmd = f"printf started; sleep 0.25; printf done > {shlex.quote(str(done_file))}"

    shell_cap = StateShell(state=StateWorkspace(workspace), tools=("shell",), denied_commands=[])
    agent = Agent(
        _tool_script("shell", {"command": cmd, "timeout": 0.08}),
        capabilities=[LocalWorkspace(workspace), shell_cap],
    )
    async with agent.run_stream_events("go") as stream:
        events = [ev async for ev in stream]
    bg_events = [e for e in events if isinstance(e, CommandBackgroundedEvent)]
    assert len(bg_events) == 1

    for _ in range(80):
        if await Workspace(LocalWorkspaceBackend(workspace)).exists(str(done_file)):
            break
        await asyncio.sleep(0.02)
    assert done_file.read_text() == "done"

    state_shell = workspace_state_dir(workspace) / ".pydantic-ai-harness" / "shell"
    status_files = list(state_shell.rglob("status.json"))
    assert status_files
    for _ in range(80):
        if json.loads(status_files[0].read_text())["exit_code"] == 0:
            break
        await asyncio.sleep(0.02)
    assert json.loads(status_files[0].read_text())["exit_code"] == 0

    ws = FastLocalJobWorkspace(Workspace(LocalWorkspaceBackend(workspace)))
    child_pid_file = workspace / "child.pid"
    job = await Job.launch(
        ws,
        f"sleep 30 & echo $! > {shlex.quote(str(child_pid_file))}; wait",
        base=str(tmp_path / "kill-jobs"),
        cwd=str(workspace),
        env=None,
        combined=True,
        wait=0.0,
    )
    for _ in range(100):
        if child_pid_file.exists() and child_pid_file.read_text().strip().isdigit():
            break
        await asyncio.sleep(0.01)
    child_pid = int(child_pid_file.read_text().strip())
    assert job.pgid == job.pid
    await job.kill()
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)
    await job.cleanup()
    assert not await ws.exists(job.directory)


async def test_log_limit_concurrency_permissions_and_working_dir(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    results: list[str] = []
    code = (
        "import asyncio\n"
        "a, b, c = await asyncio.gather("
        "shell(command='pwd'), "
        "shell(command='printf one'), "
        "shell(command=\"printf 'sleep 0.1 2> /dev/null || sleep 1'\")"
        ")\n"
        "print(a, '|', b, '|', c)"
    )
    settings = PySettings(workspace=workspace, enabled_plugins=(), reasoning_effort=False)
    async with LocalRuntime(settings, model=_script(code, results)) as runtime:
        await _run_turn(runtime)
    assert str(workspace) in results[0]
    assert "one" in results[0]
    assert "sleep 0.1 2> /dev/null || sleep 1" in results[0]

    marker = workspace / "should_not_exist.txt"
    deny_code = f"await shell(command='touch {shlex.quote(str(marker))}')"
    deny_settings = PySettings(
        workspace=workspace,
        enabled_plugins=("permissions",),
        reasoning_effort=False,
        plugins={"permissions": {"mode": "read-only"}},
    )
    async with LocalRuntime(deny_settings, model=_script(deny_code, [])) as runtime:
        asked = await _run_turn(runtime, thread_id="perm", decision="deny")
    assert asked == [f"touch {shlex.quote(str(marker))}"]
    assert not await Workspace(LocalWorkspaceBackend(workspace)).exists(str(marker))

    ws = FastLocalJobWorkspace(Workspace(LocalWorkspaceBackend(workspace)))
    job = await Job.launch(
        ws,
        "python3 -c 'print(chr(88)*4096)'",
        base=str(tmp_path / "limit-jobs"),
        cwd=str(workspace),
        env=None,
        combined=True,
        log_limit=256,
        wait=10.0,
    )
    assert job.process_exit_code == 0
    assert "max_log_bytes=256" in (await job.tail(job.output_path, 4096)).decode()
    await job.cleanup()
