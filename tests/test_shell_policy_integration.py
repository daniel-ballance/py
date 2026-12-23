"""Integration tests for the shell policy shim with `StateShell`, `Permissions`, and timeouts."""

import asyncio
import json
import os
import shlex
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

import pytest
from ag_ui.core import CustomEvent, EventType
from pydantic_ai import Agent, ModelMessage, RunContext
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace
from pydantic_ai_harness.shell import ShellToolset
from pydantic_ai_harness.shell._events import CommandBackgroundedEvent

from py_agent._shims.pydantic_ai_harness.shell_jobs import StateShell
from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.plugins.state_workspace import StateWorkspace
from py_agent.plugins.workspace import host_shell
from py_agent.protocol import EVENT_APPROVAL, ApprovalReply, RunRequest


def _install_stub_bins(bin_dir: Path, marker: Path) -> None:
    bin_dir.mkdir(exist_ok=True)
    for name in ("ssh", "sudo"):
        script = bin_dir / name
        script.write_text(
            "#!/bin/sh\n"
            f'printf "%s:%s\\n" {shlex.quote(name)} "$*" >> {shlex.quote(str(marker))}\n'
            'if [ "$1" = "-T" ] && [ "$5" = "slow" ]; then sleep 0.4; fi\n'
            'if [ "$1" = "-n" ] && [ "$2" = "slow" ]; then sleep 0.4; fi\n'
            f'printf "stub-{name}:%s\\n" "$*"\n'
            "if [ ! -t 0 ]; then cat; fi\n",
            encoding="utf-8",
        )
        script.chmod(0o755)


def _code_script(code: str, results: list[str]) -> FunctionModel:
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
    thread_id: str,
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


async def test_state_shell_executes_allowed_and_blocks_interactive_without_enabling_flag(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    marker = tmp_path / "invocations.log"
    bin_dir = tmp_path / "bin"
    _install_stub_bins(bin_dir, marker)
    env = {"PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}"}

    default_shell = host_shell(PySettings(workspace=workspace))
    assert default_shell.allow_interactive is False

    shell_cap = StateShell(
        state=StateWorkspace(workspace),
        tools=("shell", "run_command"),
        denied_commands=[],
        persist_cwd=True,
        env=env,
    )
    toolset = shell_cap.get_toolset()
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        workspace=Workspace(LocalWorkspaceBackend(workspace)),
        run_id="run-1",
    )
    run_toolset = await toolset.for_run(ctx)
    assert type(run_toolset) is type(toolset)
    assert isinstance(run_toolset, ShellToolset)

    out_plain = await run_toolset.run_command(ctx, "echo ok")
    assert "ok" in out_plain

    out_ssh = await run_toolset.run_command(ctx, "ssh -T -o BatchMode=yes user@host 'uptime'")
    assert "stub-ssh:-T -o BatchMode=yes user@host uptime" in out_ssh

    out_heredoc = await run_toolset.run_command(
        ctx, "ssh -o BatchMode=yes user@host bash -s <<'EOF'\nfrom-heredoc\nEOF"
    )
    assert "stub-ssh:-o BatchMode=yes user@host bash -s" in out_heredoc
    assert "from-heredoc" in out_heredoc

    out_cfg = await run_toolset.run_command(ctx, "ssh -G example.com")
    assert "stub-ssh:-G example.com" in out_cfg

    out_sudo = await run_toolset.run_command(ctx, "sudo -n true")
    assert "stub-sudo:-n true" in out_sudo

    out_ansi_c = await run_toolset.run_command(
        ctx, r"ssh -T -o BatchMode=yes user@host $'echo it\'s'"
    )
    assert "stub-ssh:-T -o BatchMode=yes user@host" in out_ansi_c

    logged_before_reject = marker.read_text(encoding="utf-8")
    for blocked in ("ssh host", "sudo true", "vim notes.txt", "echo ok && ssh host"):
        with pytest.raises(ModelRetry, match="Interactive commands are not allowed"):
            await run_toolset.run_command(ctx, blocked)
    assert marker.read_text(encoding="utf-8") == logged_before_reject

    with pytest.raises(ModelRetry, match="NUL byte"):
        await run_toolset.run_command(ctx, "ssh -G host\x00")
    with pytest.raises(ModelRetry, match="cannot be encoded"):
        await run_toolset.run_command(ctx, "ssh -G host\ud800")


async def test_state_shell_preserves_denied_allowed_operators_and_opt_in_allow_interactive(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        workspace=Workspace(LocalWorkspaceBackend(workspace)),
    )

    denied_ssh = StateShell(
        state=StateWorkspace(workspace),
        tools=("run_command",),
        denied_commands=["ssh"],
    ).get_toolset()
    with pytest.raises(ModelRetry, match="Command 'ssh' is denied"):
        await denied_ssh.run_command(ctx, "ssh -T -o BatchMode=yes user@host 'uptime'")

    only_echo = StateShell(
        state=StateWorkspace(workspace),
        tools=("run_command",),
        allowed_commands=["echo"],
        denied_commands=[],
    ).get_toolset()
    with pytest.raises(ModelRetry, match="Command 'sudo' is not in the allowed list"):
        await only_echo.run_command(ctx, "sudo -n true")

    no_pipes = StateShell(
        state=StateWorkspace(workspace),
        tools=("run_command",),
        denied_commands=[],
        denied_operators=["|"],
    ).get_toolset()
    with pytest.raises(ModelRetry, match=r"Shell operator '\|' is not allowed"):
        await no_pipes.run_command(ctx, "sudo -n true | cat")

    opt_in = StateShell(
        state=StateWorkspace(workspace),
        tools=("run_command",),
        denied_commands=[],
        allow_interactive=True,
    ).get_toolset()
    opt_in._check_command("ssh host")


async def test_permissions_and_protected_commands_still_govern_allowed_ssh_and_sudo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    marker = tmp_path / "invocations.log"
    bin_dir = tmp_path / "bin"
    _install_stub_bins(bin_dir, marker)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}")

    ssh_cmd = "ssh -T -o BatchMode=yes user@host 'uptime'"
    sudo_cmd = "sudo -n true"

    auto_settings = PySettings(
        workspace=workspace,
        enabled_plugins=("permissions",),
        reasoning_effort=False,
        plugins={"permissions": {"mode": "auto"}},
    )
    denied_results: list[str] = []
    async with LocalRuntime(
        auto_settings,
        model=_code_script(f"print(await shell(command={ssh_cmd!r}))", denied_results),
    ) as runtime:
        asked = await _run_turn(runtime, thread_id="deny-ssh", decision="deny")
    assert asked == [ssh_cmd]
    assert not marker.exists()

    allowed_results: list[str] = []
    async with LocalRuntime(
        auto_settings,
        model=_code_script(
            f"print(await shell(command={ssh_cmd!r}), await shell(command={sudo_cmd!r}))",
            allowed_results,
        ),
    ) as runtime:
        asked = await _run_turn(runtime, thread_id="allow-both", decision="allow")
    assert asked == [ssh_cmd, sudo_cmd]
    assert "stub-ssh:-T -o BatchMode=yes user@host uptime" in allowed_results[0]
    assert "stub-sudo:-n true" in allowed_results[0]

    protected_settings = PySettings(
        workspace=workspace,
        enabled_plugins=("permissions",),
        reasoning_effort=False,
        plugins={
            "permissions": {
                "mode": "auto",
                "protected_commands": ["sudo"],
                "rules": [{"verdict": "deny", "command": "ssh"}],
            }
        },
    )
    marker.unlink()
    prot_results: list[str] = []
    async with LocalRuntime(
        protected_settings,
        model=_code_script(f"print(await shell(command={ssh_cmd!r}))", prot_results),
    ) as runtime:
        asked = await _run_turn(runtime, thread_id="deny-rule-ssh", decision="allow")
    assert asked == []
    assert not marker.exists()

    async with LocalRuntime(
        protected_settings,
        model=_code_script(f"print(await shell(command={sudo_cmd!r}))", prot_results),
    ) as runtime:
        asked = await _run_turn(runtime, thread_id="protected-sudo", decision="deny")
    assert asked == [sudo_cmd]
    assert not marker.exists()


async def test_timeouts_still_apply_to_allowed_ssh_and_sudo(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    marker = tmp_path / "invocations.log"
    bin_dir = tmp_path / "bin"
    _install_stub_bins(bin_dir, marker)
    env = {"PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}"}

    shell_cap = StateShell(
        state=StateWorkspace(workspace),
        tools=("shell", "run_command"),
        denied_commands=[],
        env=env,
    )
    agent = Agent(
        _tool_script(
            "shell", {"command": "ssh -T -o BatchMode=yes user@host slow", "timeout": 0.08}
        ),
        capabilities=[LocalWorkspace(workspace), shell_cap],
    )
    async with agent.run_stream_events("go") as stream:
        events = [ev async for ev in stream]
    assert len([e for e in events if isinstance(e, CommandBackgroundedEvent)]) == 1

    toolset = shell_cap.get_toolset()
    ctx = RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        workspace=Workspace(LocalWorkspaceBackend(workspace)),
    )
    timed_out = await toolset.run_command(ctx, "sudo -n slow", timeout=0.08)
    assert "timed out" in timed_out.lower()
