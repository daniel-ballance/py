"""ssh and sudo run when they cannot prompt, and stay refused with a useful hint otherwise."""

from pathlib import Path

import pytest
from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace
from pydantic_ai_harness.shell import ShellToolset

from py_agent._shims.pydantic_ai_harness.shell_interactive import cannot_prompt
from py_agent._shims.pydantic_ai_harness.shell_jobs import StateShell
from py_agent.plugins.state_workspace import StateWorkspace

_STUB = """#!/bin/sh
echo "ran $(basename "$0") $*"
cat
"""


@pytest.mark.parametrize(
    "command",
    [
        "sudo -n true",
        "  sudo  -n  -u postgres psql -c 'select 1'",
        "sudo -n ssh -o BatchMode=yes web uptime",
        "ssh -o BatchMode=yes web uptime",
        "ssh -oBatchMode=yes web",
        "ssh -o batchmode=YES web 'df -h | tail -1'",
        "ssh -T -p 2222 -i ~/.ssh/id_ed25519 -o BatchMode=yes me@web.example -- ls",
        "ssh -o ConnectTimeout=5 -o BatchMode=yes web bash -s <<'EOF'\nuptime\nEOF",
        "ssh -G web",
    ],
)
def test_forms_that_never_ask_for_input_are_allowed(command: str) -> None:
    assert cannot_prompt(command)


@pytest.mark.parametrize(
    "command",
    [
        "ssh web",
        "ssh -T web uptime",
        "ssh web -o BatchMode=yes",
        "ssh web 'echo -o BatchMode=yes'",
        "ssh -o BatchMode=no -o BatchMode=yes web",
        "ssh -t -o BatchMode=yes web",
        "ssh -i -oBatchMode=yes web",
        "ssh -o BatchMode=yes",
        "ssh -o 'BatchMode=yes' web",
        "ssh -o $'BatchMode=yes' web",
        "ssh -o ProxyCommand=$(id) -o BatchMode=yes web",
        "ssh;true -o BatchMode=yes web",
        "sudo true",
        "sudo -n",
        "sudo -n vim /etc/hosts",
        "sudo -n ssh web",
        "sudo -n sudo true",
        "sudo -n " * 5_000 + "vim notes",
        "sudo -n\nvim notes",
        "vim notes",
        "echo sudo -n true",
        "",
    ],
)
def test_other_forms_are_not_lifted(command: str) -> None:
    assert not cannot_prompt(command)


def _shell(
    tmp_path: Path, *, denied: tuple[str, ...] = (), allow_interactive: bool = False
) -> tuple[ShellToolset[None], RunContext[None]]:
    project, stubs = tmp_path / "project", tmp_path / "bin"
    project.mkdir()
    stubs.mkdir()
    for name in ("ssh", "sudo"):
        (stubs / name).write_text(_STUB, encoding="utf-8")
        (stubs / name).chmod(0o755)
    shell = StateShell(
        state=StateWorkspace(project),
        tools=("shell", "run_command"),
        denied_commands=list(denied),
        allow_interactive=allow_interactive,
        env={"PATH": f"{stubs}:/usr/bin:/bin"},
    )
    toolset = shell.get_toolset()
    assert isinstance(toolset, ShellToolset)
    workspace = Workspace(LocalWorkspaceBackend(project))
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), workspace=workspace)
    return toolset, ctx


async def test_allowed_commands_run_and_stdin_scripts_arrive(tmp_path: Path) -> None:
    toolset, ctx = _shell(tmp_path)
    ssh = "ssh -o BatchMode=yes web sh -s <<'EOF'\nfrom the script\nEOF"
    remote = await toolset.run_command(ctx, ssh)
    assert "ran ssh -o BatchMode=yes web sh -s" in remote
    assert "from the script" in remote
    assert "ran sudo -n true" in await toolset.run_command(ctx, "sudo -n true")


@pytest.mark.parametrize("command", ["ssh web uptime", "sudo true"])
async def test_refusal_names_the_form_that_works(tmp_path: Path, command: str) -> None:
    toolset, ctx = _shell(tmp_path)
    with pytest.raises(ModelRetry, match="ssh -o BatchMode=yes") as refused:
        await toolset.run_command(ctx, command)
    assert "sudo -n" in str(refused.value)


async def test_every_other_check_still_applies(tmp_path: Path) -> None:
    toolset, ctx = _shell(tmp_path, denied=("sudo",))
    with pytest.raises(ModelRetry, match="'sudo' is denied"):
        await toolset.run_command(ctx, "sudo -n true")
    with pytest.raises(ModelRetry, match="NUL byte"):
        await toolset.run_command(ctx, "ssh -G web\x00")
    with pytest.raises(ModelRetry, match="Interactive commands are not allowed"):
        await toolset.run_command(ctx, "vim notes")
    with pytest.raises(ModelRetry, match="Interactive commands are not allowed"):
        await toolset.run_command(ctx, "ssh-keygen -t ed25519")
    with pytest.raises(ModelRetry, match="ssh -o BatchMode=yes"):
        await toolset.run_command(ctx, "ssh web")


async def test_opting_in_to_interactive_commands_is_unchanged(tmp_path: Path) -> None:
    toolset, ctx = _shell(tmp_path, allow_interactive=True)
    assert "ran ssh web" in await toolset.run_command(ctx, "ssh web")
