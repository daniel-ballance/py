"""Read-only Git commands and branch badge for the runtime workspace."""

import asyncio
import shutil
from contextlib import suppress
from pathlib import Path

from py_agent.config import stripped_env
from py_agent.plugins.contracts import PluginContext, PyPlugin
from py_agent.protocol import PanelSpec, PanelView

GIT_TIMEOUT_SECONDS = 5.0
MAX_OUTPUT_BYTES = 128 * 1024
MAX_OUTPUT_LINES = 2000
_USAGE = "Usage: /status or /diff [staged] [stat|full]"
_GIT_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY")


async def _read_output(proc: asyncio.subprocess.Process) -> tuple[int, str]:
    """Keep memory bounded even when Git produces an unusually large patch."""
    if proc.stdout is None:
        msg = "Missing Git output stream."
        raise RuntimeError(msg)
    try:
        data = await proc.stdout.readexactly(MAX_OUTPUT_BYTES + 1)
    except asyncio.IncompleteReadError as exc:
        data = exc.partial
        code = await proc.wait()
    else:
        code = 0
    finally:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.communicate()
    lines = data[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace").splitlines()
    if len(data) > MAX_OUTPUT_BYTES or len(lines) > MAX_OUTPUT_LINES:
        lines = [*lines[:MAX_OUTPUT_LINES], "… Git output truncated."]
    return code, "\n".join(lines)


async def _git(workspace: Path, *args: str) -> tuple[int, str]:
    executable = shutil.which("git")
    if executable is None:
        msg = "Git is unavailable on the runtime host."
        raise ValueError(msg)
    try:
        async with asyncio.timeout(GIT_TIMEOUT_SECONDS):
            proc = await asyncio.create_subprocess_exec(
                executable,
                "--no-pager",
                "--no-optional-locks",
                "-c",
                "core.fsmonitor=false",
                "-c",
                "color.status=false",
                *args,
                cwd=workspace,
                env=stripped_env(_GIT_ENV),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            return await _read_output(proc)
    except TimeoutError as exc:
        msg = "Git timed out in the runtime workspace."
        raise ValueError(msg) from exc
    except OSError as exc:
        msg = "Unable to run Git in the runtime workspace."
        raise ValueError(msg) from exc


async def _badge(workspace: Path) -> str:
    code, branch = await _git(workspace, "symbolic-ref", "--quiet", "--short", "HEAD")
    if code == 1:
        code, branch = await _git(workspace, "rev-parse", "--short", "HEAD")
    return f"({branch})" if not code and branch else ""


async def _diff(workspace: Path, args: list[str]) -> PanelView:
    staged = "staged" in args
    mode = [arg for arg in args if arg != "staged"]
    if args.count("staged") > 1 or mode not in ([], ["stat"], ["full"]):
        raise ValueError(_USAGE)
    code, output = await _git(
        workspace,
        "diff",
        "--patch-with-stat",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        *(["--cached"] if staged else []),
        "--",
    )
    if code:
        return PanelView(notice="Unable to read the Git diff.")
    if not output:
        return PanelView(
            notice="No staged changes." if staged else "Working tree has no unstaged diff."
        )
    stats, _, patch = output.partition("\n\n")
    title = "Staged changes" if staged else "Unstaged changes"
    return PanelView(
        notice=f"{title}\n{stats}",
        detail=patch,
        detail_format="diff",
        expanded=mode == ["full"],
    )


class GitPlugin(PyPlugin):
    """Serve one workspace badge and two user commands without adding agent tools."""

    name = "git"
    description = "Git branch, status and expandable staged or unstaged diffs."
    panel = PanelSpec(
        command="status",
        description="Show the runtime repository's branch and working tree status.",
        extra_commands={"diff": "Show changes with /diff [staged] [stat|full]."},
        events="py.workspace",
        live_commands=True,
    )

    async def session_panel(self, ctx: PluginContext, thread_id: str, argument: str) -> PanelView:
        _ = thread_id
        workspace = ctx.workspace
        badge = await _badge(workspace)
        if not argument:
            return PanelView(badge=badge)
        if not badge:
            return PanelView(notice="Not inside a git repository.")
        match argument.lower().split():
            case ["status"]:
                code, status = await _git(workspace, "status", "--short", "--branch")
                view = PanelView(notice="Unable to read Git status." if code else status)
            case ["diff", *args]:
                view = await _diff(workspace, args)
            case _:
                raise ValueError(_USAGE)
        view.badge = badge
        return view
