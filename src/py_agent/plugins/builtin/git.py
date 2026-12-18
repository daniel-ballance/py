"""Built-in Git PyPlugin with non-blocking status badge and async /diff, /status commands."""

import asyncio
import shutil
from collections.abc import Sequence
from pathlib import Path

from py_agent.plugins.contracts import CoreCapability, PluginContext, SlashCommand, TuiContribution

GIT_TIMEOUT_SECONDS = 5.0
MAX_DIFF_CHARS = 4000
SHORT_SHA_LEN = 7


def _find_git_head(workspace: Path) -> Path | None:
    current = workspace.resolve()
    for candidate in (current, *current.parents):
        dot_git = candidate / ".git"
        if dot_git.is_dir():
            head = dot_git / "HEAD"
            return head if head.is_file() else None
        if dot_git.is_file():
            content = dot_git.read_text(encoding="utf-8", errors="replace").strip()
            if content.startswith("gitdir:"):
                git_dir = Path(content[len("gitdir:") :].strip())
                resolved = git_dir if git_dir.is_absolute() else (candidate / git_dir).resolve()
                head = resolved / "HEAD"
                return head if head.is_file() else None
    return None


def _git_branch_badge(workspace: Path) -> str:
    head = _find_git_head(workspace)
    if head is None:
        return ""
    try:
        raw = head.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    prefix = "ref: refs/heads/"
    if raw.startswith(prefix):
        branch = raw[len(prefix) :].strip()
        return f"git:{branch}" if len(branch) > 0 else ""
    if len(raw) >= SHORT_SHA_LEN:
        return f"git:{raw[:SHORT_SHA_LEN]}"
    return ""


async def _run_git_async(workspace: Path, *args: str) -> str | None:
    git_bin = shutil.which("git")
    if git_bin is None:
        return None
    try:
        proc = await asyncio.create_subprocess_exec(
            git_bin,
            *args,
            cwd=workspace,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        async with asyncio.timeout(GIT_TIMEOUT_SECONDS):
            stdout, _ = await proc.communicate()
    except OSError, TimeoutError:
        return None
    if proc.returncode != 0:
        return None
    return stdout.decode("utf-8", errors="replace")


async def _format_git_diff(workspace: Path, arg: str) -> str:
    mode = arg.strip().lower()
    args = ("diff", "--stat") if mode in {"", "stat"} else ("diff",)
    output = await _run_git_async(workspace, *args)
    if output is None:
        return "Not inside a git repository."
    stripped = output.strip()
    if len(stripped) == 0:
        return "Working tree has no unstaged diff."
    if len(stripped) > MAX_DIFF_CHARS:
        return f"{stripped[:MAX_DIFF_CHARS]}\n… ({len(stripped) - MAX_DIFF_CHARS} chars omitted)"
    return stripped


async def _format_git_status(workspace: Path) -> str:
    output = await _run_git_async(workspace, "status", "--short", "--branch")
    if output is None:
        return "Not inside a git repository."
    stripped = output.strip()
    return stripped if len(stripped) > 0 else "Clean working tree."


class GitPlugin:
    """Built-in plugin surfacing Git branch state and async /diff, /status commands in the TUI."""

    @property
    def name(self) -> str:
        """Return unique plugin identifier."""
        return "git"

    def core_capabilities(self, ctx: PluginContext, /) -> Sequence[CoreCapability]:
        """Return no extra core capabilities to keep the default agent prompt lean."""
        _ = ctx
        return ()

    def interface_contribution(self, interface: str, ctx: PluginContext, /) -> object | None:
        """Provide Git branch badge and async /diff, /status commands for the TUI."""
        if interface != "tui":
            return None
        workspace = ctx.settings.resolved_workspace
        return TuiContribution(
            commands=(
                SlashCommand(
                    name="diff",
                    description="Show git diff (--stat by default, or `/diff full`).",
                    handler=lambda arg: _format_git_diff(workspace, arg),
                ),
                SlashCommand(
                    name="status",
                    description="Show short git branch and working tree status.",
                    handler=lambda _arg: _format_git_status(workspace),
                ),
            ),
            status_items=(lambda: _git_branch_badge(workspace),),
        )
