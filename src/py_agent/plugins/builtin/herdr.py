"""Opt-in lifecycle reports to the Herdr pane that launched this TUI."""

import asyncio
import time
from contextlib import suppress

from py_agent.config import herdr_pane
from py_agent.plugins.contracts import PluginContext, PyPlugin, TuiActivity, TuiExtension

_MAX_RESUME_BYTES = 8192


def _resume(activity: TuiActivity, options: tuple[str, ...]) -> tuple[str, ...]:
    session = activity.session_id
    if session is None or not session:
        return ()
    argv = (
        "py",
        f"--session={session}",
        f"--model={activity.session_model}",
        f"--reasoning={activity.effort}",
        *options,
    )
    if any("'" in arg or not arg.isprintable() for arg in argv):
        return ()
    if len("\0".join(argv).encode()) >= _MAX_RESUME_BYTES:
        return ()
    return ("--agent-session-id", session, "--", *argv)


class HerdrReporter:
    """Serialize reports, coalescing stale updates while the CLI is running."""

    def __init__(self, binary: str, pane: str, options: tuple[str, ...]) -> None:
        self.binary = binary
        self.pane = pane
        self.options = options
        self._seq = 0
        self._latest: TuiActivity | None = None
        self._task: asyncio.Task[None] | None = None

    def update(self, activity: TuiActivity) -> None:
        if self._latest == activity:
            return
        self._latest = activity
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._flush())

    async def _send(self, command: str, *args: str) -> None:
        self._seq = max(self._seq + 1, time.time_ns() // 1000)
        argv = [
            self.binary,
            "pane",
            command,
            self.pane,
            "--source",
            "py",
            "--agent",
            "py",
            "--seq",
            str(self._seq),
            *args,
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(proc.wait(), 0.5)
            finally:
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()
        except OSError, ValueError, TimeoutError:
            return

    async def _flush(self) -> None:
        while (activity := self._latest) is not None:
            await self._send(
                "report-agent",
                "--state",
                activity.state,
                *_resume(activity, self.options),
            )
            if activity == self._latest:
                await self._send(
                    "report-metadata",
                    "--applies-to-source",
                    "py",
                    "--display-agent",
                    f"Py: {activity.model}",
                )
            if activity == self._latest:
                return

    async def close(self) -> None:
        if self._task is not None:
            self._latest = None
            await self._task
            await self._send("report-metadata", "--clear-display-agent")
            await self._send("release-agent")


class HerdrPlugin(PyPlugin):
    name = "herdr"
    description = "Report TUI state, model and local session resume to the current Herdr pane."

    def tui_extension(self, ctx: PluginContext) -> TuiExtension | None:
        if (target := herdr_pane()) is None:
            return None
        binary, pane = target
        options = [f"--workspace={ctx.workspace}"]
        if ctx.settings.active_agent is not None:
            options.append(f"--agent={ctx.settings.active_agent}")
        if not ctx.settings.project_trusted:
            options.append("--no-trust")
        return TuiExtension(activity=HerdrReporter(binary, pane, tuple(options)))
