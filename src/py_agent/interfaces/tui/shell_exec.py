"""Direct `! <cmd>` (in-context) and `!! <cmd>` (no-context) shell execution for the TUI."""

import asyncio
import json
import os
import shutil
import signal
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from textual.containers import VerticalScroll

from py_agent.interfaces.tui.tool_card import ToolCallCard

DIRECT_SHELL_TIMEOUT_SECONDS = 60.0
MAX_CONTEXT_OUTPUT_CHARS = 4000
MAX_SHELL_BYTES = 128 * 1024


async def _collect(proc: asyncio.subprocess.Process) -> tuple[str, int]:
    """Drain the pipe even when the rest of the output will be omitted."""
    if proc.stdout is None:
        msg = "Missing shell output stream."
        raise RuntimeError(msg)
    data = bytearray()
    try:
        async with asyncio.timeout(DIRECT_SHELL_TIMEOUT_SECONDS):
            while chunk := await proc.stdout.read(65536):
                data.extend(chunk[: MAX_SHELL_BYTES + 1 - len(data)])
            code = await proc.wait()
    except TimeoutError, asyncio.CancelledError, OSError:
        with suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        await proc.communicate()
        raise
    text = data[:MAX_SHELL_BYTES].decode("utf-8", errors="replace").strip()
    if len(data) > MAX_SHELL_BYTES:
        text += "\n… (truncated)"
    return text, code


async def execute_direct_shell(command: str, cwd: Path) -> tuple[str, int]:
    """Execute one shell command non-blockingly in cwd and return (combined_output, exit_code)."""
    shell_bin = shutil.which("sh") or "/bin/sh"
    try:
        proc = await asyncio.create_subprocess_exec(
            shell_bin,
            "-c",
            command,
            cwd=cwd,
            start_new_session=os.name == "posix",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        return await _collect(proc)
    except TimeoutError:
        return f"Command timed out after {DIRECT_SHELL_TIMEOUT_SECONDS:.0f}s.", 124
    except OSError as exc:
        return str(exc), 1


def format_shell_context_block(command: str, output: str, exit_code: int) -> str:
    """Format a user `! <cmd>` run for injection into the next agent prompt."""
    clipped = (
        f"{output[:MAX_CONTEXT_OUTPUT_CHARS]}\n… (truncated)"
        if len(output) > MAX_CONTEXT_OUTPUT_CHARS
        else output
    )
    body = clipped if len(clipped) > 0 else "(no output)"
    return f"[User shell command on the TUI client]\n$ {command}\n{body}\n(exit code: {exit_code})"


async def run_bang_command(
    command: str,
    cwd: Path,
    transcript: VerticalScroll,
    *,
    include_in_context: bool,
) -> str | None:
    """Mount a Pi-style shell ToolCallCard, run command, and optionally return a context block."""
    card = ToolCallCard(
        "shell",
        f"bang-{uuid4().hex[:10]}",
        custom_renderer=lambda _name, _args: f"client shell · {command}",
    )
    card.append_args(json.dumps({"command": command}))
    try:
        await transcript.mount(card)
        await card.finalize_args()
        transcript.scroll_end(animate=False)
        output, exit_code = await execute_direct_shell(command, cwd)
    except asyncio.CancelledError:
        card.set_result("Client command cancelled.", is_error=True)
        raise
    payload = output
    if exit_code != 0:
        status_line = json.dumps({"pid": 0, "exit_code": exit_code})
        payload = f"{output}\n{status_line}" if len(output) > 0 else status_line
    card.set_result(payload)
    if not include_in_context:
        card.append_footer_note("excluded from context")
        return None
    return format_shell_context_block(command, output, exit_code)


def parse_bang_input(raw_prompt: str) -> tuple[str, bool]:
    """Parse `! <cmd>` (in-context) or `!! <cmd>` (out-of-context) into `(cmd, include)`."""
    include_in_context = not raw_prompt.startswith("!!")
    cmd = raw_prompt[2:].strip() if not include_in_context else raw_prompt[1:].strip()
    return cmd, include_in_context


class BangShellBuffer:
    """Tracks in-flight `!`/`!!` tasks and pending shell context blocks for the next prompt."""

    def __init__(self) -> None:
        self._pending: list[str] = []
        self._tasks: set[asyncio.Task[None]] = set()

    def clear_context(self) -> None:
        """Detach the old conversation before cancelling its commands."""
        self._pending = []
        self.cancel()

    def cancel(self) -> None:
        """Allow a command already cleaning up its process to finish."""
        for task in self._tasks:
            if not task.cancelling():
                task.cancel()

    def prepend_to_prompt(self, prompt: str) -> str:
        """Consume and prepend any pending `!` shell output blocks onto the next user prompt."""
        if len(self._pending) == 0:
            return prompt
        prefix = "\n\n".join(self._pending)
        self._pending.clear()
        return f"{prefix}\n\n{prompt}"

    def submit(
        self,
        prompt: str,
        cwd: Path,
        transcript: VerticalScroll,
        refresh: Callable[[], object] | None,
    ) -> None:
        """Run a client command and refresh panels only for a shared local workspace."""
        command, include = parse_bang_input(prompt)
        if not command:
            msg = "Usage: !<cmd> (in context) or !!<cmd>"
            raise ValueError(msg)
        task = self.launch(command, cwd, transcript, include_in_context=include)
        if refresh is not None:
            task.add_done_callback(lambda done: None if done.cancelled() else refresh())

    def launch(
        self,
        command: str,
        cwd: Path,
        transcript: VerticalScroll,
        *,
        include_in_context: bool,
    ) -> asyncio.Task[None]:
        """Run one `!`/`!!` command asynchronously and store its context block if enabled."""
        pending = self._pending

        async def _runner() -> None:
            block = await run_bang_command(
                command,
                cwd,
                transcript,
                include_in_context=include_in_context,
            )
            if block is not None:
                pending.append(block)

        task = asyncio.create_task(_runner())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def wait_all(self) -> None:
        """Await any currently running direct shell commands."""
        if len(self._tasks) > 0:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
