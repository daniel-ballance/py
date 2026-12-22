"""Claude Code binary discovery and subscription auth helpers for `claude:`."""

import asyncio
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from pydantic_ai.exceptions import UserError

from py_agent._shims.claude_agent_sdk.cli import CLAUDE_API_KEY_ENV_VARS, find_bundled_claude_cli
from py_agent.config import PySettings, stripped_env

PROVIDER_NAME = "claude"
_SYSTEM_CLAUDE_PATHS: tuple[Path, ...] = (
    Path.home() / ".local" / "bin" / "claude",
    Path.home() / ".claude" / "local" / "claude",
    Path.home() / ".npm-global" / "bin" / "claude",
    Path("/usr/local/bin/claude"),
)


@dataclass(frozen=True, slots=True)
class ClaudeBinaryInfo:
    """Resolved Claude Code binary path and discovery source."""

    path: Path
    source: str


def resolve_claude_binary(
    cli_path: str | Path | None = None,
    *,
    settings: PySettings | None = None,
) -> ClaudeBinaryInfo:
    """Resolve Claude Code binary: explicit path -> SDK bundled -> system PATH/known paths."""
    configured = (
        Path(cli_path)
        if cli_path is not None
        else (settings.claude_cli_path if settings is not None else None)
    )
    if configured is not None:
        expanded = configured.expanduser()
        if not expanded.is_file():
            msg = f"Configured Claude Code binary does not exist: {expanded}"
            raise UserError(msg)
        if not os.access(expanded, os.X_OK):
            msg = f"Configured Claude Code binary is not executable: {expanded}"
            raise UserError(msg)
        return ClaudeBinaryInfo(path=expanded, source="configured")

    bundled = find_bundled_claude_cli()
    if bundled is not None:
        return ClaudeBinaryInfo(path=bundled, source="bundled")

    on_path = shutil.which("claude")
    if on_path is not None:
        return ClaudeBinaryInfo(path=Path(on_path), source="system")
    for candidate in _SYSTEM_CLAUDE_PATHS:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return ClaudeBinaryInfo(path=candidate, source="system")

    msg = (
        "No Claude Code binary found on PATH or bundled in `claude-agent-sdk`. "
        "Install Claude Code, run `uv sync --extra claude`, or set `PY_CLAUDE_CLI_PATH`."
    )
    raise UserError(msg)


def subprocess_env() -> dict[str, str]:
    """Return environment stripped of Anthropic API keys so `claude:` uses subscription auth."""
    return stripped_env(CLAUDE_API_KEY_ENV_VARS)


def is_claude_authenticated(
    cli_path: str | Path | None = None,
    *,
    settings: PySettings | None = None,
) -> bool:
    """Check whether Claude Code is installed and has local OAuth credentials."""
    try:
        resolve_claude_binary(cli_path, settings=settings)
    except UserError:
        return False
    creds = Path.home() / ".claude" / ".credentials.json"
    return creds.is_file() and creds.stat().st_size > 0


async def login_interactive(
    *,
    cli_path: str | Path | None = None,
    settings: PySettings | None = None,
) -> str:
    """Authenticate Claude Code interactively via `<claude> auth login`."""
    binary = resolve_claude_binary(cli_path, settings=settings)
    proc = await asyncio.create_subprocess_exec(
        str(binary.path),
        "auth",
        "login",
        env=subprocess_env(),
    )
    returncode = await proc.wait()
    if returncode != 0:
        msg = (
            f"`{binary.path} auth login` exited with status {returncode}. "
            "Complete authentication in Claude Code and try again."
        )
        raise UserError(msg)
    return f"Signed in to Claude Code ({binary.source}: {binary.path})."
