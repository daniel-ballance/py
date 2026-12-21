"""Antigravity CLI (`agy`) discovery and Google account auth helpers for `google-ai:`."""

import asyncio
import shutil
from dataclasses import dataclass
from pathlib import Path

from pydantic_ai.exceptions import UserError

from py_agent._shims.antigravity_cli.bridge import has_antigravity_auth_dir
from py_agent.config import PySettings, stripped_env

PROVIDER_NAME = "google-ai"
_API_KEY_ENV_VARS: tuple[str, ...] = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
_SYSTEM_AGY_PATHS: tuple[Path, ...] = (
    Path("~/.local/bin/agy"),
    Path("/usr/local/bin/agy"),
)


@dataclass(frozen=True, slots=True)
class AntigravityBinaryInfo:
    """Resolved Antigravity CLI (`agy`) binary path and discovery source."""

    path: Path
    source: str


def resolve_antigravity_binary(
    cli_path: str | Path | None = None,
    *,
    settings: PySettings | None = None,
) -> AntigravityBinaryInfo:
    """Resolve the `agy` binary path for `agy acp`."""
    configured = (
        Path(cli_path)
        if cli_path is not None
        else (settings.google_ai_cli_path if settings is not None else None)
    )
    if configured is not None:
        expanded = configured.expanduser()
        if not expanded.is_file():
            msg = f"Configured Antigravity CLI binary does not exist: {expanded}"
            raise UserError(msg)
        return AntigravityBinaryInfo(path=expanded, source="configured")

    on_path = shutil.which("agy")
    if on_path is not None:
        return AntigravityBinaryInfo(path=Path(on_path), source="system")
    for candidate in _SYSTEM_AGY_PATHS:
        path = candidate.expanduser()
        if path.is_file():
            return AntigravityBinaryInfo(path=path, source="system")

    msg = (
        "Antigravity CLI (`agy`) not found on PATH. "
        "Install Google Antigravity CLI or set `PY_GOOGLE_AI_CLI_PATH`."
    )
    raise UserError(msg)


def subprocess_env() -> dict[str, str]:
    """Return environment stripped of Gemini API keys so `google-ai:` uses Google account auth."""
    return stripped_env(_API_KEY_ENV_VARS)


def has_antigravity_credentials(
    cli_path: str | Path | None = None,
    *,
    settings: PySettings | None = None,
) -> bool:
    """Check whether `agy` is installed and has local Antigravity auth state."""
    try:
        resolve_antigravity_binary(cli_path, settings=settings)
    except UserError:
        return False
    return has_antigravity_auth_dir()


async def login_interactive(
    *,
    cli_path: str | Path | None = None,
    settings: PySettings | None = None,
) -> str:
    """Authenticate Antigravity interactively via `agy acp --login`."""
    binary = resolve_antigravity_binary(cli_path, settings=settings)
    proc = await asyncio.create_subprocess_exec(
        str(binary.path),
        "acp",
        "--login",
        env=subprocess_env(),
    )
    returncode = await proc.wait()
    if returncode != 0:
        msg = (
            f"`{binary.path} acp --login` exited with status {returncode}. "
            "Complete Google authentication and try again."
        )
        raise UserError(msg)
    return f"Signed in to Google Antigravity ({binary.source}: {binary.path})."
