"""Start `agy acp`, open its sessions, and keep one process warm for the first prompt.

An Antigravity process needs about 0.7 s to create its first session and about 10 ms for each
later one, and one process serves every model. `prewarm` pays for the first session, the
FastMCP import and the bridge's first start in the background once a Google AI model is
entered. The first session to connect claims the result. Antigravity does not save a session
that was never prompted, so the warm-up session leaves nothing behind.

Field annotations are evaluated when a dataclass is built, so a field names the bridge through
a type alias: naming the lazy import itself would load FastMCP as soon as this module loads.
"""

import asyncio
import contextlib
import logging
import tempfile
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from pydantic_ai.exceptions import UserError
lazy import acp
lazy from acp import schema

from py_agent._shims.agent_client_protocol.runtime import spawn_acp_agent_process
from py_agent.config import is_offline_models_mode
from py_agent.providers.google_ai.acp_config import (
    ACPConnection,
    ACPThinkingOption,
    acp_command_args,
    build_acp_mcp_server,
    build_acp_system_prompt,
    extract_model_options,
    extract_thinking_option,
)
from py_agent.providers.google_ai.auth import subprocess_env
from py_agent.providers.google_ai.events import IDLE_HOST, AntigravityACPClient
from py_agent.providers.google_ai.provider import GoogleAIProvider
lazy from py_agent.providers._mcp_bridge import FastMCPToolBridge

type Bridge = FastMCPToolBridge

SANDBOX_PREFIX = "py-acp-cwd-"
BRIDGE_SERVER = "py"
WARM_SECONDS = 30
_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ACPProcessLaunch:
    """Parameters required to spawn one Antigravity ACP subprocess."""

    client: object
    binary_path: Path
    disable_telemetry: bool
    env: dict[str, str]
    acp_cwd: str


@dataclass(frozen=True, slots=True)
class ACPSessionLaunch(ACPProcessLaunch):
    """Parameters required to configure one session, on `process` when it already runs."""

    server_name: str
    bridge_url: str
    bridge_headers: dict[str, str]
    effective_instructions: str
    model_name: str
    process: ACPConnection | None = None


async def start_acp_process(
    stack: AsyncExitStack, launch: ACPProcessLaunch
) -> tuple[ACPConnection, object]:
    """Spawn `agy acp` and finish the handshake every session on it shares."""
    conn: ACPConnection
    conn, process = await stack.enter_async_context(
        spawn_acp_agent_process(
            launch.client,
            launch.binary_path,
            acp_command_args(disable_telemetry=launch.disable_telemetry),
            env=launch.env,
            cwd=launch.acp_cwd,
        )
    )
    await conn.initialize(
        protocol_version=acp.PROTOCOL_VERSION,
        client_capabilities=schema.ClientCapabilities(),
        client_info=schema.Implementation(name="py", version="0.1.0"),
    )
    return conn, process


async def open_acp_session(
    stack: AsyncExitStack,
    launch: ACPSessionLaunch,
) -> tuple[ACPConnection, str, ACPThinkingOption | None]:
    """Start `agy acp` unless one is running, set MCP + system prompt, and select the model.

    The thinking option is read after the switch, because each model advertises its own levels.
    """
    conn = launch.process or (await start_acp_process(stack, launch))[0]
    mcp_server = build_acp_mcp_server(
        server_name=launch.server_name, url=launch.bridge_url, headers=launch.bridge_headers
    )
    session_resp = await conn.new_session(
        cwd=launch.acp_cwd,
        mcp_servers=[mcp_server],
        system_prompt=build_acp_system_prompt(launch.effective_instructions),
    )
    model_cfg_id, _ = extract_model_options(session_resp.config_options)
    default_model_options = session_resp.config_options
    selected_model_options = None
    if model_cfg_id is not None:
        with contextlib.suppress(OSError, RuntimeError, ValueError):
            switched = await conn.set_config_option(
                config_id=model_cfg_id, session_id=session_resp.session_id, value=launch.model_name
            )
            selected_model_options = getattr(switched, "config_options", None)
    thinking_option = extract_thinking_option(
        default_model_options if selected_model_options is None else selected_model_options
    )
    return conn, session_resp.session_id, thinking_option


@dataclass(slots=True)
class WarmStart:
    """A started bridge and an `agy acp` process, spawned in `sandbox`, with no session yet."""

    stack: AsyncExitStack
    sandbox: tempfile.TemporaryDirectory[str]
    client: AntigravityACPClient
    conn: ACPConnection | None = None
    process: object = None
    bridge: Bridge | None = None

    @property
    def usable(self) -> bool:
        return self.conn is not None and getattr(self.process, "returncode", None) is None

    async def aclose(self) -> None:
        with contextlib.suppress(OSError, RuntimeError):
            await self.stack.aclose()
        if self.bridge is not None:
            await self.bridge.stop()
        self.sandbox.cleanup()


type _Key = tuple[Path, bool]
_warming: dict[_Key, asyncio.Task[WarmStart | None]] = {}


def _key(provider: GoogleAIProvider) -> _Key | None:
    """Return None when `agy` is missing: the first request reports that, not a warm-up."""
    try:
        return provider.binary.path, provider.disable_telemetry
    except UserError:
        return None


def _pending(key: _Key | None) -> asyncio.Task[WarmStart | None] | None:
    """Ignore a warm start left by another event loop: it cannot be awaited from this one."""
    task = _warming.get(key) if key is not None else None
    return task if task is not None and task.get_loop() is asyncio.get_running_loop() else None


def _take(provider: GoogleAIProvider) -> asyncio.Task[WarmStart | None] | None:
    key = _key(provider)
    return _warming.pop(key) if key is not None and _pending(key) is not None else None


def _load_bridge() -> None:
    """Import FastMCP and uvicorn on a worker thread, so the loop keeps serving meanwhile."""
    _ = FastMCPToolBridge


async def _start_bridge(warm: WarmStart) -> None:
    await asyncio.to_thread(_load_bridge)
    warm.bridge = FastMCPToolBridge(server_name=BRIDGE_SERVER, ignore_tool_summary=True)
    await warm.bridge.start()


async def _first_session(warm: WarmStart, launch: ACPProcessLaunch) -> None:
    warm.conn, warm.process = await start_acp_process(warm.stack, launch)
    await warm.conn.new_session(cwd=launch.acp_cwd, mcp_servers=[], system_prompt=None)


async def _warm(binary: Path, *, disable_telemetry: bool) -> WarmStart | None:
    sandbox = tempfile.TemporaryDirectory(prefix=SANDBOX_PREFIX)
    client = AntigravityACPClient(session=IDLE_HOST)
    warm = WarmStart(AsyncExitStack(), sandbox, client)
    launch = ACPProcessLaunch(client, binary, disable_telemetry, subprocess_env(), sandbox.name)
    try:
        async with asyncio.timeout(WARM_SECONDS), asyncio.TaskGroup() as tasks:
            tasks.create_task(_first_session(warm, launch))
            tasks.create_task(_start_bridge(warm))
    except ExceptionGroup, TimeoutError:
        _log.debug("Antigravity warm start skipped", exc_info=True)
        await warm.aclose()
        return None
    except asyncio.CancelledError:
        await warm.aclose()
        raise
    return warm


def prewarm(provider: GoogleAIProvider) -> None:
    """Warm one process per launch configuration; a failure only means a normal first turn.

    Offline mode forbids contacting a subscription before the user asks for a turn.
    """
    key = _key(provider)
    if key is not None and not is_offline_models_mode() and _pending(key) is None:
        _warming[key] = asyncio.create_task(_warm(key[0], disable_telemetry=key[1]))


async def claim_warm(provider: GoogleAIProvider) -> WarmStart | None:
    """Take the warm start, waiting for one still in flight: it is ahead of a fresh spawn."""
    if (task := _take(provider)) is None:
        return None
    try:
        warm = await asyncio.shield(task)
    except asyncio.CancelledError:
        task.cancel()
        raise
    if warm is not None and not warm.usable:
        await warm.aclose()
        return None
    return warm


async def _stop(task: asyncio.Task[WarmStart | None]) -> None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        if (warm := await task) is not None:
            await warm.aclose()


async def discard_warm(provider: GoogleAIProvider | None = None) -> None:
    """Stop a warm start nobody claimed when its model closes, or every one at shutdown."""
    if provider is not None:
        if (task := _take(provider)) is not None:
            await _stop(task)
        return
    for key in [key for key in _warming if _pending(key) is not None]:
        await _stop(_warming.pop(key))
