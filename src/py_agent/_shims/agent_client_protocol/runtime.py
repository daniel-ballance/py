"""SHIM(agent-client-protocol): Adapt partial clients and agents to the full ACP protocols.

The SDK types both sides of a connection against full protocols, including unsupported RPCs.

Remove when: review-by: 2027-06-01
"""

import asyncio
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any, cast

lazy import acp


def spawn_acp_agent_process(
    client: object,
    binary_path: Path,
    args: list[str],
    *,
    env: dict[str, str],
    cwd: str,
) -> AbstractAsyncContextManager[tuple[Any, Any]]:
    """Spawn an ACP agent subprocess with stderr discarded to prevent 64 KiB pipe deadlocks."""
    return acp.spawn_agent_process(
        cast("Any", client),
        str(binary_path),
        *args,
        env=env,
        cwd=cwd,
        transport_kwargs={"stderr": asyncio.subprocess.DEVNULL},
    )


def acp_v1_handler(handler: object) -> acp.Agent:
    """Adapt a partial agent to the SDK, which discovers optional RPCs at runtime."""
    return cast("acp.Agent", handler)
