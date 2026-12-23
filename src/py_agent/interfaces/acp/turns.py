"""One submitted ACP prompt, from validation to being inserted or refused."""

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import NAMESPACE_OID, uuid4, uuid5

from acp import RequestError
from acp.experimental.v2 import schema as acp

from py_agent.interfaces.acp.config import Controls
from py_agent.interfaces.acp.content import Block, make_request
from py_agent.protocol import RunRequest


def consume_exception[T](future: asyncio.Future[T]) -> None:
    if not future.cancelled():
        future.exception()


def failed(message: str, usage: acp.Usage | None = None) -> acp.IdleSessionStateUpdate:
    return acp.IdleSessionStateUpdate(
        stop_reason="error", error=acp.Error(code=-32603, message=message), usage=usage
    )


def request_cancelled() -> RequestError:
    return RequestError(-32800, "Request cancelled")


def turn_error(idle: acp.IdleSessionStateUpdate) -> RequestError:
    """Describe an unsuccessful turn as the error response to its prompt."""
    if idle.error is not None:
        return RequestError(idle.error.code, idle.error.message)
    return request_cancelled()


def keyed_message_id(thread: str, key: str) -> str:
    """Derive the message ID from an idempotency key without exposing the key."""
    return f"user-{uuid5(NAMESPACE_OID, json.dumps([thread, key])).hex}"


@dataclass(eq=False)
class Turn:
    """One submitted prompt. `admitted` settles when its message is inserted or refused."""

    request: RunRequest
    echo: acp.UserMessageUpdate
    admitted: asyncio.Future[None]
    key_id: str | None

    @property
    def message_id(self) -> str:
        return self.echo.message_id

    def insert(self) -> None:
        if not self.admitted.done():
            self.admitted.set_result(None)

    def reject(self, error: RequestError) -> None:
        if not self.admitted.done():
            self.admitted.set_exception(error)


def prepare(controls: Controls, blocks: Sequence[Block], key_id: str | None = None) -> Turn:
    """Validate a prompt now, so a held one keeps the model and effort it was sent with."""
    message_id = key_id or f"user-{uuid4().hex}"
    admitted: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    admitted.add_done_callback(consume_exception)
    return Turn(
        request=make_request(controls, blocks, message_id=message_id),
        echo=acp.UserMessageUpdate(message_id=message_id, content=list(blocks)),
        admitted=admitted,
        key_id=key_id,
    )
