"""Stream AG-UI events and keep a quiet connection alive while the user decides."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator

from ag_ui.core import BaseEvent, CustomEvent
from ag_ui.encoder import EventEncoder

from py_agent.protocol import EVENT_QUESTION

KEEPALIVE_SECONDS = 15.0


async def encode_events(
    stream: AsyncIterator[BaseEvent], event: BaseEvent | None, encoder: EventEncoder
) -> AsyncGenerator[str]:
    """Send SSE comments during a user wait without extending ordinary model timeouts."""
    while event is not None:
        yield encoder.encode(event)
        if not isinstance(event, CustomEvent) or event.name != EVENT_QUESTION:
            event = await anext(stream, None)
            continue
        pending = asyncio.ensure_future(anext(stream, None))
        try:
            while not pending.done():
                done, _ = await asyncio.wait({pending}, timeout=KEEPALIVE_SECONDS)
                if not done:
                    yield ": waiting for answer\n\n"
            event = pending.result()
        finally:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
