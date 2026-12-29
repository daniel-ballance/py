"""Cancelling a turn while its finished reply is being saved must not store the turn twice."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime, load_thread_history
from py_agent.core.session.guarded_store import FencedSqliteStepStore
from py_agent.protocol import RunRequest

type Write = Callable[[FencedSqliteStepStore, object], Awaitable[None]]


@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
@pytest.mark.parametrize(
    ("method", "value"),
    [
        ("append_event", "model_request_completed"),
        ("save_snapshot", "complete"),
        ("append_event", "run_completed"),
    ],
)
async def test_cancel_at_each_final_write_keeps_one_copy_of_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, value: str, *, after: bool
) -> None:
    write: Write = getattr(FencedSqliteStepStore, method)
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / "s.db", reasoning_effort=False)
    replied, reached = asyncio.Event(), []

    async def reply(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield "the whole reply"
        replied.set()

    async with LocalRuntime(settings, model=FunctionModel(stream_function=reply)) as runtime:

        async def cancelling(store: FencedSqliteStepStore, item: object) -> None:
            matches = value in (getattr(item, "kind", None), getattr(item, "state", None))
            first = matches and replied.is_set() and not reached
            if first and not after:
                reached.append(value)
                runtime.cancel("chat")
                await asyncio.sleep(0.05)
            await write(store, item)
            if first and after:
                reached.append(value)
                runtime.cancel("chat")
                await asyncio.sleep(0.05)

        monkeypatch.setattr(FencedSqliteStepStore, method, cancelling)
        async for _ in runtime.run_stream(RunRequest(thread_id="chat", prompt="only once")):
            pass
        history = await load_thread_history(runtime._step_store, "chat")

    assert reached == [value]
    parts = [part for message in history or [] for part in message.parts]
    assert [p.content for p in parts if isinstance(p, UserPromptPart)] == ["only once"]
    assert [p.content for p in parts if isinstance(p, TextPart)] == ["the whole reply"]
