"""Shared scripted model and runtime helpers for Code Mode REPL store tests."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import EventType
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.protocol import RunRequest


def repl_settings(workspace: Path, *, plugins: tuple[str, ...] = ()) -> PySettings:
    return PySettings(
        workspace=workspace,
        enabled_plugins=plugins,
        reasoning_effort=False,
        project_trusted=True,
    )


def assert_undefined(output: str, name: str) -> None:
    assert "NameError" in output or "unresolved-reference" in output, output
    assert name in output, output


class ScriptedCodeModel(FunctionModel):
    def __init__(self) -> None:
        super().__init__(
            stream_function=self.stream,
            profile=ModelProfile(context_window=200_000),
        )
        self.history: list[list[ModelMessage]] = []
        self.queue: list[tuple[str, bool]] = []
        self.call_index = 0
        self.after_tool_return: asyncio.Event | None = None
        self.resume_after_return: asyncio.Event | None = None

    async def stream(
        self, messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        self.history.append(messages)
        if self.queue:
            code, restart = self.queue.pop(0)
            self.call_index += 1
            payload = {"code": code, **({"restart": True} if restart else {})}
            call = DeltaToolCall(
                name="run_code",
                json_args=json.dumps(payload),
                tool_call_id=f"call_{self.call_index}",
            )
            yield {0: call}
            return
        if self.after_tool_return is not None:
            self.after_tool_return.set()
        if self.resume_after_return is not None:
            await self.resume_after_return.wait()
        yield "Done"


async def run_snippet(
    runtime: LocalRuntime,
    model: ScriptedCodeModel,
    thread: str,
    code: str,
    *,
    restart: bool = False,
) -> str:
    model.queue.append((code, restart))
    events = [
        ev async for ev in runtime.run_stream(RunRequest(thread_id=thread, prompt="Run snippet"))
    ]
    assert events[-1].type == EventType.RUN_FINISHED, events[-1]
    for message in reversed(model.history[-1]):
        for part in reversed(message.parts):
            if isinstance(part, ToolReturnPart) and part.tool_name == "run_code":
                return str(part.content)
    pytest.fail("No run_code ToolReturnPart found in model history")
