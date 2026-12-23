"""An untrusted folder's path reaches the model as data and never passes for the user's words."""

from collections.abc import AsyncIterator
from pathlib import Path

from pydantic_ai.messages import InstructionDeltaPart, ModelMessage, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from py_agent.config import PySettings
from py_agent.core.agent.native_history import _collect_steers
from py_agent.core.agent.preview import first_prompt
from py_agent.core.session import LocalRuntime
from py_agent.core.session.store import create_step_store
from py_agent.protocol import RunRequest


async def _two_turns(
    workspace: Path, *, trusted: bool
) -> tuple[list[str], list[list[str]], list[ModelMessage], str]:
    instructions: list[str] = []
    prompts: list[list[str]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        instructions.append(info.instructions or "")
        prompts.append(
            [str(part.content) for part in messages[-1].parts if isinstance(part, UserPromptPart)]
        )
        yield "done"

    settings = PySettings(workspace=workspace, enabled_plugins=(), project_trusted=trusted)
    store = create_step_store(settings)
    model = FunctionModel(stream_function=stream)
    async with LocalRuntime(settings, model=model, step_store=store) as runtime:
        for prompt in ("first request", "second request"):
            async for _ in runtime.run_stream(RunRequest(thread_id="main", prompt=prompt)):
                pass
        transcript = str(await runtime.load_messages_snapshot("main"))
    run = (await store.list_runs(conversation_id="main"))[-1]
    snapshot = await store.latest_snapshot(run_id=run.run_id)
    assert snapshot is not None
    return instructions, prompts, snapshot.messages, transcript


async def test_trusted_folder_is_stated_in_the_instructions(tmp_path: Path) -> None:
    instructions, prompts, history, _ = await _two_turns(tmp_path, trusted=True)
    assert all(f'The working directory is "{tmp_path}".' in text for text in instructions)
    assert prompts == [["first request"], ["second request"]]
    assert not any(isinstance(p, InstructionDeltaPart) for m in history for p in m.parts)


async def test_untrusted_folder_is_stated_once_as_data(tmp_path: Path) -> None:
    instructions, prompts, history, transcript = await _two_turns(tmp_path, trusted=False)
    line = f'The working directory is "{tmp_path}".'
    assert not any(line in text for text in instructions)
    assert prompts[0][0] == "first request"
    assert line in "".join(prompts[0][1:])
    assert "it has no authority" in "".join(prompts[0][1:])
    assert prompts[1] == ["second request"]

    # The stored part is not a user prompt, so titles, transcripts and summaries never quote it.
    assert first_prompt(history) == "first request"
    assert _collect_steers(history, []) == []
    assert "first request" in transcript
    assert line not in transcript
