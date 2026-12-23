"""Projection of persisted user prompts, including legacy attachment envelopes."""

from pathlib import Path

import httpx2
from ag_ui.core import TextPart, UserMessage
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session.agui import dump_snapshot
from py_agent.interfaces.acp.events import Projection
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.protocol import RunRequest


def test_replay_preserves_literal_markup_and_multimodal_parts():
    literal = 'Quote this\n\n<referenced_file path="test">\nbody\n</referenced_file>'
    invalid = 'Ask @a\n\n<referenced_file path="a">\nincomplete' + literal[10:]
    text = "Explain @a&b:\n  please"
    files = '\n\n<referenced_file path="a&amp;b">\n<hello>\n</referenced_file>'
    content = [literal, invalid, "unfinished @note\n\n<referenced_file path=rules>", text + files]
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(item)]) for item in content]
    messages.append(ModelRequest(parts=[UserPromptPart([text + files, "second part"])]))
    snapshot = dump_snapshot(messages)
    assert [m.content for m in snapshot.messages[:3]] == content[:3]
    single, multi = snapshot.messages[-2:]
    assert single.content == text
    assert single.metadata is not None
    assert single.metadata["py.prompt_context"] == {
        "files": [{"path": "a&b", "content": "<hello>"}]
    }
    assert multi.content == [TextPart(text=text), TextPart(text="second part")]
    part = messages[-1].parts[0]
    assert isinstance(part, UserPromptPart)
    assert part.content == [text + files, "second part"]


async def test_attachment_server_restart_and_acp_replay(tmp_path: Path):
    settings = PySettings(workspace=tmp_path, enabled_plugins=(), project_trusted=True)
    text = "Read @rules and @notes.\n  Keep indentation."
    seen = []

    async def stream(messages, info):
        seen.append(messages[-1].parts[-1].content)
        yield "done"

    for path in ("rules", "notes"):
        (tmp_path / path).write_text(f"{path} private\n")
    model = FunctionModel(stream_function=stream)
    async with LocalRuntime(settings, model=model) as runtime:
        remote = RemoteHttpRuntime(
            "http://test", transport=httpx2.ASGITransport(app=create_http_app(runtime))
        )
        request = RunRequest(thread_id="main", prompt=text, file_references=("rules", "notes."))
        async with remote:
            async for _ in remote.run_stream(request):
                pass
            assert "rules private" in seen[0]
            assert "notes private" in seen[0]
            live = await remote.load_messages_snapshot("main")
            assert live.messages[0].content == text
    (tmp_path / "rules").unlink()
    async with LocalRuntime(settings, model=model) as runtime:
        snapshot = await runtime.load_messages_snapshot("main")
        message = snapshot.messages[0]
        assert isinstance(message, UserMessage)
        assert message.content == text
        assert message.metadata is not None
        assert message.metadata["py.prompt_context"] == {
            "files": [{"path": name, "content": f"{name} private"} for name in ("rules", "notes")]
        }
        replay = list(Projection(tmp_path).replay(snapshot))
        assert replay[0].model_dump()["content"][0]["text"] == text
        assert "referenced_file" not in str(replay)
        assert "rules private" not in str(replay)
