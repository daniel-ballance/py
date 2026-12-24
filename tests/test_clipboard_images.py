"""Image paste is an explicit attachment, not a text paste or a filename."""

import asyncio
import base64
from pathlib import Path

import httpx2
import pytest
from ag_ui.core import RunFinishedEvent, RunStartedEvent
from pydantic_ai import BinaryContent
from pydantic_ai.models.function import FunctionModel
from textual import events

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.input import clipboard, composer
from py_agent.interfaces.tui.input.clipboard import PastedImage, clipboard_content
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.transcript.widgets import UserMessageCard
from tests.tui_runtime import ScriptedRuntime, finish_turn

_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


async def _png() -> bytes:
    return _PNG


@pytest.mark.parametrize(
    ("raw", "kind"),
    [(_PNG, "png"), (b"GIF89a", "gif"), (b"RIFF1234WEBP", "webp"), (b"\xff\xd8\xff", "jpeg")],
)
def test_clipboard_formats(raw: bytes, kind: str) -> None:
    result = clipboard_content(raw, 1)
    assert isinstance(result, PastedImage)
    assert result.source.mime_type == f"image/{kind}"
    assert base64.b64decode(result.source.value) == raw
    assert clipboard_content(b"data:image/png;base64," + base64.b64encode(raw), 1) == result


def test_unsafe_clipboard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clipboard, "_MAX_IMAGE", 1)
    for raw in (_PNG, b"\x00foo", b"data:image/png;base64,AAAA", b"\xff"):
        with pytest.raises(ValueError, match=r"^$|decode"):
            clipboard_content(raw, 1)


@pytest.mark.tui
async def test_paste_image_as_attachment_and_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(composer, "read_system_clipboard", _png)
    runtime = ScriptedRuntime(
        events=[
            RunStartedEvent(thread_id="s-new-1", run_id="r"),
            RunFinishedEvent(thread_id="s-new-1", run_id="r"),
        ]
    )
    app = PyApp(runtime, PySettings(workspace=tmp_path))
    async with app.run_test(size=(60, 18)) as pilot:
        box = app.query_one(Composer)
        await pilot.press("ctrl+v", "ctrl+v")
        await pilot.pause()
        assert box.text == "[image #1 PNG][image #2 PNG]"
        box.load_text("describe [image #2 PNG]")
        await pilot.press("enter")
        await finish_turn(app)
        await pilot.pause()
        (request,) = runtime.requests
        assert request.prompt == "describe [image #2 PNG]"
        (image,) = request.images
        assert base64.b64decode(image.value) == _PNG
        assert request.prompt == app.query_one(UserMessageCard).prompt
        assert not box.images
        assert not box._pastes
        box.post_message(events.Paste(_PNG.decode(errors="replace")))
        await pilot.pause()
        assert box.text == "[image #3 PNG]"
        await pilot.press("ctrl+c")
        assert not box.images
        assert not box.text
        assert not box._pastes
        await pilot.press("ctrl+c")
        assert not app.is_running


@pytest.mark.tui
async def test_image_followup_restore_and_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(composer, "read_system_clipboard", _png)
    gate = asyncio.Event()
    runtime = ScriptedRuntime(
        gate=gate,
        events=[
            RunStartedEvent(thread_id="s-new-1", run_id="r"),
            RunFinishedEvent(thread_id="s-new-1", run_id="r"),
        ],
    )
    app = PyApp(runtime, PySettings(workspace=tmp_path))
    async with app.run_test() as pilot:
        box = app.query_one(Composer)
        await pilot.press("a", "enter")
        await runtime.started.wait()
        await pilot.press("ctrl+v", "enter")
        await pilot.pause()
        (item,) = app._state.queued_prompts
        assert item.revise("edit " + item.display)
        await pilot.press("alt+up")
        await pilot.pause()
        assert box.text == "edit [image #1 PNG]"
        assert len(box.images) == 1
        await pilot.press("enter", "escape")
        await pilot.pause()
        assert box.text == "edit [image #1 PNG]"
        assert len(box.images) == 1
        gate.set()
        await finish_turn(app)
        await pilot.press("enter")
        await finish_turn(app)
        assert len(runtime.requests[-1].images) == 1


@pytest.mark.tui
async def test_image_failed_admission_and_invalid_paste(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(composer, "read_system_clipboard", _png)
    app = PyApp(ScriptedRuntime(raise_on_stream=ValueError("no")), PySettings(workspace=tmp_path))
    async with app.run_test() as pilot:
        box = app.query_one(Composer)
        box.read_only = True
        box._paste_bytes(_PNG)
        box.read_only = False
        box._paste_bytes(b"\xfa")
        assert not box.text
        await pilot.press("ctrl+v", "enter")
        await finish_turn(app)
        assert box.text == "[image #1 PNG]"
        assert len(box.images) == 1
        box.load_text("!cat [image #1 PNG]")
        await pilot.press("enter")
        assert box.text.startswith("!cat")


@pytest.mark.tui
async def test_image_bytes_reach_connected_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []

    async def stream(messages, info):
        seen.append(messages[-1].parts[0].content)
        yield "done"

    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    monkeypatch.setattr(composer, "read_system_clipboard", _png)
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as runtime:
        remote = RemoteHttpRuntime(
            "http://test", transport=httpx2.ASGITransport(app=create_http_app(runtime))
        )
        app = PyApp(remote, settings)
        async with app.run_test() as pilot:
            await pilot.press("ctrl+v", "enter")
            await finish_turn(app)
            await pilot.pause()
            assert app.query_one(UserMessageCard).prompt == "[image #1 PNG]"
        (parts,) = seen
        (image,) = [part for part in parts if isinstance(part, BinaryContent)]
        assert image.data == _PNG
        assert image.media_type == "image/png"
        assert "[image #1 PNG]" in parts


async def test_clipboard_reader_timeout_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "wl-paste"
    script.write_text("#!/bin/sh\nexec /bin/sleep 10\n")
    script.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(clipboard, "CLIPBOARD_TIMEOUT_SECONDS", 0.1)
    assert await clipboard.read_system_clipboard() is None
    script.write_text("#!/bin/sh\nprintf hello")
    assert await clipboard.read_system_clipboard() == b"hello"
    assert clipboard.format_paste_marker(1, "x" * 600) == "[paste #1 600 chars]"
