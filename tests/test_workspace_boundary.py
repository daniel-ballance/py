"""Exercise the TUI against a separate runtime workspace over the real HTTP transport."""

from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from pydantic_ai import ModelMessage, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.step_persistence import InMemoryStepStore

from py_agent.bootstrap.plugins import load_all_plugins
from py_agent.config import PySettings, bundled_skills_dir
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.input.file_index import complete_path_in_text, runtime_paths
from py_agent.interfaces.tui.transcript.widgets import (
    Composer,
    StatusBar,
    SystemNoticeCard,
    ToolCallCard,
)
from py_agent.plugins import PluginRegistry, workspace_files
from py_agent.protocol import RunRequest


def _setup(root: Path) -> PySettings:
    (root / ".py").mkdir(parents=True)
    (root / "guide.md").write_text(f"{root.name} guide")
    (root / f"unique-{root.name}.txt").write_text(f"{root.name} only")
    (root / ".py/notes.md").write_text(f"{root.name} notes")
    return PySettings(workspace=root, enabled_plugins=(), project_trusted=True)


@pytest.mark.tui
async def test_connected_prompt_and_client_shell_have_independent_workspaces(
    tmp_path: Path,
) -> None:
    client = _setup(tmp_path / "client")
    server = _setup(tmp_path / "runtime")
    (client.workspace / "CLAUDE.md").write_text("client context")
    (server.workspace / "README.md").write_text("runtime context")
    (server.workspace / "other.txt").write_text("unrequested content")
    captured = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        captured.append(str(messages[-1]))
        yield "done"

    async with LocalRuntime(server, model=FunctionModel(stream_function=stream)) as runtime:
        transport = httpx2.ASGITransport(app=create_http_app(runtime))
        remote = RemoteHttpRuntime("http://test", transport=transport)
        app = PyApp(remote, client, thread_id="main")
        async with app.run_test(size=(120, 44)) as pilot:
            await app.workers.wait_for_complete()
            banner = str(app.query_one("#welcome-banner").render())
            assert "README.md" in banner
            assert "CLAUDE.md" not in banner
            assert "unique-runtime.txt" in app._state.workspace_files
            assert "unique-client.txt" not in app._state.workspace_files
            await app._handle_slash_command("/session")
            await pilot.pause()
            stats = "".join(str(app.query(SystemNoticeCard).last().render()).split())
            stats = stats.replace("~/", f"{Path.home()}/")
            assert str(server.resolved_session_db) in stats
            assert str(client.resolved_session_db) not in stats
            composer = app.query_one(Composer)
            for line, expected in [
                ("open unique-", "open unique-runtime.txt"),
                ("!cat unique-", "!cat unique-client.txt"),
                ("!!cat unique-", "!!cat unique-client.txt"),
                ("  !cat unique-", "  !cat unique-client.txt"),
            ]:
                composer.clear_input()
                composer.insert(line)
                await pilot.press("tab")
                await pilot.pause()
                assert composer.text == expected
            for command in ("!!echo private-output", "!cat guide.md; echo @other.txt"):
                composer.load_text(command)
                await pilot.press("enter")
                await app._bang.wait_all()
            assert "$ " in str(app.query(ToolCallCard).last()._header_view.render())
            composer.load_text("Read @guide.md and @unique-client.txt please")
            await pilot.press("enter")
            assert app._active_task is not None
            await app._active_task
            assert len(captured) == 1
            assert "runtime guide" in captured[0]
            assert "client guide" in captured[0]
            assert "TUI client" in captured[0]
            assert "private-output" not in captured[0]
            assert "client only" not in captured[0]
            assert "unrequested content" not in captured[0]
            snapshot = str(await remote.load_messages_snapshot("main"))
            assert "runtime guide" in snapshot
            assert "client only" not in snapshot


@pytest.mark.tui
async def test_notes_and_reload_use_only_the_server(tmp_path: Path) -> None:
    client = _setup(tmp_path / "client")
    server = _setup(tmp_path / "runtime")
    server.enabled_plugins = ("notes",)
    directory = server.workspace / ".py/plugins"
    directory.mkdir()
    asset = bundled_skills_dir() / "py/assets/hybrid_plugin.py.example"
    (directory / "notes.py").write_text(asset.read_text())
    registry = PluginRegistry()
    load_all_plugins(registry, server, include_entry_points=False)

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "ok"

    async with LocalRuntime(
        server, plugins=registry, model=FunctionModel(stream_function=stream)
    ) as runtime:
        transport = httpx2.ASGITransport(app=create_http_app(runtime))
        remote = RemoteHttpRuntime("http://test", transport=transport)
        app = PyApp(remote, client, thread_id="main")
        async with app.run_test(size=(120, 36)) as pilot:
            await app.workers.wait_for_complete()
            assert "notes:1" in str(app.query_one(StatusBar).render())
            await app._handle_slash_command("/notes")
            await pilot.pause()
            assert "runtime notes" in str(app.query(SystemNoticeCard).last().render())
            await app._handle_slash_command("/notes clear")
            await pilot.pause()
            assert "notes:" not in str(app.query_one(StatusBar).render())
            assert not (server.workspace / ".py/notes.md").exists()
            assert (client.workspace / ".py/notes.md").read_text() == "client notes"
            (server.workspace / "new.md").touch()
            await app._handle_slash_command("/reload")
            assert "new.md" in app._state.workspace_files
            assert "unique-client.txt" not in app._state.workspace_files


async def test_references_are_explicit_bounded_and_workspace_relative(tmp_path: Path) -> None:
    settings = _setup(tmp_path / "runtime")
    root = settings.workspace
    (tmp_path / "unrelated.txt").write_text("unrelated text")
    (root / "external").symlink_to(tmp_path / "unrelated.txt")
    (root / "oversize.txt").write_text("Z" * 50000)
    received = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        prompt = next(part for part in messages[-1].parts if isinstance(part, UserPromptPart))
        received.append(str(prompt.content))
        yield "ok"

    async with LocalRuntime(
        settings, model=FunctionModel(stream_function=stream), step_store=InMemoryStepStore()
    ) as runtime:
        assert runtime.session_info("plain").session_db is None
        assert "external" not in await runtime.catalog.workspace_paths()
        assert not await runtime.catalog.workspace_paths("../")
        assert not await runtime.catalog.workspace_paths("ext")
        for name, refs in (
            ("plain", ()),
            ("attached", ("oversize.txt", "external", "../unrelated.txt")),
        ):
            request = RunRequest(thread_id=name, prompt="Check @oversize.txt", file_references=refs)
            _ = [ev async for ev in runtime.run_stream(request)]
    assert "ZZZ" not in received[0]
    assert received[1].count("Z") == 24000
    assert "unrelated text" not in received[1]
    assert "(truncated)" in received[1]


@pytest.mark.tui
@pytest.mark.parametrize("failure", ["unavailable", "offline"])
async def test_missing_remote_listing_has_no_local_fallback(tmp_path: Path, failure: str) -> None:
    client = _setup(tmp_path / "client")
    server = _setup(tmp_path / "server")

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield "ok"

    async with LocalRuntime(server, model=FunctionModel(stream_function=stream)) as runtime:
        transport = httpx2.ASGITransport(app=create_http_app(runtime))

        async def handle(request: httpx2.Request) -> httpx2.Response:
            if request.url.path == "/workspace/paths":
                if failure == "offline":
                    msg = "disconnected"
                    raise httpx2.ConnectError(msg, request=request)
                return httpx2.Response(404)
            return await transport.handle_async_request(request)

        remote = RemoteHttpRuntime("http://test", transport=httpx2.MockTransport(handle))
        app = PyApp(remote, client, thread_id="existing")
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            assert app._state.workspace_files == []
            composer = app.query_one(Composer)
            for text, expected in [("open gui", "open gui"), ("!!cat gui", "!!cat guide.md")]:
                composer.clear_input()
                composer.insert(text)
                await pilot.press("tab")
                await pilot.pause()
                assert composer.text == expected


async def test_optional_workspace_catalog_absent(tmp_path: Path, monkeypatch) -> None:
    runtime = LocalRuntime(_setup(tmp_path / "server"), model="test")
    monkeypatch.setattr(runtime, "_catalog", object())
    assert await runtime_paths(runtime.catalog) == []
    assert await complete_path_in_text(None, "guide", 5) is None
    transport = httpx2.ASGITransport(app=create_http_app(runtime))
    async with httpx2.AsyncClient(base_url="http://test", transport=transport) as client:
        response = await client.get("/workspace/paths")
        assert response.status_code == 404
        assert response.json() == []


def test_workspace_attachment_budget_and_text_boundaries(tmp_path: Path) -> None:
    root = _setup(tmp_path / "workspace").workspace
    (root / "multi").write_text("a😀b")
    (root / "invalid").write_bytes(bytes([255]))
    (root / "malformed").write_bytes(b"a\xffbc")
    (root / "unfinished").write_bytes(b"a\xf0\x9f")
    (root / "alias").symlink_to(root / "guide.md")
    (root / "outside").symlink_to(tmp_path, target_is_directory=True)
    assert not workspace_files.complete_path_token(root, "outside/")
    assert not workspace_files.complete_path_token(root, "missing/")
    expand = workspace_files.expand_at_file_references
    assert expand("@invalid", root) == "@invalid"
    assert expand("@malformed", root, max_file_bytes=2) == "@malformed"
    assert expand("@unfinished", root) == "@unfinished"
    assert expand("@multi", root, max_file_bytes=0) == "@multi"
    assert expand("query", root, references=("bad\0file",)) == "query"
    assert expand("@guide.md @alias", root).count("workspace guide") == 1
    limited = expand("@multi @guide.md", root, max_total_bytes=3)
    assert "a\n... (truncated)" in limited
    assert "workspace guide" not in limited


def test_file_removed_before_read_is_skipped(tmp_path: Path, monkeypatch) -> None:
    root = _setup(tmp_path / "workspace").workspace
    original = workspace_files._read_bounded_text

    def remove_first(path: Path, limit: int):
        path.unlink()
        return original(path, limit)

    monkeypatch.setattr(workspace_files, "_read_bounded_text", remove_first)
    assert workspace_files.expand_at_file_references("@guide.md", root) == "@guide.md"
