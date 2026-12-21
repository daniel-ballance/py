"""Git panel integration across the TUI and local and HTTP runtimes."""

import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.panels import DiffNotice
from py_agent.interfaces.tui.session.extensions import index_commands
from py_agent.interfaces.tui.transcript.widgets import StatusBar, SystemNoticeCard
from py_agent.plugins import GitPlugin, PluginRegistry
from py_agent.plugins.builtin import git


def _git(repo: Path, *args: str) -> str:
    executable = shutil.which("git")
    assert executable is not None
    return subprocess.run(
        [executable, *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _repo(root: Path, branch: str) -> Path:
    repo = root / branch
    repo.mkdir()
    _git(repo, "init", "-b", branch)
    path = repo / f"{branch}[1].txt"
    path.write_text("original\n")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-m", "start")
    return path


async def _stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    assert "index version" not in str(messages)
    assert "working version" not in str(messages)
    yield "ok"


def _footer(app: PyApp) -> str:
    return str(app.query_one("#status-bar", StatusBar).render())


@pytest.mark.tui
async def test_remote_git_uses_server_checkout_and_keeps_patch_out_of_history(
    tmp_path: Path,
) -> None:
    client = _repo(tmp_path, "client")
    server = _repo(tmp_path, "server")
    client.write_text("private client file\n")
    server.write_text("index version\n")
    _git(server.parent, "add", ".")
    server.write_text("working version [bold]\n")
    settings = PySettings(workspace=server.parent, enabled_plugins=("git",))
    async with LocalRuntime(settings, model=FunctionModel(stream_function=_stream)) as runtime:
        transport = httpx2.ASGITransport(app=create_http_app(runtime))
        remote = RemoteHttpRuntime("http://test", transport=transport)
        app = PyApp(remote, PySettings(workspace=client.parent, no_plugins=True), thread_id="main")
        async with app.run_test(size=(120, 40)) as pilot:
            await app.workers.wait_for_complete()
            assert "(server)" in _footer(app)
            assert "(client)" not in _footer(app)
            await app._handle_slash_command("/status")
            await pilot.pause()
            status = str(app.query(SystemNoticeCard).last().render())
            assert "## server" in status
            assert "MM server[1].txt" in status
            assert "client" not in status
            await app._handle_slash_command("/diff")
            card = app.query_one(DiffNotice)
            assert "server[1].txt" in str(card.render())
            assert "working version" not in str(card.render())
            server.write_text("later change\n")
            await pilot.press("ctrl+o")
            assert "+working version [bold]" in str(card.render())
            assert "-index version" in str(card.render())
            assert await pilot.click(card)
            assert "working version" not in str(card.render())
            await app._handle_slash_command("/diff staged full")
            staged = str(app.query(DiffNotice).last().render())
            assert "Staged changes" in staged
            assert "-original" in staged
            assert "+index version" in staged
            assert "later change" not in staged
            _git(server.parent, "switch", "-c", "updated")
            await app._start_prompt_turn("ok", display_text="ok")
            assert app._active_task is not None
            await app._active_task
            assert app._stream.last_assistant_text == "ok"
            assert "(updated)" in _footer(app)


@pytest.mark.tui
async def test_connect_does_not_add_client_git_commands_to_disabled_runtime(tmp_path: Path) -> None:
    client = _repo(tmp_path, "client")
    server = PySettings(workspace=tmp_path, no_plugins=True)
    async with LocalRuntime(server, model=FunctionModel(stream_function=_stream)) as runtime:
        transport = httpx2.ASGITransport(app=create_http_app(runtime))
        remote = RemoteHttpRuntime("http://test", transport=transport)
        app = PyApp(remote, PySettings(workspace=client.parent), thread_id="main")
        async with app.run_test():
            await app.workers.wait_for_complete()
            assert "(client)" not in _footer(app)
            assert "/diff" not in app._commands.help_text()
            assert "/status" not in app._commands.help_text()
            assert app._extensions.panels.review_entries() == []
            with pytest.raises(ValueError, match="Unknown session panel"):
                await remote.catalog.session_panel("git", "main", "status")


async def test_git_worktree_detached_head_and_bounded_output(tmp_path: Path, monkeypatch) -> None:
    path = _repo(tmp_path, "base")
    worktree = tmp_path / "worktree"
    _git(path.parent, "worktree", "add", "--detach", str(worktree))
    short_sha = _git(worktree, "rev-parse", "--short", "HEAD")
    settings = PySettings(workspace=worktree, enabled_plugins=("git",))
    plugins = PluginRegistry([GitPlugin()])
    assert not plugins.agent_capabilities(settings)
    assert not plugins.tui_extensions(settings)
    async with LocalRuntime(
        settings, plugins=plugins, model=FunctionModel(stream_function=_stream)
    ) as runtime:
        panel = runtime.catalog.session_panel
        monkeypatch.setenv("GIT_DIR", str(path.parent / ".git"))
        badge = await panel("git", "test")
        assert badge.badge == f"({short_sha})"
        assert not badge.detail
        assert not badge.notice
        assert "no unstaged diff" in (await panel("git", "test", "diff stat")).notice
        assert "No staged changes" in (await panel("git", "test", "diff staged")).notice
        (worktree / path.name).write_text("+" * (git.MAX_OUTPUT_BYTES * 4))
        diff = await panel("git", "test", "diff full")
        assert diff.expanded
        assert diff.detail.endswith("Git output truncated.")
        assert len(diff.detail) <= git.MAX_OUTPUT_BYTES
        for arg in ("diff --cached", "status --help", "diff stat full", "diff staged staged"):
            with pytest.raises(ValueError, match="Usage"):
                await panel("git", "test", arg)


async def test_git_panel_without_repository_or_executable(tmp_path: Path, monkeypatch) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=("git",))
    async with LocalRuntime(settings, model=FunctionModel(stream_function=_stream)) as runtime:
        panel = runtime.catalog.session_panel
        assert not (await panel("git", "main")).badge
        assert "Not inside a git repository" in (await panel("git", "main", "status")).notice
        monkeypatch.setenv("PATH", "")
        with pytest.raises(ValueError, match="Git is unavailable"):
            await panel("git", "main", "diff")


def test_panel_secondary_commands_obey_normal_collision_checks(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=("git",))
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=_stream))
    app = PyApp(runtime, settings)
    panels = app._extensions.panels
    spec = GitPlugin.panel
    assert spec is not None
    extension = panels.extension({"git": spec})
    duplicate = panels.extension({"other": spec.model_copy(update={"command": "other"})})
    with pytest.raises(ValueError, match="/diff"):
        index_commands([extension, duplicate])


async def test_git_unusual_paths_clean_diff_format_and_midline_truncation(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "special"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    spaced = repo / "dir b" / "a `file` café.txt"
    spaced.parent.mkdir(parents=True)
    spaced.write_text("one\n")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-m", "init")

    settings = PySettings(workspace=repo, enabled_plugins=("git",))
    async with LocalRuntime(settings, model=FunctionModel(stream_function=_stream)) as runtime:
        panel = runtime.catalog.session_panel
        clean_unstaged = await panel("git", "main", "diff full")
        assert clean_unstaged.detail == ""
        assert clean_unstaged.detail_format == "diff"
        assert "no unstaged diff" in clean_unstaged.notice

        clean_staged = await panel("git", "main", "diff staged full")
        assert clean_staged.detail == ""
        assert clean_staged.detail_format == "diff"
        assert "No staged changes" in clean_staged.notice

        spaced.write_text("two\n")
        diff_view = await panel("git", "main", "diff full")
        assert diff_view.detail_format == "diff"
        assert "-one" in diff_view.detail
        assert "+two" in diff_view.detail

    # Mid-line byte truncation drops incomplete trailing record and respects byte cap
    monkeypatch.setattr(git, "MAX_OUTPUT_BYTES", 80)
    monkeypatch.setattr(git, "MAX_OUTPUT_LINES", 5)
    raw_midline = b"line1\nline2\n" + b"x" * 100
    formatted = git._format_output(raw_midline)
    assert formatted.endswith(git._TRUNCATION_MARKER)
    assert "xxx" not in formatted
    assert len(formatted.encode("utf-8")) <= 80

    # Line count truncation
    raw_lines = b"a\nb\nc\nd\ne\nf\ng\n"
    formatted_lines = git._format_output(raw_lines)
    assert formatted_lines.endswith(git._TRUNCATION_MARKER)
    assert "f" not in formatted_lines

    # Truncation fitting inside tight byte cap trims preceding lines
    raw_tight = b"0123456789abcde\n" * 6
    formatted_tight = git._format_output(raw_tight)
    assert formatted_tight.endswith(git._TRUNCATION_MARKER)
    assert len(formatted_tight.encode("utf-8")) <= 80
