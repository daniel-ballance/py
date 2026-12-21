"""Headless Textual Pilot + ASGI RemoteHttpRuntime integration tests for diff review."""

import asyncio
import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from pydantic_ai.messages import ModelMessage, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.ask_user import AskUserRequest, Question, QuestionOption
from textual.widgets import Input, OptionList, Static
from textual.widgets.text_area import Selection

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp, PyCommandProvider
from py_agent.interfaces.tui.chrome.panels import DiffNotice, PluginPanels
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.modals.model_modal import ModelPickerModal
from py_agent.interfaces.tui.prompts.approvals import ApprovalDialog
from py_agent.interfaces.tui.prompts.questions import QuestionDialog
from py_agent.interfaces.tui.review import (
    MAX_REVIEW_NOTES,
    TRUNCATION_SENTINEL,
    DiffReview,
    parse_patch,
)
from py_agent.interfaces.tui.transcript.widgets import SystemNoticeCard
from py_agent.protocol import ApprovalRequest, PanelView, SkillSummary


def _git(repo: Path, *args: str) -> str:
    executable = shutil.which("git")
    assert executable is not None
    return subprocess.run(
        [executable, *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _init_repo(root: Path, name: str, files: dict[str, str]) -> Path:
    repo = root / name
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", name)
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-m", "init")
    return repo


async def _ok_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    _ = (messages, info)
    yield "ok"


async def _collect_provider(app: PyApp, query: str = "") -> tuple[list[str], list[str]]:
    provider = PyCommandProvider(app.screen)
    disc = [str(hit.text) async for hit in provider.discover()]
    hits = [str(hit.text) async for hit in provider.search(query)] if query else []
    return disc, hits


def _review_status(review: DiffReview) -> str:
    return str(review.query_one("#review-status", Static).render())


async def _press(pilot, *keys: str) -> None:
    await pilot.press(*keys)
    await pilot.pause()


async def _add_note(pilot, review: DiffReview, text: str) -> None:
    await _press(pilot, "enter")
    assert review.editing
    review.query_one("#review-input", Input).value = text
    await _press(pilot, "enter")
    assert not review.editing


@pytest.mark.tui
async def test_f1_captured_snapshot_preserves_draft_selection_paste_and_undo(
    tmp_path: Path,
) -> None:
    server = _init_repo(
        tmp_path,
        "server",
        {"alpha.py": "one\ntwo\nthree\n", "beta.py": "b1\nb2\n"},
    )
    client = _init_repo(tmp_path, "client", {"client.txt": "client\n"})
    (server / "alpha.py").write_text("one\nchanged_alpha\nthree\n")
    (server / "beta.py").write_text("b1\nchanged_beta\n")

    settings = PySettings(workspace=server, enabled_plugins=("git",))
    async with LocalRuntime(settings, model=FunctionModel(stream_function=_ok_stream)) as runtime:
        transport = httpx2.ASGITransport(app=create_http_app(runtime))
        remote = RemoteHttpRuntime("http://test", transport=transport)
        app = PyApp(remote, PySettings(workspace=client, no_plugins=True), thread_id="main")
        async with app.run_test(size=(120, 40)) as pilot:
            await app.workers.wait_for_complete()
            disc, hits = await _collect_provider(app, "review")
            assert {"Review unstaged diff", "Review staged diff"} <= set(disc)
            assert "Review captured diff" not in disc
            assert any("Review unstaged diff" in h for h in hits)

            await app._handle_slash_command("/diff")
            await pilot.pause()
            assert "F1 review" in str(app.query_one(DiffNotice).render())
            (server / "alpha.py").write_text("one\nlater_on_disk\nthree\n")
            assert "Review captured diff" in (await _collect_provider(app))[0]

            composer = app.query_one("#composer", Composer)
            composer.focus()
            composer._handle_paste_text("p1\np2\np3\np4\np5")
            assert composer.text.startswith("[paste #1")
            composer.load_text(f"Draft {composer.text} tail")
            reversed_sel = Selection((0, len(composer.text)), (0, 6))
            composer.selection, saved_draft = reversed_sel, composer.text

            {lbl: cb for lbl, _, cb in app.query_one(PluginPanels).review_entries()}[
                "Review captured diff"
            ]()
            await pilot.pause()
            assert isinstance(app.screen, DiffReview)
            review = app.screen

            await _press(pilot, "n")
            await _add_note(pilot, review, "check captured alpha hunk")
            for blocked in ("!ls", "/help"):
                composer.load_text(blocked)
                await _press(pilot, "escape")
                assert isinstance(app.screen, DiffReview)
                assert "! or /" in _review_status(review)

            composer.load_text(saved_draft)
            composer.selection = reversed_sel
            await _press(pilot, "escape")
            assert not isinstance(app.screen, DiffReview)
            body = composer.text
            assert "Review · unstaged · `alpha.py`" in body
            assert "+changed_alpha" in body
            assert "later_on_disk" not in body
            assert composer.selection == reversed_sel
            assert "p1\np2\np3\np4\np5" in composer.expand_text(body)
            composer.action_undo()
            await pilot.pause()
            assert composer.text == saved_draft


@pytest.mark.tui
async def test_modal_navigation_views_editing_deletion_and_discard_cancel(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        "nav",
        {"alpha.py": "one\ntwo\nthree\n", "beta.py": "b1\nb2\n"},
    )
    (repo / "alpha.py").write_text("one\nchanged_alpha\nthree\n")
    (repo / "beta.py").write_text("b1\nchanged_beta\n")
    settings = PySettings(workspace=repo, enabled_plugins=("git",))
    async with LocalRuntime(settings, model=FunctionModel(stream_function=_ok_stream)) as runtime:
        app = PyApp(runtime, settings, thread_id="main")
        async with app.run_test(size=(120, 40)) as pilot:
            await app.workers.wait_for_complete()
            await app._handle_slash_command("/diff review")
            await pilot.pause()
            assert isinstance(app.screen, DiffReview)
            review = app.screen
            opt_list = review.query_one("#review-list", OptionList)

            await _press(pilot, "enter")
            assert not review.editing
            assert "Select a hunk or line" in _review_status(review)

            await _press(pilot, "f")
            assert opt_list.highlighted is not None
            assert opt_list.highlighted > 0
            await _press(pilot, "b")
            assert opt_list.highlighted == 0
            await _press(pilot, "n")
            assert opt_list.highlighted == 1

            await _press(pilot, "enter", "enter")
            assert review.editing
            assert "Enter a note" in _review_status(review)
            review.query_one("#review-input", Input).value = "hunk note"
            await _press(pilot, "enter")
            await _press(pilot, "down", "down")
            await _add_note(pilot, review, "keep old two?")

            await _press(pilot, "tab", "f", "enter", "tab")
            assert review.editing
            await _press(pilot, "escape", "down", "x")
            assert "Removed review note." in _review_status(review)
            await _press(pilot, "tab", "x")
            assert "No review note" in _review_status(review)
            await _press(pilot, "d", "z", "escape")
            assert isinstance(app.screen, DiffReview)
            assert "Discard cancelled." in _review_status(review)
            await _press(pilot, "d", "enter")
            assert not isinstance(app.screen, DiffReview)


@pytest.mark.tui
async def test_slash_diff_review_clean_invalid_discard_and_60x18_layout(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, "repo", {"file.py": "a\nb\n"})
    settings = PySettings(workspace=repo, enabled_plugins=("git",))
    async with LocalRuntime(settings, model=FunctionModel(stream_function=_ok_stream)) as runtime:
        app = PyApp(runtime, settings, thread_id="main")
        async with app.run_test(size=(60, 18)) as pilot:
            await app.workers.wait_for_complete()
            await app._handle_slash_command("/diff review full")
            await pilot.pause()
            assert "Usage: /diff [staged] [stat|full|review]" in str(
                app.query(SystemNoticeCard).last().render()
            )
            await app._handle_slash_command("/diff review")
            await pilot.pause()
            assert "no unstaged diff" in str(app.query(SystemNoticeCard).last().render())

            (repo / "file.py").write_text("a\nb_staged\n")
            _git(repo, "add", ".")
            await app._handle_slash_command("/diff review staged")
            await pilot.pause()
            assert isinstance(app.screen, DiffReview)
            assert app.screen.query_one("#review-list", OptionList).size.height > 0

            await pilot.press("d")
            await pilot.pause()
            assert not isinstance(app.screen, DiffReview)

            panels = app.query_one(PluginPanels)
            staged_cb = next(
                cb for label, _, cb in panels.review_entries() if label == "Review staged diff"
            )
            staged_cb()
            await pilot.pause()
            await pilot.pause()
            assert isinstance(app.screen, DiffReview)
            await pilot.press("n")
            await _add_note(pilot, app.screen, "discard me")
            await pilot.press("d", "enter")
            await pilot.pause()
            assert not isinstance(app.screen, DiffReview)
            assert app.query_one("#composer", Composer).text == ""


async def _wait_for_active(app: PyApp, pilot, started: asyncio.Event) -> None:
    await asyncio.wait_for(started.wait(), 5)
    for _ in range(50):
        if app._state.turn_state.is_active:
            return
        await pilot.pause(0.02)


@pytest.mark.tui
async def test_active_held_turn_steer_followup_attachments_and_turn_finish(
    tmp_path: Path, streaming_asgi_transport
) -> None:
    repo = _init_repo(
        tmp_path,
        "srv",
        {
            "trap.txt": "SECRET_TRAP_CONTENT\n",
            "real.txt": "REAL_ATTACHMENT_CONTENT\n",
            "code.py": "x = 1\n",
        },
    )
    (repo / "code.py").write_text("x = '@trap.txt'\n")
    started, release = asyncio.Event(), asyncio.Event()
    received_prompts: list[list[str]] = []

    async def held_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = info
        received_prompts.append(
            [str(p.content) for m in messages for p in m.parts if isinstance(p, UserPromptPart)]
        )
        if len(received_prompts) == 1:
            yield "working..."
            started.set()
            await release.wait()
            yield " part1"
            return
        yield "done"

    settings = PySettings(workspace=repo, enabled_plugins=("git",))
    async with LocalRuntime(settings, model=FunctionModel(stream_function=held_stream)) as runtime:
        transport = streaming_asgi_transport(create_http_app(runtime))
        remote = RemoteHttpRuntime("http://test", transport=transport)
        app = PyApp(remote, PySettings(workspace=tmp_path, no_plugins=True), thread_id="main")
        async with app.run_test(size=(120, 40)) as pilot:
            await app.workers.wait_for_complete()
            await app._start_prompt_turn("initial turn", display_text="initial turn")
            await _wait_for_active(app, pilot, started)
            assert app._state.turn_state.is_active

            await app._handle_slash_command("/diff review")
            await _press(pilot, "down", "down", "down")
            assert isinstance(app.screen, DiffReview)
            await _add_note(pilot, app.screen, "check @real.txt")
            await _press(pilot, "escape")
            assert app._state.turn_state.is_active

            composer = app.query_one("#composer", Composer)
            assert "Note: check @real.txt" in composer.text
            await _press(pilot, "enter")
            composer.load_text("followup note")
            await _press(pilot, "alt+enter")

            await app._handle_slash_command("/diff review")
            await _press(pilot, "n", "enter")
            assert isinstance(app.screen, DiffReview)
            app.screen.query_one("#review-input", Input).value = "still typing"
            release.set()
            assert app._active_task is not None
            await app._active_task
            await pilot.pause()
            assert isinstance(app.screen, DiffReview)
            assert app.screen.editing
            assert app.focused is app.screen.query_one("#review-input", Input)
            await _press(pilot, "escape", "escape")

            all_text = "\n".join(p for batch in received_prompts for p in batch)
            assert "REAL_ATTACHMENT_CONTENT" in all_text
            assert "SECRET_TRAP_CONTENT" not in all_text
            assert "followup note" in all_text


@pytest.mark.tui
async def test_remapped_keys_refresh_reconciliation_and_modal_stacking(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, "r", {"f.py": "h1\nh2\nh3\na\nb\nc\n"})
    (repo / "f.py").write_text("h1\nh2\nh3\na\nb_new\nc\n")
    remapped = PySettings(
        workspace=repo,
        enabled_plugins=("git",),
        keybindings={
            "tui.select.down": "f8",
            "tui.select.up": "f9",
            "tui.select.confirm": "f11",
            "tui.select.cancel": "f10",
        },
    )
    async with LocalRuntime(remapped, model=FunctionModel(stream_function=_ok_stream)) as runtime:
        app = PyApp(runtime, remapped, thread_id="main")
        async with app.run_test(size=(120, 40)) as pilot:
            await app.workers.wait_for_complete()
            await app._handle_slash_command("/diff review")
            await pilot.pause()
            assert isinstance(app.screen, DiffReview)
            review = app.screen
            opt_list = review.query_one("#review-list", OptionList)

            await _press(pilot, "f8", "f8", "f8", "f8", "f8", "f8", "f9", "f8", "f11")
            assert review.editing
            await _press(pilot, "j", "k", "f11")
            assert not review.editing

            await _press(pilot, "ctrl+l")
            assert isinstance(app.screen, ModelPickerModal)
            await _press(pilot, "f10")
            assert isinstance(app.screen, DiffReview)
            assert app.focused is opt_list

            approval = ApprovalRequest(
                id="a1", agent="main", tool="shell", arguments={"command": "echo hi"}, reason="ok"
            )
            app.push_screen(ApprovalDialog(approval))
            await pilot.pause()
            assert isinstance(app.screen, ApprovalDialog)
            await _press(pilot, "f10")

            opts = [QuestionOption(label="Yes"), QuestionOption(label="No")]
            ask = AskUserRequest(
                id="q1", questions=[Question(header="H", question="Q?", options=opts)]
            )
            app.push_screen(QuestionDialog(ask))
            await pilot.pause()
            assert isinstance(app.screen, QuestionDialog)
            await _press(pilot, "f10")
            assert isinstance(app.screen, DiffReview)

            (repo / "f.py").write_text("p1\np2\np3\nh1\nh2\nh3\na\nb_new\nc\n")
            await _press(pilot, "r")
            await app.workers.wait_for_complete()
            assert "1 moved" in _review_status(review)

            (repo / "f.py").write_text("h1\nh2\nh3\na\nb\nc\n")
            await _press(pilot, "r")
            await app.workers.wait_for_complete()
            assert "1 stale" in _review_status(review)
            await _press(pilot, "f10")
            assert (
                "(stale on refresh; original location)" in app.query_one("#composer", Composer).text
            )


@pytest.mark.tui
async def test_refresh_error_stale_generation_and_incomplete_hunk(tmp_path: Path) -> None:
    p_text = (
        "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,1 +1,1 @@\n-a\n+b\n"
        "diff --git a/cut.py b/cut.py\n--- a/cut.py\n+++ b/cut.py\n@@ -1,3 +1,3 @@\n+half\n"
        + TRUNCATION_SENTINEL
    )
    patch = parse_patch(p_text, staged=False)
    calls = 0

    async def refresh_cb():
        nonlocal calls
        calls += 1
        if calls == 1:
            modal._refresh_gen += 1
            return parse_patch("", staged=False)
        if calls == 2:
            return parse_patch("", staged=False, notice=f"Unstaged\n{TRUNCATION_SENTINEL}")
        msg = "boom"
        raise RuntimeError(msg)

    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    async with LocalRuntime(settings, model=FunctionModel(stream_function=_ok_stream)) as runtime:
        app = PyApp(runtime, settings, thread_id="main")
        async with app.run_test(size=(100, 30)) as pilot:
            await app.workers.wait_for_complete()
            modal = DiffReview(patch, refresh_patch=refresh_cb)
            app.push_screen(modal)
            await pilot.pause()

            opt_list = modal.query_one("#review-list", OptionList)
            opt_list.highlighted = len(modal._entries) - 1
            await pilot.press("enter")
            await pilot.pause()
            assert "Incomplete truncated hunk" in _review_status(modal)

            opt_list.highlighted = 2
            await _add_note(pilot, modal, "keep")

            await pilot.press("r")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert "stale" not in _review_status(modal)

            await pilot.press("r")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert "1 unavailable" in _review_status(modal)

            await pilot.press("r")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert "Refresh failed: boom" in _review_status(modal)
            assert len(modal._notes) == 1
            await pilot.press("d", "enter")
            await pilot.pause()


@pytest.mark.tui
async def test_modal_no_refresh_and_note_limit_enforced(tmp_path: Path) -> None:
    lines = "\n".join(f"+l{i}" for i in range(MAX_REVIEW_NOTES + 1))
    header = f"@@ -0,0 +1,{MAX_REVIEW_NOTES + 1} @@"
    big = parse_patch(
        f"diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n{header}\n{lines}\n",
        staged=False,
    )
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    async with LocalRuntime(settings, model=FunctionModel(stream_function=_ok_stream)) as runtime:
        app = PyApp(runtime, settings, thread_id="main")
        async with app.run_test(size=(100, 30)) as pilot:
            await app.workers.wait_for_complete()
            modal = DiffReview(big)
            app.push_screen(modal)
            await pilot.pause()
            await pilot.press("r")
            await pilot.pause()
            assert "Refresh is unavailable" in _review_status(modal)

            for idx in range(2, 2 + MAX_REVIEW_NOTES):
                anchor = modal._entries[idx].anchor
                assert anchor is not None
                modal._notes.upsert(anchor, f"n{idx}")
            modal.query_one("#review-list", OptionList).highlighted = 2 + MAX_REVIEW_NOTES
            await _add_note(pilot, modal, "too many")
            assert "limit reached" in _review_status(modal)
            await pilot.press("d", "enter")
            await pilot.pause()


@pytest.mark.tui
async def test_panels_error_paths_palette_skills_and_composer_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=("git",))
    async with LocalRuntime(settings, model=FunctionModel(stream_function=_ok_stream)) as runtime:
        app = PyApp(runtime, settings, thread_id="main")
        async with app.run_test(size=(100, 30)) as pilot:
            await app.workers.wait_for_complete()
            panels = app.query_one(PluginPanels)
            msg = await panels._open_live_review(staged=False)
            assert msg is not None
            assert "Not inside a git repository" in msg
            with pytest.raises(ValueError, match="Not inside a git repository"):
                await panels._refresh_for_review(staged=False)

            panels._schedule_live_review(staged=False)
            await pilot.pause()
            await pilot.pause()

            view = PanelView(notice="U\nstat", detail="+x\n", detail_format="diff")
            panels._last_diff = DiffNotice(view, plugin="git")
            panels._open_captured_review()
            assert not isinstance(app.screen, DiffReview)

            orig_thread = panels._thread
            panels._thread = lambda: ""
            with pytest.raises(RuntimeError, match="Session actions unavailable"):
                await panels._fetch_diff(staged=False)
            no_thread = await panels._invoke("git", "", command="status")
            assert no_thread == "Session actions unavailable."
            panels._thread = orig_thread

            orig_panel = runtime.catalog.session_panel

            async def stale_panel(name: str, thread_id: str, argument: str = "") -> PanelView:
                panels._thread = lambda: "other-thread"
                return await orig_panel(name, thread_id, argument)

            monkeypatch.setattr(runtime.catalog, "session_panel", stale_panel)
            with pytest.raises(RuntimeError, match="Diff request became stale"):
                await panels._fetch_diff(staged=False)
            panels._thread = orig_thread
            assert await panels._invoke("git", "", command="status") is None
            panels._thread = orig_thread

            async def failing_panel(name: str, thread_id: str, argument: str = "") -> PanelView:
                _ = (name, thread_id, argument)
                err = "panel exploded"
                raise ValueError(err)

            monkeypatch.setattr(runtime.catalog, "session_panel", failing_panel)
            assert await panels._invoke("git", "bad args", command="diff") == "panel exploded"
            monkeypatch.setattr(runtime.catalog, "session_panel", orig_panel)

            await panels._apply_view(
                "git",
                "status",
                "",
                PanelView(detail="plain detail", detail_format="text", refresh=True),
            )
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            panels.configure({})
            assert panels.review_entries() == []
            assert await panels._invoke("git", "", command="status") is None
            assert await panels._open_live_review(staged=False) == "Git diff review is unavailable."


@pytest.mark.tui
async def test_palette_skill_search_and_composer_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=("git",))
    async with LocalRuntime(settings, model=FunctionModel(stream_function=_ok_stream)) as runtime:
        app = PyApp(runtime, settings, thread_id="main")
        async with app.run_test(size=(100, 30)) as pilot:
            await app.workers.wait_for_complete()

            async def fake_skills() -> list[SkillSummary]:
                return [SkillSummary(name="demo", description="Demo skill", user_invocable=True)]

            monkeypatch.setattr(runtime, "list_skill_summaries", fake_skills)
            _, skill_hits = await _collect_provider(app, "demo")
            assert any("Skill: demo" in hit for hit in skill_hits)

            composer = app.query_one("#composer", Composer)
            composer.append_review("")
            assert composer.browse_history(-1) is False
            app.copy_to_clipboard("clip text")
            composer.action_paste()
            assert composer.text == "clip text"
            composer.clear_input()
            app.copy_to_clipboard("")
            composer.action_paste()
            await pilot.pause()
