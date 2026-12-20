"""StepStore title metadata survives restarts without changing user-visible history."""

from pathlib import Path

import pytest
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, SqliteStepStore
from textual.content import Content
from textual.widgets import Tree

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session.store import list_persisted_sessions_readonly, summarize_sessions
from py_agent.interfaces.tui import PyApp, SessionTreeModal
from py_agent.protocol import SessionSummary


async def test_persisted_session_titles_survive_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "db"
    store = SqliteStepStore(database=path)
    settings = PySettings(workspace=tmp_path, session_db=path)
    for i in range(2):
        key = f"run-{i}"
        await store.register_run(RunRecord(run_id=key, conversation_id="old"))
        prompts = [
            UserPromptPart("first"),
            UserPromptPart(f"next {i}\n\n<referenced_file path=secret>"),
        ]
        await store.save_snapshot(
            ContinuableSnapshot(
                run_id=key, step_index=0, state="complete", messages=[ModelRequest(parts=prompts)]
            )
        )
    (entry,) = await list_persisted_sessions_readonly(settings)
    assert entry.preview == "first"
    assert entry.latest_prompt == "next 1"
    assert len(await store.list_runs()) == 2
    assert (await summarize_sessions(store)) == [entry]
    assert len(await store.list_runs()) == 3
    assert len(await store.list_runs(conversation_id="old")) == 2

    async def unexpected(**_opts):
        pytest.fail("restart reread a legacy snapshot")

    reopened = SqliteStepStore(database=path)
    monkeypatch.setattr(reopened, "latest_snapshot", unexpected)
    assert (await summarize_sessions(reopened)) == [entry]
    assert len(await reopened.list_runs()) == 3


@pytest.mark.tui
async def test_tree_keeps_branch_keys_on_resize(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    app = PyApp(LocalRuntime(settings, model="test"), settings)
    rows = [
        SessionSummary(
            thread_id=f"py-abcde{i}",
            preview="[red] Fix the login page",
            latest_prompt=f"Alignment {i}",
            run_count=3,
        )
        for i in range(2)
    ]
    async with app.run_test(size=(120, 40)) as pilot:
        app.push_screen(SessionTreeModal(rows, "py-abcde0"))
        await pilot.pause()
        tree = app.screen.query_one(Tree)
        assert "Alignment 0" in str(tree.root.children[0].label)
        assert "[red]" in str(tree.root.children[0].label)
        await pilot.resize_terminal(60, 18)
        await pilot.pause()
        for node, session in zip(tree.root.children, rows, strict=True):
            assert session.thread_id[-5:] in str(node.label)
            assert Content(str(node.label)).cell_length <= tree.content_size.width - 4
