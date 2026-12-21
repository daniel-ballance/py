"""Integration and unit tests for model catalog, config writers, reload, self_reload, and Pi TUI."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from ag_ui.core import CustomEvent, EventType
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from py_agent.config import (
    PySettings,
    load_settings,
    update_default_model,
    update_default_reasoning,
    update_scoped_models,
    update_theme,
)
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp, decode_restart_handoff
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.modals.model_modal import (
    ModelPickerModal,
    ScopedModelsModal,
    ThinkingPickerModal,
)
from py_agent.interfaces.tui.modals.session_modal import SessionPickerModal
from py_agent.interfaces.tui.session.ops import (
    build_reload_continuation_prompt,
    build_reload_failure_prompt,
    encode_restart_handoff,
)
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.interfaces.tui.transcript.widgets import StatusBar, SystemNoticeCard
from py_agent.plugins.builtin.self_reload import SelfReload
from py_agent.protocol import (
    EVENT_RELOAD_REQUESTED,
    ConcurrentRunError,
    ReloadRequest,
    ReloadSummary,
    RunRequest,
)
from py_agent.providers import discover_model_catalog, match_scoped_models


def test_config_writers_and_model_catalog_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / ".py" / "config.toml"
    update_default_model(cfg_path, "claude:claude-sonnet-5-5")
    update_default_reasoning(cfg_path, "high")
    update_scoped_models(cfg_path, ["claude:*", "openai-codex:gpt-6.3-astra"])
    update_theme(cfg_path, "nord")

    loaded = load_settings(
        project_trusted=True, workspace=tmp_path, global_config=tmp_path / "missing.toml"
    )
    assert loaded.model == "claude:claude-sonnet-5-5"
    assert loaded.reasoning_effort == "high"
    assert loaded.scoped_models == ("claude:*", "openai-codex:gpt-6.3-astra")
    assert loaded.theme == "nord"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    entries = discover_model_catalog(loaded, include_unavailable=True)
    specs = [entry.spec for entry in entries]
    assert "openai:gpt-6.3-astra" in specs
    assert "claude:claude-sonnet-5-5" in specs

    matched = match_scoped_models(specs, ["claude:claude-sonnet-*", "openai:gpt-6.3-astra"])
    assert "claude:claude-sonnet-5-5" in matched
    assert "openai:gpt-6.3-astra" in matched

    token = encode_restart_handoff("py-abc123", "verify after restart")
    decoded = decode_restart_handoff(token)
    assert decoded == ("py-abc123", "verify after restart")
    assert decode_restart_handoff("py-plain-thread") is None


def test_reload_continuation_and_failure_prompts() -> None:
    req = ReloadRequest(
        continuation="Run smoke test",
        reason="Updated plugin",
        expected_tools=["shell", "missing_tool"],
    )
    summary = ReloadSummary(
        model="openai-codex:gpt-6.3-astra",
        skills_count=1,
        agents_count=0,
        models_count=10,
        plugins=["git"],
        tool_names=["shell", "read_file"],
    )
    prompt = build_reload_continuation_prompt(req, summary)
    assert "Run smoke test" in prompt
    assert "missing_tool" in prompt
    assert "Expected tools not active" in prompt

    ok_req = ReloadRequest(
        continuation="All tools present",
        expected_tools=["shell", "read_file"],
    )
    ok_prompt = build_reload_continuation_prompt(ok_req, summary)
    assert "All expected tools are active." in ok_prompt
    assert "All tools present" in ok_prompt

    failure = build_reload_failure_prompt(req, "boom")
    assert "boom" in failure
    assert "Run smoke test" in failure


@pytest.mark.integration
async def test_local_and_http_catalog_rename_delete_and_reload(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield f"ok:{len(messages)}"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "cat.db")
    local = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    http_app = create_http_app(local)
    transport = httpx2.ASGITransport(app=http_app)

    async with local, RemoteHttpRuntime("http://testserver", transport=transport) as remote:
        models = await remote.catalog.list_models()
        assert len(models) > 0

        thread_id = await remote.new_session()
        events = [
            ev async for ev in remote.run_stream(RunRequest(thread_id=thread_id, prompt="hi"))
        ]
        assert events[-1].type == EventType.RUN_FINISHED

        renamed = await remote.catalog.rename_session(thread_id, "Release Prep")
        assert renamed.label == "Release Prep"
        listed = [item for item in await remote.list_sessions() if item.thread_id == thread_id]
        assert len(listed) == 1
        assert listed[0].label == "Release Prep"

        skill_dir = tmp_path / ".agents" / "skills" / "live-reload-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: live-reload-skill\ndescription: hot skill\n---\nUse it.\n",
            encoding="utf-8",
        )
        reloaded = await remote.catalog.reload()
        assert reloaded.skills_count >= 1
        assert "self_reload" not in reloaded.tool_names
        assert "load_capability" in reloaded.tool_names

        deleted = await remote.catalog.delete_session(thread_id)
        assert deleted is True
        remaining_ids = [item.thread_id for item in await remote.list_sessions()]
        assert thread_id not in remaining_ids


@pytest.mark.integration
async def test_self_reload_tool_emits_event_and_discards_on_cancel(tmp_path: Path) -> None:
    async def reload_stream(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            inst = info.instructions or ""
            assert "self_reload:" in inst
            assert "async def self_reload" not in inst
            yield {0: DeltaToolCall(name="load_capability", json_args='{"id": "self_reload"}')}
            return
        if len(messages) == 3:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args=(
                        '{"code": "await self_reload(continuation=\'verify new tool\', '
                        "reason='added plugin', expected_tools=['self_reload'], "
                        "mode='reload')\"}"
                    ),
                )
            }
            return
        yield "Reload queued."

    settings = PySettings(
        workspace=tmp_path, session_db=tmp_path / ".py" / "sr.db", enabled_plugins=("self_reload",)
    )
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=reload_stream))
    async with runtime:
        tid = await runtime.new_session()
        events = [ev async for ev in runtime.run_stream(RunRequest(thread_id=tid, prompt="go"))]
        reload_events = [
            ev for ev in events if isinstance(ev, CustomEvent) and ev.name == EVENT_RELOAD_REQUESTED
        ]
        assert len(reload_events) == 1
        assert reload_events[0].value["continuation"] == "verify new tool"
        assert reload_events[0].value["mode"] == "reload"

    gate = asyncio.Event()
    started = asyncio.Event()

    async def slow_stream(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        started.set()
        await gate.wait()
        yield "late"

    busy_runtime = LocalRuntime(settings, model=FunctionModel(stream_function=slow_stream))
    async with busy_runtime:
        tid2 = await busy_runtime.new_session()

        async def consume() -> list[object]:
            return [
                ev
                async for ev in busy_runtime.run_stream(RunRequest(thread_id=tid2, prompt="hold"))
            ]

        task = asyncio.create_task(consume())
        await started.wait()
        with pytest.raises(ConcurrentRunError):
            await busy_runtime.catalog.reload()
        busy_runtime.cancel(tid2)
        gate.set()
        out = await task
        assert not any(
            isinstance(ev, CustomEvent) and ev.name == EVENT_RELOAD_REQUESTED for ev in out
        )


@pytest.mark.tui
async def test_tui_modals_shortcuts_and_commands_end_to_end(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args='{"code": "await list_files(path=\'.\')"}',
                )
            }
            return
        yield "All systems nominal."

    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "tui-int.db",
        scoped_models=("openai-codex:gpt-6.3-astra", "claude:claude-sonnet-5-5"),
    )
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)

    async with app.run_test(size=(120, 36)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("check workspace")
        await pilot.press("enter")
        await pilot.pause()
        if app._active_task is not None:
            await app._active_task
        await pilot.pause()

        cards = list(app.query(ToolCallCard))
        assert [card.tool_name for card in cards] == ["run_code", "list_files"]
        await pilot.press("ctrl+o")
        await pilot.pause()
        assert cards[0]._expanded is True
        await pilot.press("ctrl+o")
        await pilot.pause()
        assert cards[0]._expanded is False

        await pilot.press("ctrl+p")
        await pilot.pause()
        assert app._state.model == "claude:claude-sonnet-5-5"
        await pilot.press("alt+p")
        await pilot.pause()
        assert app._state.model == "openai-codex:gpt-6.3-astra"

        await pilot.press("ctrl+l")
        await pilot.pause()
        assert isinstance(app.screen, ModelPickerModal)
        await pilot.press("escape")
        await pilot.pause()

        for cmd, modal_cls in (
            ("/scoped-models", ScopedModelsModal),
            ("/thinking", ThinkingPickerModal),
            ("/resume", SessionPickerModal),
        ):
            composer.load_text(cmd)
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, modal_cls)
            await pilot.press("escape")
            await pilot.pause()


@pytest.mark.tui
async def test_tui_name_session_copy_export_hotkeys_and_reload(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield "All systems nominal."

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "tui-cmd.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)

    async with app.run_test(size=(120, 36)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("say hi")
        await pilot.press("enter")
        await pilot.pause()
        if app._active_task is not None:
            await app._active_task
        await pilot.pause()

        export_path = tmp_path / "transcript.html"
        for cmd in (
            "/name Integration Check",
            "/session",
            "/hotkeys",
            "/copy",
            f"/export {export_path}",
            "/reload",
        ):
            composer.load_text(cmd)
            await pilot.press("enter")
            await pilot.pause()

        assert export_path.is_file()
        assert "All systems nominal." in export_path.read_text(encoding="utf-8")
        assert app._state.session_label == "Integration Check"
        assert "Integration Check" in str(app.query_one("#status-bar", StatusBar).render())
        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert any("Reloaded" in note for note in notices)


@pytest.mark.tui
async def test_tui_self_reload_in_process_continuation(tmp_path: Path) -> None:
    calls = 0

    async def reload_then_continue(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {0: DeltaToolCall(name="load_capability", json_args='{"id": "self_reload"}')}
            return
        if calls == 2:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args=(
                        '{"code": "await self_reload(continuation=\'confirm reload\', '
                        "reason='hot fix', expected_tools=['self_reload'], "
                        "mode='reload')\"}"
                    ),
                )
            }
            return
        if calls == 3:
            yield "Reload requested."
            return
        yield "Continuation succeeded after reload."

    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "tui-reload.db",
        enabled_plugins=("self_reload",),
    )
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=reload_then_continue))
    app = PyApp(runtime, settings)
    async with app.run_test(size=(110, 32)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("trigger reload")
        await pilot.press("enter")
        for _ in range(12):
            await pilot.pause(0.05)
            if app._active_task is not None and not app._active_task.done():
                await app._active_task
        assert calls >= 4
        assert "Continuation succeeded" in app._stream.last_assistant_text


@pytest.mark.tui
async def test_tui_self_reload_restart_handoff(tmp_path: Path) -> None:
    async def restart_stream(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="load_capability", json_args='{"id": "self_reload"}')}
            return
        if len(messages) == 3:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args=(
                        '{"code": "await self_reload(continuation=\'resume after exec\', '
                        "reason='core edit', mode='restart')\"}"
                    ),
                )
            }
            return
        yield "Restarting process."

    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "tui-restart.db",
        enabled_plugins=("self_reload",),
    )
    restart_runtime = LocalRuntime(settings, model=FunctionModel(stream_function=restart_stream))
    restart_app = PyApp(restart_runtime, settings)
    async with restart_app.run_test(size=(110, 32)) as pilot:
        tid = restart_app._turn_state.session_id
        composer = restart_app.query_one("#composer", Composer)
        composer.load_text("trigger restart")
        await pilot.press("enter")
        await pilot.pause()
        if restart_app._active_task is not None:
            await restart_app._active_task
        await pilot.pause()
        decoded = decode_restart_handoff(restart_app.return_value)
        assert decoded == (tid, "resume after exec")


def test_blank_self_reload_continuation_does_not_enqueue():
    requests: list[ReloadRequest] = []
    tool = SelfReload(enqueue=requests.append).get_toolset().tools["self_reload"]
    with pytest.raises(ValueError, match="non-empty continuation"):
        tool.function_schema.function(continuation="    ")
    assert not requests
