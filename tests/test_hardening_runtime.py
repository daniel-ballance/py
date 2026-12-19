"""Regression tests for battle-tested runtime, CLI, telemetry, HTTP, and plugin edge cases."""

import asyncio
import json
from collections.abc import AsyncIterator
from io import StringIO
from pathlib import Path

import httpx2
import pytest
from ag_ui.core import ActivitySnapshotEvent
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.planning import SqlitePlanStore

from py_agent.bootstrap import main
from py_agent.config import PySettings, load_settings
from py_agent.core.agent import summarize_tool_call
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.cli import run_headless
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.plugins import PlanPlugin, PluginRegistry
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, ConcurrentRunError, RunRequest
from py_agent.telemetry import configure_telemetry


def test_py_workspace_env_var_discovers_project_config_toml(
    monkeypatch,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "env-repo"
    (workspace / ".py").mkdir(parents=True)
    (workspace / ".py" / "config.toml").write_text('model = "env-ws:model"\n', encoding="utf-8")
    monkeypatch.setenv("PY_WORKSPACE", str(workspace))

    settings = load_settings(project_trusted=True, global_config=tmp_path / "missing-global.toml")
    assert settings.resolved_workspace == workspace.resolve()
    assert settings.model == "env-ws:model"


def test_readonly_cli_commands_create_zero_py_directory(
    capsys,
    tmp_path: Path,
) -> None:
    empty_ws = tmp_path / "clean-ws"
    empty_ws.mkdir()

    assert main(["--version"]) == 0
    assert main(["--plugins", "-w", str(empty_ws)]) == 0
    assert main(["--skills", "-w", str(empty_ws)]) == 0
    assert main(["--sessions", "-w", str(empty_ws)]) == 0
    _ = capsys.readouterr()

    assert not (empty_ws / ".py").exists()


@pytest.mark.parametrize(
    ("argv", "expected_error"),
    [
        (["--serve", "--connect", "http://127.0.0.1:8765"], "Cannot combine"),
        (["--connect", "localhost:8765"], "http:// or https://"),
        (["-p", "   "], "must not be empty"),
        (["--json"], "--json requires -p/--print"),
    ],
)
def test_cli_flag_validation_rejects_invalid_combinations(
    capsys,
    argv: list[str],
    expected_error: str,
) -> None:
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert expected_error in err
    assert "Traceback" not in err


def test_cli_surfaces_clean_errors_for_bad_toml_and_dead_server(
    capsys,
    tmp_path: Path,
) -> None:
    bad_ws = tmp_path / "bad-toml"
    (bad_ws / ".py").mkdir(parents=True)
    (bad_ws / ".py" / "config.toml").write_text("model = [unterminated\n", encoding="utf-8")

    assert main(["--trust", "--plugins", "-w", str(bad_ws)]) == 1
    toml_err = capsys.readouterr().err
    assert "Error:" in toml_err
    assert "Traceback" not in toml_err

    assert main(["--connect", "http://127.0.0.1:1", "--sessions"]) == 1
    conn_err = capsys.readouterr().err
    assert "Error:" in conn_err
    assert "Traceback" not in conn_err


async def test_telemetry_enabled_without_token_preserves_clean_json_stdout(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "tel.db",
        telemetry_enabled=True,
    )
    assert configure_telemetry(settings) is True

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield "telemetry-clean"

    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    stdout_buf = StringIO()
    stderr_buf = StringIO()
    exit_code = await run_headless(
        runtime,
        RunRequest(thread_id="tel-thread", prompt="hello"),
        json_events=True,
        stdout=stdout_buf,
        stderr=stderr_buf,
    )
    assert exit_code == 0
    lines = [line for line in stdout_buf.getvalue().splitlines() if len(line.strip()) > 0]
    assert len(lines) > 0
    for line in lines:
        parsed = json.loads(line)
        assert "type" in parsed


async def test_plan_plugin_isolates_sessions_and_writes_py_gitignore(tmp_path: Path) -> None:
    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "sessions.db",
        plan_db=tmp_path / ".py" / "plans.db",
    )
    plugins = PluginRegistry([PlanPlugin()])

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            prompt_text = str(messages[0])
            item_title = "Task A" if "alpha" in prompt_text else "Task B"
            code = (
                "await write_plan(items=["
                f"{{'id': '1', 'content': '{item_title}', 'status': 'in_progress'}}"
                "])"
            )
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
            return
        yield "Plan updated."

    runtime = LocalRuntime(
        settings,
        plugins=plugins,
        model=FunctionModel(stream_function=stream_fn),
    )
    async with runtime:
        activity_payloads = [
            dict(ev.content)
            async for ev in runtime.run_stream(RunRequest(thread_id="thread-a", prompt="alpha"))
            if isinstance(ev, ActivitySnapshotEvent) and ev.activity_type == ACTIVITY_CODE_MODE_TOOL
        ]
        async for _ in runtime.run_stream(RunRequest(thread_id="thread-b", prompt="beta")):
            pass

    items_a = await SqlitePlanStore(str(settings.resolved_plan_db), session="thread-a").get_items()
    items_b = await SqlitePlanStore(str(settings.resolved_plan_db), session="thread-b").get_items()
    assert [item.content for item in items_a] == ["Task A"]
    assert [item.content for item in items_b] == ["Task B"]

    gitignore = tmp_path / ".py" / ".gitignore"
    assert gitignore.is_file()
    gitignore_text = gitignore.read_text(encoding="utf-8")
    assert "sessions.db*" in gitignore_text
    assert "plans.db*" in gitignore_text
    assert any(
        payload.get("toolName") == "write_plan" and "toolCallId" in payload
        for payload in activity_payloads
    )
    assert summarize_tool_call("write_plan", {"items": [{"id": "1"}, {"id": "2"}]}) == (
        "write_plan(2 items)"
    )


async def test_http_server_enforces_concurrency_validation_and_safe_path_encoding(
    tmp_path: Path,
) -> None:
    gate = asyncio.Event()
    started = asyncio.Event()

    async def slow_stream(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        started.set()
        await gate.wait()
        yield "finished"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "http.db")
    local_runtime = LocalRuntime(settings, model=FunctionModel(stream_function=slow_stream))
    app = create_http_app(local_runtime)
    transport = httpx2.ASGITransport(app=app)

    async with local_runtime:
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            timeout=10.0,
        ) as raw_client:
            bad_compact = await raw_client.post("/sessions/s1/compact", content=b"{bad")
            assert bad_compact.status_code == 400
            bad_fork = await raw_client.post("/sessions/s1/fork", content=b"{bad")
            assert bad_fork.status_code == 400
            bad_render = await raw_client.post("/skills/x/render", content=b"{bad")
            assert bad_render.status_code == 400
            empty_req = await raw_client.post("/agent", json={"thread_id": "  ", "prompt": "hi"})
            assert empty_req.status_code == 400

        async with RemoteHttpRuntime("http://testserver", transport=transport) as remote:
            with pytest.raises(LookupError):
                await remote.render_skill_prompt("../../etc/passwd")
            with pytest.raises(LookupError):
                await remote.render_skill_prompt("a/b")
            with pytest.raises(LookupError):
                await remote.fork_session("missing/branch")

            async def first_run() -> list[object]:
                return [
                    ev
                    async for ev in remote.run_stream(
                        RunRequest(thread_id="shared-thread", prompt="first")
                    )
                ]

            task = asyncio.create_task(first_run())
            await started.wait()

            with pytest.raises(ConcurrentRunError):
                async for _ in remote.run_stream(
                    RunRequest(thread_id="shared-thread", prompt="second")
                ):
                    pass

            gate.set()
            events = await task
            assert len(events) > 0


async def test_remote_runtime_aenter_failure_cleans_up_client() -> None:
    def fail_handler(_request: httpx2.Request) -> httpx2.Response:
        msg = "connection refused"
        raise httpx2.ConnectError(msg)

    remote = RemoteHttpRuntime(
        "http://dead.local",
        transport=httpx2.MockTransport(fail_handler),
    )
    with pytest.raises(httpx2.ConnectError):
        async with remote:
            pass
    assert remote._client is None
