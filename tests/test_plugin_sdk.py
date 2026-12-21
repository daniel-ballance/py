"""Tests for Track 5: richer PyPlugin SDK hooks and `py plugins` TOML CLI management."""

from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Self

import pytest
from ag_ui.core import (
    BaseEvent,
    MessagesSnapshotEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
)

from py_agent.bootstrap.cli import main as cli_main
from py_agent.config import PySettings, load_settings
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.plugins import (
    PluginContext,
    PluginRegistry,
    PyPlugin,
    ToolRenderer,
    TuiExtension,
)
from py_agent.protocol import (
    CompactionSummary,
    ForkResult,
    ModelCatalogEntry,
    ReloadSummary,
    RunRequest,
    SessionInfo,
    SessionSummary,
    SkillSummary,
)


class _CustomSdkPlugin(PyPlugin):
    name = "custom-sdk"

    def tui_extension(self, ctx: PluginContext) -> TuiExtension:
        _ = ctx

        def _prepend_tag(prompt: str) -> str:
            return f"[plugin-ctx]\n{prompt}"

        def _render_deploy(tool_name: str, args: Mapping[str, object]) -> str | None:
            _ = tool_name
            env = args.get("env")
            return f"deploy -> {env}" if isinstance(env, str) else None

        return TuiExtension(
            prompt_hooks=[_prepend_tag],
            tool_renderers=[ToolRenderer(tool_name="deploy_app", render_header=_render_deploy)],
        )


class _ToolEchoRuntime:
    def __init__(self) -> None:
        self.received_prompts: list[str] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        _ = (exc_type, exc_val, exc_tb)

    def session_info(self, thread_id: str) -> SessionInfo:
        return SessionInfo(
            thread_id=thread_id,
            model="openai-codex:gpt-6.3-astra",
            workspace="/workspace/sdk",
            skills_count=0,
        )

    async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        self.received_prompts.append(request.prompt)
        yield RunStartedEvent(thread_id=request.thread_id, run_id="r-sdk")
        yield ToolCallStartEvent(tool_call_id="tc-dep", tool_call_name="deploy_app")
        yield ToolCallArgsEvent(tool_call_id="tc-dep", delta='{"env": "staging"}')
        yield ToolCallEndEvent(tool_call_id="tc-dep")
        yield ToolCallResultEvent(
            message_id="m-res",
            tool_call_id="tc-dep",
            content="deployed staging",
            role="tool",
        )
        yield TextMessageStartEvent(message_id="m-txt")
        yield TextMessageContentEvent(message_id="m-txt", delta="All deployed.")
        yield TextMessageEndEvent(message_id="m-txt")
        yield RunFinishedEvent(thread_id=request.thread_id, run_id="r-sdk")

    async def steer(self, thread_id: str, request: object) -> bool:
        _ = thread_id, request
        return False

    def cancel(self, thread_id: str) -> bool:
        _ = thread_id
        return False

    async def list_sessions(self) -> list[SessionSummary]:
        return []

    async def new_session(self) -> str:
        return "s-sdk"

    async def load_messages_snapshot(self, thread_id: str) -> MessagesSnapshotEvent:
        _ = thread_id
        return MessagesSnapshotEvent(messages=[])

    async def fork_session(
        self,
        thread_id: str,
        *,
        run_id: str | None = None,
        label: str | None = None,
    ) -> ForkResult:
        _ = (thread_id, run_id, label)
        msg = "unsupported"
        raise LookupError(msg)

    async def compact_session(
        self,
        thread_id: str,
        *,
        keep_recent_messages: int | None = None,
        focus: str | None = None,
        model_override: str | None = None,
        fast_mode: bool | None = None,
    ) -> CompactionSummary:
        _ = keep_recent_messages, focus, model_override, fast_mode
        return CompactionSummary(
            thread_id=thread_id,
            messages_before=0,
            messages_after=0,
            cleared_tool_returns=0,
            compacted=False,
        )

    def list_skills(self) -> list[str]:
        return []

    async def list_skill_summaries(self) -> list[SkillSummary]:
        return []

    async def render_skill_prompt(self, skill_name: str, arguments: str = "") -> str:
        _ = (skill_name, arguments)
        msg = "unsupported"
        raise LookupError(msg)

    @property
    def catalog(self) -> Self:
        return self

    async def list_models(self) -> list[ModelCatalogEntry]:
        return []

    async def rename_session(self, thread_id: str, label: str) -> SessionSummary:
        return SessionSummary(thread_id=thread_id, run_count=0, label=label)

    async def delete_session(self, thread_id: str) -> bool:
        _ = thread_id
        return True

    async def reload(self) -> ReloadSummary:
        return ReloadSummary(skills_count=0, agents_count=0, models_count=0, model="sdk:test")


@pytest.mark.tui
async def test_plugin_prompt_hooks_and_custom_tool_renderer(tmp_path: Path) -> None:
    """Plugins can preprocess prompts and override ToolCallCard headers in PyApp."""
    runtime = _ToolEchoRuntime()
    registry = PluginRegistry([_CustomSdkPlugin()])
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "sdk.db")
    app = PyApp(runtime, settings, plugins=registry)

    async with app.run_test(size=(110, 30)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("Ship release")
        await pilot.press("enter")
        await pilot.pause()
        if app._active_task is not None:
            await app._active_task
        await pilot.pause()

        assert runtime.received_prompts == ["[plugin-ctx]\nShip release"]
        cards = list(app.query(ToolCallCard))
        assert len(cards) == 1
        assert "deploy -> staging" in str(cards[0]._header_view.render())


def test_cli_plugins_list_enable_disable_preserves_toml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`py plugins list|enable|disable` updates .py/config.toml while preserving other keys."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ws = tmp_path / "repo"
    config_file = ws / ".py" / "config.toml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(
        'model = "openai:gpt-5.4"\n'
        'enabled_plugins = ["git", "plan"]\n'
        "\n"
        "[mcp_servers.docs]\n"
        'url = "https://mcp.example.com"\n',
        encoding="utf-8",
    )

    assert cli_main(["trust", "-w", str(ws)]) == 0
    rc_list = cli_main(["plugins", "list", "--workspace", str(ws)])
    assert rc_list == 0
    out_list = capsys.readouterr().out
    assert "git\tenabled\t(builtin)" in out_list
    assert "plan\tenabled\t(builtin)" in out_list

    rc_disable = cli_main(["plugins", "disable", "plan", "--workspace", str(ws)])
    assert rc_disable == 0
    assert "Disabled plugin 'plan'" in capsys.readouterr().out

    reloaded = load_settings(workspace=ws, global_config=tmp_path / "missing.toml")
    assert reloaded.enabled_plugins == ("git",)
    assert reloaded.model == "openai:gpt-5.4"
    assert "docs" in reloaded.mcp_servers

    rc_enable = cli_main(["plugins", "enable", "plan", "--workspace", str(ws)])
    assert rc_enable == 0
    assert "Enabled plugin 'plan'" in capsys.readouterr().out

    reloaded_again = load_settings(workspace=ws, global_config=tmp_path / "missing.toml")
    assert reloaded_again.enabled_plugins == ("git", "plan")
