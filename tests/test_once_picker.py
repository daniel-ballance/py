"""TUI picker, DraftOverrideStrip, keybinding, catalog, and paste-routing tests for Issue #9."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_ai.models.test import TestModel as LocalModel
from textual.widgets import OptionList, Static

from py_agent.config import PySettings, resolve_py_home
from py_agent.config.keybindings import CLEAR_ONCE, DEFAULTS
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.draft_override import DraftOverrideStrip
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.keys.hotkeys import format_hotkeys_reference, picker_hint
from py_agent.interfaces.tui.keys.key_dispatch import _scope
from py_agent.interfaces.tui.modals.model_modal import (
    ModelPickerModal,
    ModelSelectionResult,
    ScopedModelsModal,
    ThinkingPickerModal,
    ThinkingSelectionResult,
)
from py_agent.interfaces.tui.session.selection import (
    cycle_reasoning,
    levels_for_spec,
    stage_once,
)
from py_agent.interfaces.tui.session.turn_choice import TurnChoice
from py_agent.protocol import ModelCatalogEntry
from tests.pilot_helpers import wait_for_screen


def _catalog() -> list[ModelCatalogEntry]:
    return [
        ModelCatalogEntry(
            spec="probe:daily",
            model_id="daily",
            provider="probe",
            reasoning_levels=["off", "low", "medium"],
            context_window=64_000,
        ),
        ModelCatalogEntry(
            spec="probe:review",
            model_id="review",
            provider="probe",
            reasoning_levels=["low", "high"],
            context_window=128_000,
            fast_supported=True,
        ),
        ModelCatalogEntry(
            spec="probe:plain",
            model_id="plain",
            provider="probe",
            reasoning_levels=[],
            context_window=32_000,
        ),
    ]


def _make_app(
    tmp_path: Path,
    *,
    keys: dict[str, object] | None = None,
    scoped: tuple[str, ...] = (),
) -> PyApp:
    settings = PySettings.model_validate(
        {
            "workspace": tmp_path,
            "model": "probe:daily",
            "reasoning_effort": "medium",
            "enabled_plugins": (),
            "scoped_models": list(scoped),
            "keybindings": keys or {},
        }
    )
    return PyApp(LocalRuntime(settings, model=LocalModel()), settings)


@pytest.mark.tui
async def test_model_picker_ctrl_g_stages_once_without_changing_session_or_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "pyhome"))
    app = _make_app(tmp_path)
    models = _catalog()
    async with app.run_test(size=(90, 28)) as pilot:
        monkeypatch.setattr(app.runtime.catalog, "list_models", lambda: _return_async(models))
        app._state.apply_models_catalog(models, app._stream)
        app._refresh_status()
        strip = app.query_one("#draft-override-strip", DraftOverrideStrip)
        assert not strip.display

        await pilot.press("ctrl+l")
        await wait_for_screen(app, pilot, ModelPickerModal)
        await pilot.pause()
        await pilot.press("down", "ctrl+f", "ctrl+g")
        await pilot.pause()

        assert app._state.model == "probe:daily"
        assert app._state.reasoning_label == "medium"
        assert app._state.pending_once == TurnChoice(
            spec="probe:review", reasoning_label="low", fast_mode=True, use_once=True
        )
        assert strip.display
        strip_text = str(strip.content)
        assert "Once" in strip_text
        assert "review" in strip_text
        assert "Fast*" in strip_text
        assert not (resolve_py_home() / "config.toml").exists()

        await pilot.press("ctrl+l")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert app._state.pending_once is not None
        assert app._state.pending_once.spec == "probe:review"

        composer = app.query_one("#composer", Composer)
        composer.load_text("keep this draft")
        await pilot.press("alt+x")
        await pilot.pause()
        assert app._state.pending_once is None
        assert not strip.display
        assert composer.text == "keep this draft"
        await pilot.press("alt+x")
        await pilot.pause()
        assert composer.text == "keep this draft"


@pytest.mark.tui
async def test_thinking_picker_and_reasoning_commands_preserve_or_clear_pending_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "pyhome"))
    app = _make_app(tmp_path)
    models = _catalog()
    async with app.run_test(size=(90, 28)) as pilot:
        monkeypatch.setattr(app.runtime.catalog, "list_models", lambda: _return_async(models))
        app._state.apply_models_catalog(models, app._stream)
        stage_once(app._state, "probe:review", reasoning_label="low", fast_mode=True)
        app._refresh_status()

        await app._handle_slash_command("/thinking")
        await wait_for_screen(app, pilot, ThinkingPickerModal)
        await pilot.pause()
        title = str(app.screen.query_one("#thinking-title", Static).content)
        assert title == "Once · (probe) review"
        await pilot.press("down", "ctrl+g")
        await pilot.pause()
        assert app._state.pending_once == TurnChoice(
            spec="probe:review", reasoning_label="high", fast_mode=True, use_once=True
        )
        assert app._state.reasoning_label == "medium"

        await app._handle_slash_command("/thinking")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert app._state.pending_once is not None
        assert app._state.pending_once.reasoning_label == "high"

        await app._handle_slash_command("/thinking low")
        await pilot.pause()
        assert app._state.reasoning_label == "low"
        assert app._state.pending_once is not None
        assert app._state.pending_once.spec == "probe:review"

        await app._handle_slash_command("/thinking bogus")
        await pilot.pause()
        assert app._state.pending_once is not None

        await pilot.press("shift+tab")
        await pilot.pause()
        assert app._state.pending_once.reasoning_label == "low"

        await app._handle_slash_command("/thinking")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app._state.reasoning_label == "low"
        assert app._state.pending_once is not None
        assert app._state.pending_once.spec == "probe:review"

        stage_once(app._state, "probe:plain")
        await pilot.press("shift+tab")
        await pilot.pause()
        await app._handle_slash_command("/thinking")
        await pilot.pause()
        assert not isinstance(app.screen, ThinkingPickerModal)


@pytest.mark.tui
async def test_reasoning_only_once_override_clears_on_same_model_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "pyhome"))
    app = _make_app(tmp_path)
    models = _catalog()
    async with app.run_test(size=(90, 28)) as pilot:
        monkeypatch.setattr(app.runtime.catalog, "list_models", lambda: _return_async(models))
        app._state.apply_models_catalog(models, app._stream)
        await app._handle_slash_command("/thinking")
        await wait_for_screen(app, pilot, ThinkingPickerModal)
        await pilot.pause()
        assert "Thinking Level" in str(app.screen.query_one("#thinking-title", Static).content)
        await pilot.press("down", "ctrl+g")
        await pilot.pause()
        assert app._state.pending_once is not None
        assert app._state.pending_once.spec == "probe:daily"
        assert app._state.pending_once.reasoning_label == "off"

        await app._handle_slash_command("/thinking low")
        await pilot.pause()
        assert app._state.reasoning_label == "low"
        assert app._state.pending_once is None

        stage_once(app._state, "probe:daily", reasoning_label="medium")
        await app._handle_slash_command("/thinking")
        await pilot.pause()
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert app._state.pending_once is None
        assert (resolve_py_home() / "config.toml").exists()


@pytest.mark.tui
async def test_session_transitions_clear_or_preserve_pending_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _make_app(tmp_path, scoped=("probe:daily", "probe:review"))
    models = _catalog()
    async with app.run_test(size=(90, 28)) as pilot:
        monkeypatch.setattr(app.runtime.catalog, "list_models", lambda: _return_async(models))
        app._state.apply_models_catalog(models, app._stream)
        stage_once(app._state, "probe:review")
        app._refresh_status()

        await app._handle_slash_command("/help")
        await app._handle_slash_command("/session")
        await app._handle_slash_command("/queue")
        await pilot.pause()
        assert app._state.pending_once is not None

        await pilot.press("ctrl+p")
        await pilot.pause()
        assert app._state.pending_once is None

        stage_once(app._state, "probe:review")
        await app._handle_slash_command("/model probe:daily")
        await pilot.pause()
        assert app._state.pending_once is None

        stage_once(app._state, "probe:review")
        await app._handle_slash_command("/model custom:unlisted")
        await pilot.pause()
        assert app._state.pending_once is None
        assert levels_for_spec(app._state, "unknown:model") == ()
        assert levels_for_spec(app._state, "custom:unlisted") == ()

        app._state.select("probe:daily", app._stream)
        stage_once(app._state, "probe:review")
        await app._handle_slash_command("/new")
        await pilot.pause()
        assert app._state.pending_once is None

        stage_once(app._state, "probe:review")
        await app._modals.perform_reload()
        await pilot.pause()
        assert app._state.pending_once is None

        stage_once(app._state, "probe:review")
        composer = app.query_one("#composer", Composer)
        composer.load_text("wipe me")
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert composer.text == ""
        assert app._state.pending_once is None


@pytest.mark.tui
async def test_picker_and_draft_strip_layout_at_compact_sizes(tmp_path: Path) -> None:
    app = _make_app(tmp_path, scoped=("probe:daily", "probe:review"))
    models = [
        *_catalog(),
        ModelCatalogEntry(
            spec="probe:extra",
            model_id="extra",
            provider="probe",
            reasoning_levels=["low"],
            context_window=64_000,
        ),
    ]
    async with app.run_test(size=(80, 24)) as pilot:
        app._state.apply_models_catalog(models, app._stream)
        stage_once(app._state, "probe:review", reasoning_label="high", fast_mode=True)
        app._refresh_status()
        strip = app.query_one("#draft-override-strip", DraftOverrideStrip)
        assert strip.display
        assert strip.tooltip is not None
        assert "128k" in str(strip.tooltip)

        for size in ((80, 24), (66, 20), (60, 18), (22, 18)):
            await pilot.resize_terminal(*size)
            await pilot.pause()
            assert strip.size.height == 1
            assert "\n" not in str(strip.content)

        for scoped in ((), ("probe:daily", "probe:review")):
            modal = ModelPickerModal(models, "probe:daily", scoped_models=scoped)
            app.push_screen(modal)
            await pilot.pause()
            for size in ((80, 24), (66, 20)):
                await pilot.resize_terminal(*size)
                await pilot.pause()
                opt_list = modal.query_one("#model-list", OptionList)
                assert opt_list.size.height >= 3
            await pilot.press("escape")
            await pilot.pause()

        strip.update_override(
            TurnChoice("probe:review", "high", fast_mode=True, use_once=True),
            window=128_000,
            fast_effective=True,
            running=True,
            bindings=DEFAULTS,
        )
        assert "Once" in str(strip.content)
        strip.update_override(
            None, window=None, fast_effective=False, running=False, bindings=DEFAULTS
        )
        assert not strip.display
        strip.on_resize()
        assert not strip.display


def test_once_keybindings_scopes_conflicts_and_hotkeys() -> None:
    remapped = PySettings.model_validate(
        {
            "keybindings": {
                "app.models.useOnce": "f9",
                "app.thinking.useOnce": "f8",
                CLEAR_ONCE: "f7",
            }
        }
    )
    hotkeys = format_hotkeys_reference(remapped.keybindings)
    assert "F9" in hotkeys
    assert "F8" in hotkeys
    assert "F7" in hotkeys
    assert "Use highlighted model for one prompt" in hotkeys
    assert "Use highlighted thinking level for one prompt" in hotkeys
    assert "Clear pending one-prompt model/effort" in hotkeys

    assert "app.models.useOnce" in _scope(ModelPickerModal([], "probe:daily"))
    assert "app.models.useOnce" not in _scope(ScopedModelsModal([], ()))
    assert "app.thinking.useOnce" in _scope(
        ThinkingPickerModal(["low"], "low", model="probe:daily")
    )

    for bad in ({"app.models.useOnce": "tab"}, {"app.models.useOnce": "ctrl+f"}):
        with pytest.raises(ValidationError):
            PySettings.model_validate({"keybindings": bad})

    allowed = PySettings.model_validate({"keybindings": {"app.thinking.useOnce": "tab"}})
    assert allowed.keybindings["app.thinking.useOnce"] == ("tab",)
    assert "Ctrl+G" in picker_hint("Enter use · Ctrl+G once · Ctrl+S save · Esc close", "thinking")


@pytest.mark.tui
async def test_remapped_use_once_and_clear_once_work_interactively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _make_app(
        tmp_path,
        keys={
            "app.models.useOnce": "f9",
            "app.thinking.useOnce": "f8",
            CLEAR_ONCE: "f7",
        },
    )
    models = _catalog()
    async with app.run_test(size=(90, 28)) as pilot:
        monkeypatch.setattr(app.runtime.catalog, "list_models", lambda: _return_async(models))
        app._state.apply_models_catalog(models, app._stream)
        await pilot.press("ctrl+l")
        await pilot.pause()
        hint = str(app.screen.query_one(".modal-hint", Static).content)
        assert "F9 Use once" in hint
        await pilot.press("down", "f9")
        await pilot.pause()
        assert app._state.pending_once is not None
        assert app._state.pending_once.spec == "probe:review"

        await app._handle_slash_command("/thinking")
        await pilot.pause()
        t_hint = str(app.screen.query_one(".modal-hint", Static).content)
        assert "F8 once" in t_hint
        await pilot.press("down", "f8")
        await pilot.pause()
        assert app._state.pending_once.reasoning_label == "high"

        strip = app.query_one("#draft-override-strip", DraftOverrideStrip)
        assert "F7 clear" in str(strip.content)
        await pilot.press("f7")
        await pilot.pause()
        assert app._state.pending_once is None


@pytest.mark.tui
async def test_catalog_refresh_reconciles_retired_level_speed_and_availability(
    tmp_path: Path,
) -> None:
    app = _make_app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        app._state.models_cache = _catalog()
        stage_once(app._state, "probe:review", reasoning_label="high", fast_mode=True)

        retired_speed_and_level = [
            ModelCatalogEntry(
                spec="probe:daily",
                model_id="daily",
                provider="probe",
                reasoning_levels=["off", "low"],
            ),
            ModelCatalogEntry(
                spec="probe:review",
                model_id="review",
                provider="probe",
                reasoning_levels=["low"],
                fast_mode=True,
                fast_supported=False,
            ),
        ]
        assert app._state.apply_models_catalog(retired_speed_and_level, app._stream) is None
        assert app._state.pending_once == TurnChoice(
            spec="probe:review", reasoning_label="low", fast_mode=False, use_once=True
        )

        app._state.model = "unlisted:active"
        unavailable = [
            ModelCatalogEntry(
                spec="probe:review",
                model_id="review",
                provider="probe",
                reasoning_levels=["low"],
                available=False,
            )
        ]
        notice = app._state.apply_models_catalog(unavailable, app._stream)
        assert notice is not None
        assert "unavailable" in notice
        assert app._state.pending_once is None

        stage_once(app._state, "probe:review")
        app._startup.catalogs._apply_models(unavailable)
        await pilot.pause()
        assert app._state.pending_once is None


@pytest.mark.tui
async def test_collapsed_paste_literal_routing_and_skill_paste(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _make_app(tmp_path)
    recorded: list[str] = []

    async def fake_start(prompt, *, display_text: str, followup: bool = False, choice=None):
        _ = (display_text, followup, choice)
        recorded.append(str(prompt))

    async with app.run_test(size=(90, 28)) as pilot:
        monkeypatch.setattr(app, "_start_prompt_turn", fake_start)
        composer = app.query_one("#composer", Composer)

        slash_paste = "/help\n$HOME ${MODEL} $(id)\n[bold]literal[/bold]\nline4"
        composer.post_message(Composer.Submitted(slash_paste, display="[paste #1 +4 lines]"))
        await pilot.pause()
        assert recorded[-1] == slash_paste

        bang_paste = "!echo nope\nline2\nline3\nline4"
        composer.post_message(Composer.Submitted(bang_paste, display="[paste #2 +4 lines]"))
        await pilot.pause()
        assert recorded[-1] == bang_paste

        slash_calls: list[str] = []
        monkeypatch.setattr(
            app,
            "_handle_slash_command",
            lambda raw: _append_async(slash_calls, raw),
        )
        skill_paste = "/skill:review line1\nline2\nline3\nline4"
        composer.post_message(
            Composer.Submitted(skill_paste, display="/skill:review [paste #3 +4 lines]")
        )
        await pilot.pause()
        assert slash_calls == [skill_paste]


def test_selection_result_defaults() -> None:
    assert ModelSelectionResult("probe:daily").use_once is False
    assert ThinkingSelectionResult("low").use_once is False


@pytest.mark.tui
async def test_cycle_reasoning_unsupported_and_scroll_shortcut(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        app._state.apply_models_catalog(_catalog(), app._stream)
        app._state.select("probe:plain", app._stream)
        assert cycle_reasoning(app._state) == (
            False,
            "Model 'probe:plain' does not support reasoning effort.",
        )
        await app._modals.dispatch_shortcut("page_up", on_cancel=app.action_cancel_run)
        await pilot.pause()


async def _return_async[T](value: T) -> T:
    return value


async def _append_async(bucket: list[str], item: str) -> None:
    bucket.append(item)
