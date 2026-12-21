"""Deterministic performance proxy gates: PEP 810 lazy import, importtime, and allocation."""

import re
import subprocess
import sys
import tracemalloc
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.transcript.widgets import (
    Composer,
    format_tool_args_markdown,
    truncate_preview,
)
from py_agent.protocol import TurnState, finish_turn, start_turn

MAX_CLI_IMPORTTIME_US = 200_000
MAX_FORMAT_PEAK_BYTES = 512 * 1024
MAX_TUI_STREAM_PEAK_BYTES = 16 * 1024 * 1024


@pytest.mark.perf
def test_cli_startup_keeps_heavy_dependencies_lazy_and_within_importtime_budget() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "importtime",
            "-c",
            (
                "import sys; "
                "import py_agent.bootstrap.cli as cli; "
                "assert cli.main(['--version']) == 0; "
                "loaded = set(sys.modules); "
                "forbidden = {'asyncio', 'httpx2', 'textual', 'pydantic_ai', 'openai', "
                "'logfire', 'pydantic_monty', 'uvicorn', 'starlette'} "
                "& loaded; "
                "assert not forbidden, f'Eagerly imported: {forbidden}'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "py 0.1.0" in proc.stdout
    match = re.search(
        r"import time:\s+\d+\s+\|\s+(\d+)\s+\|\s+py_agent\.bootstrap\.cli",
        proc.stderr,
    )
    assert match is not None, f"Missing importtime entry for cli:\n{proc.stderr}"
    cumulative_us = int(match.group(1))
    assert cumulative_us < MAX_CLI_IMPORTTIME_US, (
        f"CLI importtime {cumulative_us}us exceeded budget {MAX_CLI_IMPORTTIME_US}us"
    )


def _run(code: str) -> None:
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.perf
@pytest.mark.parametrize(("argument", "status"), [("--help", 0), ("--no-such-flag", 2)])
def test_help_and_usage_errors_leave_without_loading_the_agent_stack(
    argument: str, status: int
) -> None:
    _run(
        "import sys\n"
        "import py_agent.bootstrap.cli as cli\n"
        "try:\n"
        f"    cli.main([{argument!r}])\n"
        "except SystemExit as stop:\n"
        f"    assert stop.code == {status}, stop.code\n"
        "else:\n"
        "    raise AssertionError('argparse did not exit')\n"
        "loaded = {'asyncio', 'pydantic_ai', 'pydantic_ai_harness', 'openai'} & set(sys.modules)\n"
        "assert not loaded, f'Loaded to print usage: {loaded}'\n"
    )


@pytest.mark.perf
def test_codex_reasoning_levels_resolve_without_the_openai_sdk() -> None:
    _run(
        "import sys\n"
        "from py_agent.core.agent.reasoning import supported_reasoning_levels\n"
        "levels = supported_reasoning_levels('openai-codex:gpt-6.3-astra')\n"
        "assert 'max' in levels, levels\n"
        "assert 'openai' not in sys.modules, 'listing reasoning levels imported the OpenAI SDK'\n"
    )


@pytest.mark.perf
def test_plugins_tui_and_telemetry_do_not_eagerly_import_agent_core_or_server() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import py_agent.plugins; "
                "import py_agent.plugins.builtin; "
                "import py_agent.interfaces.tui; "
                "import py_agent.telemetry; "
                "loaded = set(sys.modules); "
                "forbidden = {'pydantic_ai', 'pydantic_ai_harness', 'openai', "
                "'pydantic_monty', 'uvicorn', 'starlette'} & loaded; "
                "assert not forbidden, f'Leaked heavy imports: {forbidden}'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


@pytest.mark.perf
def test_lifecycle_and_tool_formatting_allocation_budget() -> None:
    sample_args = '{"code": "files = await list_files()\\nlen(files)"}'
    state = TurnState(session_id="perf-sess")
    format_tool_args_markdown("run_code", sample_args)
    truncate_preview("x" * 4000)

    tracemalloc.start()
    try:
        for _ in range(500):
            state = start_turn(state)
            format_tool_args_markdown("run_code", sample_args)
            truncate_preview("x" * 4000)
            state = finish_turn(state, input_delta=10, output_delta=5)
        _current, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert state.completed_turns == 500
    assert state.tokens.total_tokens == 7500
    assert peak_bytes < MAX_FORMAT_PEAK_BYTES


@pytest.mark.perf
@pytest.mark.tui
async def test_tui_streaming_allocation_budget(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        for idx in range(40):
            yield f"chunk-{idx} "

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "perf.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)

    async with app.run_test(size=(120, 40)) as pilot:
        composer = app.query_one("#composer", Composer)
        tracemalloc.start()
        try:
            composer.load_text("Stream 40 chunks")
            await pilot.press("enter")
            await pilot.pause()
            if app._active_task is not None:
                await app._active_task
            await pilot.pause()
            _current, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

    assert peak_bytes < MAX_TUI_STREAM_PEAK_BYTES
