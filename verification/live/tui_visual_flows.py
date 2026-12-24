"""Built-wheel Textual Pilot flows for approvals, questions, cancel, and SVG state gallery."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from verification.live.env import BuiltWheelEnv, clean_env, sha256_file

_APPROVALS_DRIVER = """
import asyncio
import json
from pathlib import Path
from pydantic_ai.models.function import FunctionModel
from pydantic_ai_harness.ask_user import AskUserRequest, Question, QuestionOption
from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.prompts.approvals import ApprovalDialog
from py_agent.interfaces.tui.prompts.questions import QuestionDialog
from py_agent.interfaces.tui.transcript.widgets import Composer, ToolCallCard
from py_agent.interfaces.tui.tools.split_cards import CodeModeCard, NestedCard
from py_agent.protocol import ApprovalRequest
from textual.widgets import Input, OptionList, Static

async def wait_until(pilot, predicate, label: str) -> None:
    deadline = asyncio.timeout(5)
    try:
        async with deadline:
            while not predicate():
                await pilot.pause(0.01)
    except TimeoutError as exc:
        if deadline.expired():
            raise AssertionError(f"Timed out waiting for {label}") from exc
        raise

async def run() -> None:
    ws = Path(__WS__)
    ws.mkdir(parents=True, exist_ok=True)
    started = asyncio.Event()

    async def slow_stream(messages, info):
        _ = (messages, info)
        started.set()
        for idx in range(50):
            yield f"chunk-{idx} "
            await asyncio.sleep(0.05)

    settings = PySettings(workspace=ws, enabled_plugins=(), session_db=ws / ".py" / "app.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=slow_stream))
    models_gate = asyncio.Event()
    orig_list_models = runtime.catalog.list_models

    async def gated_list_models():
        await models_gate.wait()
        return await orig_list_models()

    runtime.catalog.list_models = gated_list_models
    app = PyApp(runtime, settings)
    async with app.run_test(size=(100, 30)) as pilot:
        composer = app.query_one("#composer", Composer)
        assert composer.has_focus, "composer must focus while model discovery is blocked"
        await pilot.press("h", "i")
        await pilot.pause()
        assert composer.text == "hi"
        await pilot.press("ctrl+l")
        await wait_until(
            pilot,
            lambda: bool(app.screen.query("#model-search"))
            and app.screen.query_one("#model-search", Input).has_focus,
            "model picker search focus",
        )
        await pilot.press("g", "p", "t")
        search = app.screen.query_one("#model-search", Input)
        await wait_until(pilot, lambda: search.value == "gpt", "model search input")
        models_gate.set()
        await wait_until(
            pilot,
            lambda: bool(getattr(app.screen, "_models", None))
            and app.screen.query_one("#model-list", OptionList).option_count > 0,
            "model picker hydration",
        )
        assert search.value == "gpt"
        await pilot.press("escape")
        await wait_until(
            pilot, lambda: not app.screen.query("#model-search"), "model picker close"
        )
        assert composer.text == "hi"
        composer.clear_input()
        approval_req = ApprovalRequest(
            id="apr-1",
            agent="py",
            tool="run_code",
            arguments={"code": "pwd"},
            reason="Execute workspace command",
        )
        allow_fut = asyncio.get_running_loop().create_future()
        app.push_screen(ApprovalDialog(approval_req), allow_fut.set_result)
        await wait_until(
            pilot,
            lambda: isinstance(app.screen, ApprovalDialog)
            and app.screen.is_mounted
            and app.screen.query_one(OptionList).has_focus,
            "allow ApprovalDialog focus",
        )
        await pilot.press("down", "enter")
        allow_reply = await asyncio.wait_for(allow_fut, timeout=5)
        assert allow_reply.decision == "allow", allow_reply
        deny_fut = asyncio.get_running_loop().create_future()
        app.push_screen(ApprovalDialog(approval_req), deny_fut.set_result)
        await wait_until(
            pilot,
            lambda: isinstance(app.screen, ApprovalDialog)
            and app.screen.is_mounted
            and app.screen.query_one(OptionList).has_focus,
            "deny ApprovalDialog focus",
        )
        await pilot.press("escape")
        deny_reply = await asyncio.wait_for(deny_fut, timeout=5)
        assert deny_reply.decision == "deny", deny_reply
        edit_req = ApprovalRequest(
            id="apr-2",
            agent="py",
            tool="edit_file",
            arguments={"path": "a.py", "old_text": "x = 1", "new_text": "x = 2"},
            reason="Read-only mode asks before every file write.",
        )
        diff_fut = asyncio.get_running_loop().create_future()
        app.push_screen(ApprovalDialog(edit_req), diff_fut.set_result)
        await wait_until(
            pilot,
            lambda: isinstance(app.screen, ApprovalDialog)
            and app.screen.is_mounted
            and app.screen.query_one(OptionList).has_focus,
            "diff ApprovalDialog focus",
        )
        shown = str(app.screen.query_one("#approval-args", Static).render())
        assert "-x = 1" in shown and "+x = 2" in shown, shown
        assert '"old_text"' not in shown, shown
        await pilot.press("escape")
        assert (await asyncio.wait_for(diff_fut, timeout=5)).decision == "deny"
        q_req = AskUserRequest(
            id="q-1",
            questions=(
                Question(
                    question="Choose mode",
                    header="Mode",
                    options=(
                        QuestionOption(label="Fast", description="Quick check"),
                        QuestionOption(label="Deep", description="Full check"),
                    ),
                ),
            ),
        )
        q_fut = asyncio.get_running_loop().create_future()
        app.push_screen(QuestionDialog(q_req), q_fut.set_result)
        await wait_until(
            pilot,
            lambda: isinstance(app.screen, QuestionDialog)
            and app.screen.is_mounted
            and app.screen.query_one(OptionList).has_focus,
            "QuestionDialog focus",
        )
        await pilot.press("enter")
        q_reply = await asyncio.wait_for(q_fut, timeout=5)
        assert q_reply.answers == {"Mode": ["Fast"]}, q_reply
        composer = app.query_one("#composer", Composer)
        legacy = ToolCallCard("edit_file", "legacy", collapsed=True)
        legacy.append_args(json.dumps(edit_req.arguments))
        await legacy.finalize_args()
        excerpt = str(legacy._result_view.render())
        assert "line numbers unavailable" in excerpt and "@@ -1" not in excerpt, excerpt
        failed = ToolCallCard("run_code", "denied", collapsed=True)
        question = ToolCallCard("ask_user_question", "declined", collapsed=True)
        await app.query_one("#transcript").mount(failed, question)
        trace = "Traceback (most recent call last):\\n  File x\\nRuntimeError: denied"
        failed.set_result(trace, outcome="failed")
        assert str(failed._result_view.render()).startswith("RuntimeError: denied")
        await pilot.press("ctrl+o")
        assert trace in str(failed._result_view.render())
        question.set_result("The user declined to answer.")
        assert str(question._result_view.render()) == "Declined"
        assert not question._footer_view.display
        group = CodeModeCard("plan", expanded=False, renderers={})
        await app.query_one("#transcript").mount(group)
        row = {"toolCallId": "plan__1", "toolName": "write_plan",
               "summary": "write_plan(2 items)", "status": "finished"}
        change = {"summary": "Plan created", "detail": "Check the arithmetic", "compact": True}
        group.set_result("ok", metadata={"py.code_group": {"calls": [row], "elapsed": 1.2},
                                         "py.panel_change": change})
        child = group.query_one(NestedCard)
        assert "Plan created" in str(child._header_view.render())
        assert "codemode · 1 call" in str(group._header_view.render())
        child.on_click()
        assert "Check the arithmetic" in str(child._result_view.render())
        assert child._result_view.display
        shell = CodeModeCard("run", expanded=True, renderers={})
        await app.query_one("#transcript").mount(shell)
        rows = [{"toolName":"shell", "toolCallId":"run__1", "summary":"shell(seq 1 1000)",
                 "status":"finished", "cardOutput":"\\n".join(map(str, range(1,1001)))},
                {"toolName":"shell", "toolCallId":"run__2", "summary":"shell(sleep 5)",
                 "status":"interrupted"}]
        snapshot = {"py.code_group":{"calls":rows,"elapsed":1}}
        shell.set_result("", outcome="interrupted", metadata=snapshot)
        done, stopped = shell.query(NestedCard)
        assert str(done._result_view.render()).endswith("999\\n1000")
        assert "interrupted" in str(stopped._header_view.render())
        recovered = ToolCallCard("write_file", "rec-write", collapsed=False)
        await app.query_one("#transcript").mount(recovered)
        recovered.append_args(json.dumps({"path": "crashed.py", "content": "x = 1"}))
        await recovered.finalize_args()
        recovered.set_result(
            "This tool was interrupted with an unknown outcome. "
            "Inspect the current state before retrying.",
            outcome="interrupted",
            metadata={"py.recovery": "unknown"},
            replayed=True,
        )
        rec_body = str(recovered._result_view.render())
        assert "unknown outcome" in rec_body and "x = 1" not in rec_body, rec_body
        rec_foot = str(recovered._footer_view.render())
        assert recovered._footer_view.display and "interrupted" in rec_foot
        composer.load_text("Start slow stream")
        await pilot.press("enter")
        await asyncio.wait_for(started.wait(), timeout=5)
        await pilot.pause(0.1)
        await pilot.press("escape")
        if app._active_task is not None:
            await asyncio.wait_for(app._active_task, timeout=5)
        await wait_until(
            pilot, lambda: not composer.has_class("running"), "composer idle after cancel"
        )

    payload = {
        "passed": True,
        "non_blocking_mount": True,
        "responsive_model_picker": True,
        "approval_allow": True,
        "approval_deny": True,
        "approval_diff": True,
        "question": True,
        "recovery": True,
        "cancel": True,
    }
    print(json.dumps(payload))

asyncio.run(run())
"""

_SVG_GALLERY_DRIVER = """
import asyncio
import os
import json
from pathlib import Path
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.transcript.thinking_view import ThinkingBlock
from py_agent.interfaces.tui.transcript.widgets import Composer, SystemNoticeCard
from py_agent.protocol import CompactionSummary
from py_agent.plugins.builtin.plan_view import _MARKS

class GalleryRuntime(LocalRuntime):
    async def compact_session(self, thread_id, **options):
        return CompactionSummary(
            thread_id=thread_id, messages_before=16, messages_after=16,
            cleared_tool_returns=0, compacted=True,
        )

async def run() -> None:
    out_dir = Path(__OUT__)
    ws = Path(__WS__)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "hello.py").write_text("print(42)\\n", encoding="utf-8")

    async def stream_fn(messages, info):
        _ = info
        if len(messages) == 1:
            code = '{"code": "await read_file(path=\\'hello.py\\')"}'
            yield {0: DeltaToolCall(name="run_code", json_args=code)}
            return
        yield "Read `hello.py`: prints `42`."

    settings = PySettings(workspace=ws, session_db=ws / ".py" / "long-session-database-for-wrap.db")
    results = {}

    def make_app() -> PyApp:
        model = FunctionModel(stream_function=stream_fn, model_name="claude-opus-5-5")
        rt = GalleryRuntime(settings, model=model)
        return PyApp(rt, settings)

    app_idle = make_app()
    async with app_idle.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        composer = app_idle.query_one("#composer", Composer)
        assert composer.region.height > 0 and composer.region.bottom <= 24
        (out_dir / "tui_idle_compact.svg").write_text(
            app_idle.export_screenshot(title="Py Idle (80x24)"), encoding="utf-8"
        )
        results["idle_compact"] = "tui_idle_compact.svg"
        await pilot.resize_terminal(60,18)
        composer.load_text("/session")
        await pilot.press("enter")
        await pilot.pause()
        stats = str(app_idle.query(SystemNoticeCard).last().render())
        database = stats.split("Database:  ",1)[1].split("Model:",1)[0]
        assert "\\n           " in database, database
        assert _MARKS == {
            "in_progress": ">", "pending": " ", "blocked": "!", "completed": "X", "cancelled": "-"
        }
        composer.load_text("/model openai-codex:gpt-6.3-astra")
        await pilot.press("enter")
        await pilot.pause()
        switched = str(app_idle.query(SystemNoticeCard).last().render())
        assert "Switched model to: chatgpt:gpt-6.3-astra" in switched, switched
        app_idle.notify("Inline warning", severity="warning")
        await pilot.pause()
        assert not list(app_idle._notifications)
        assert "Inline warning" in str(app_idle.query(SystemNoticeCard).last().render())
        composer.load_text("row\\n" * 12 + "last")
        composer.move_cursor(composer.document.end)
        await pilot.pause()
        await pilot.press("shift+enter")
        await pilot.pause()
        assert composer.cursor_location == (13, 0)
        assert composer.scroll_y <= 13 < composer.scroll_y + composer.content_size.height
        composer.clear_input()
        app_idle.copy_to_clipboard("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
        await pilot.press("ctrl+v")
        await pilot.pause()
        assert composer.text == "[image #1 PNG]" and len(composer.images) == 1
        assert composer.images[0].source.mime_type == "image/png"
        (out_dir / "tui_image.svg").write_text(app_idle.export_screenshot(title="Paste"))
        results["image_paste"] = "tui_image.svg"
        await pilot.press("ctrl+c")
        assert not composer.text and not composer.images and not composer._pastes

    app_wide = make_app()
    async with app_wide.run_test(size=(120, 40)) as pilot:
        composer = app_wide.query_one("#composer", Composer)
        composer.load_text("Inspect hello.py")
        await pilot.press("enter")
        await pilot.pause()
        if app_wide._active_task is not None:
            await app_wide._active_task
        await pilot.pause()
        footer = str(app_wide.query_one("#status-bar").render()).splitlines()[1]
        assert "$0." in footer and "(sub)" in footer, footer
        results["footer_session_cost"] = "$" + footer.split("$", 1)[1].split()[0]
        (out_dir / "tui_stream_tools_wide.svg").write_text(
            app_wide.export_screenshot(title="Py Stream + Tools (120x40)"), encoding="utf-8"
        )
        results["stream_tools_wide"] = "tui_stream_tools_wide.svg"
        block = ThinkingBlock("**Checking the example**")
        await app_wide.query_one("#transcript").mount(block)
        assert str(block.render()) == "Checking the example"
        await pilot.press("ctrl+t")
        assert "ctrl+t to show" in str(block.render())
        await pilot.press("ctrl+t")
        assert str(block.render()) == "Checking the example"
        composer.load_text("/compact")
        await pilot.press("enter")
        await pilot.pause()
        notices = [str(card.render()) for card in app_wide.query(SystemNoticeCard)]
        assert "Context compacted. Kept 16 messages." in notices, notices
        composer.load_text("/model")
        await pilot.press("enter")
        await pilot.pause(0.2)
        (out_dir / "tui_modal_model.svg").write_text(
            app_wide.export_screenshot(title="Py Model Modal (120x40)"), encoding="utf-8"
        )
        results["modal_model"] = "tui_modal_model.svg"
        await pilot.press("escape")
        await pilot.pause()

    recorder = ws / "herdr"
    recorder.write_text('#!/bin/sh\\necho "$@" >> "${0%/*}/reports"\\n')
    recorder.chmod(0o700)
    os.environ.update(
        HERDR_ENV="1", HERDR_BIN_PATH=str(recorder), HERDR_PANE_ID="w1:p1",
        HERDR_SOCKET_PATH=str(ws / "socket"),
    )
    settings = settings.model_copy(update={"enabled_plugins": (*settings.enabled_plugins, "herdr")})
    app_tiny = make_app()
    async with app_tiny.run_test(size=(60, 18)) as pilot:
        await pilot.pause()
        composer = app_tiny.query_one("#composer", Composer)
        assert composer.region.height > 0 and composer.region.bottom <= 18
        hint = composer.render_line(0).text
        assert hint == str(composer.placeholder) and hint.endswith("/ commands  @ files"), hint
        (out_dir / "tui_compact_60x18.svg").write_text(
            app_tiny.export_screenshot(title="Py Compact (60x18)"), encoding="utf-8"
        )
        results["compact_60x18"] = "tui_compact_60x18.svg"

        log = ws / "reports"
        async with asyncio.timeout(3):
            while not log.exists() or "--display-agent" not in log.read_text():
                await pilot.pause(0.02)
    reports = (ws / "reports").read_text()
    assert "--state idle" in reports and "--agent-session-id" in reports, reports
    assert "--display-agent Py: chatgpt:" in reports and "pane release-agent" in reports, reports
    print(json.dumps(results))

asyncio.run(run())
"""


def run_tui_approvals_questions_and_cancel(
    env: BuiltWheelEnv, _artifact_dir: Path
) -> dict[str, Any]:
    driver = env.tmp_dir / "approvals_driver.py"
    code = _APPROVALS_DRIVER.replace("__WS__", repr(str(env.tmp_dir / "approvals-ws")))
    driver.write_text(code.strip() + "\n", encoding="utf-8")
    result = subprocess.run(
        [str(env.venv_python), "-I", str(driver)],
        cwd=env.tmp_dir,
        env=clean_env({"PY_HOME": str(env.tmp_dir / "approvals-home")}),
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        msg = f"approvals driver failed ({result.returncode}): {result.stderr}"
        raise RuntimeError(msg)
    return json.loads(result.stdout)


def run_tui_svg_state_gallery(env: BuiltWheelEnv, artifact_dir: Path) -> dict[str, Any]:
    driver = env.tmp_dir / "svg_gallery_driver.py"
    code = _SVG_GALLERY_DRIVER.replace("__OUT__", repr(str(artifact_dir))).replace(
        "__WS__", repr(str(env.tmp_dir / "svg-ws"))
    )
    driver.write_text(code.strip() + "\n", encoding="utf-8")
    result = subprocess.run(
        [str(env.venv_python), "-I", str(driver)],
        cwd=env.tmp_dir,
        env=clean_env({"PY_HOME": str(env.tmp_dir / "svg-home")}),
        check=False,
        capture_output=True,
        text=True,
        timeout=45,
    )
    if result.returncode != 0:
        msg = f"svg gallery driver failed ({result.returncode}): {result.stderr}"
        raise RuntimeError(msg)
    mapping: dict[str, str] = json.loads(result.stdout)
    expected_markers = {
        "idle_compact": "interrupt",
        "image_paste": "image",
        "stream_tools_wide": "codemode",
        "modal_model": "Select",
        "compact_60x18": "idle",
    }
    artifacts: dict[str, dict[str, Any]] = {}
    for label, marker in expected_markers.items():
        svg_path = artifact_dir / mapping[label]
        text = svg_path.read_text(encoding="utf-8")
        if "<svg" not in text or marker not in text:
            msg = f"Invalid SVG screenshot {svg_path}: missing {marker!r}"
            raise AssertionError(msg)
        artifacts[label] = {
            "file": svg_path.name,
            "bytes": len(text.encode("utf-8")),
            "sha256": sha256_file(svg_path),
        }
    if not mapping.get("footer_session_cost", "").startswith("$"):
        msg = "The priced turn did not show the session spend in the footer"
        raise AssertionError(msg)
    return {
        "passed": True,
        "svgs": artifacts,
        "footer_session_cost": mapping["footer_session_cost"],
        "compaction": _compaction_proof(env),
    }


def _compaction_proof(env: BuiltWheelEnv) -> dict[str, Any]:
    workspace = env.tmp_dir / "background-ws"
    workspace.mkdir(exist_ok=True)
    proof = subprocess.run(
        [
            str(env.venv_python),
            "-I",
            str(Path(__file__).with_name("compaction_driver.py").resolve()),
        ],
        cwd=workspace,
        env=clean_env(
            {"PY_HOME": str(env.tmp_dir / "background-home"), "PYDANTIC_AI_NO_BANNER": "1"}
        ),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return json.loads(proof.stdout)
