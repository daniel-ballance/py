"""Explicit, quota-consuming subscription checks on synthetic data in disposable workspaces."""

import asyncio
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ag_ui.core import (
    ActivitySnapshotEvent,
    BaseEvent,
    RunFinishedEvent,
    TextMessageContentEvent,
    ToolCallResultEvent,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolReturnPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord

from py_agent.config import PySettings
from py_agent.config.providers import canonical_provider, provider_label
from py_agent.core.agent.reasoning import clamp_reasoning_for_model, label_to_reasoning_level
from py_agent.core.session import LocalRuntime
from py_agent.core.session.store import create_step_store, load_thread_history
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, RunRequest
from py_agent.providers import discovery
from py_agent.providers.catalog import SUBSCRIPTION_MODELS
from py_agent.providers.registry import PROVIDERS, check_provider_status


class ProbeSettings(PySettings):
    """Keep access to subscription storage without injecting user instructions or agents."""

    @property
    def resolved_global_context_files(self) -> tuple[Path, ...]:
        return ()

    def agent_roots(self, extra_dirs: Sequence[Path] = ()) -> tuple[Path, ...]:
        return tuple(extra_dirs)


class ProbeError(Exception):
    """A safe diagnostic containing no raw model, credential or SDK output."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise ProbeError(message)


async def live_models(provider: str, settings: PySettings) -> list[str]:
    match provider:
        case "openai-codex":
            return [m.id for m in await discovery.discover_openai_codex_models()]
        case "claude":
            return [m.id for m in await discovery.discover_claude_models(settings)]
        case "google-ai":
            return [m.id for m in await discovery.discover_google_ai_models(settings)]
        case "x":
            return [m.id for m in await discovery.discover_x_models(settings)]
        case _:
            msg = "Unknown subscription provider"
            raise ProbeError(msg)


def select_model(provider: str, requested: str, models: list[str]) -> str:
    require(bool(models), "No live models returned")
    if requested:
        require(requested in models, "Requested model missing from live discovery")
        return requested
    for model in SUBSCRIPTION_MODELS[provider]:
        if model in models:
            return model
    msg = "No known model in live catalog. Specify PROVIDER:MODEL explicitly"
    raise ProbeError(msg)


def probe_settings(workspace: Path, provider: str, model: str) -> ProbeSettings:
    spec = f"{provider}:{model}"
    level = clamp_reasoning_for_model(spec, "low")
    choice = {"model": spec, "reasoning_effort": level}
    return ProbeSettings(
        workspace=workspace,
        session_db=workspace / ".py" / "sessions.db",
        plan_db=workspace / ".py" / "plans.db",
        model=spec,
        reasoning_effort=label_to_reasoning_level(level) or False,
        shell_tools=(),
        filesystem_tools=("read_file",),
        enabled_plugins=(provider_label(provider), "subagents", "web"),
        plugins={
            "subagents": {"models": {"probe": choice}, "max_running_tasks": 1},
        },
    )


async def seed_history(settings: PySettings, thread: str) -> None:
    """Reach the normal 16-message summarization threshold without 9 extra billed turns."""
    messages: list[ModelMessage] = []
    for number in range(9):
        messages.extend(
            [
                ModelRequest(parts=[UserPromptPart(content=f"Remember checkpoint {number}.")]),
                ModelResponse(parts=[TextPart(content=f"Recorded checkpoint {number}.")]),
            ]
        )
    store = create_step_store(settings)
    run = RunRecord(run_id="seed", conversation_id=thread, agent_name="py")
    await store.register_run(run)
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id=run.run_id,
            conversation_id=thread,
            agent_name="py",
            messages=messages,
            step_index=0,
            state="complete",
        )
    )


def text_of(events: list[BaseEvent]) -> str:
    return "".join(e.delta for e in events if isinstance(e, TextMessageContentEvent))


async def turn(runtime: LocalRuntime, thread: str, prompt: str) -> list[BaseEvent]:
    request = RunRequest(thread_id=thread, prompt=prompt)
    events = [event async for event in runtime.run_stream(request)]
    require(bool(events) and isinstance(events[-1], RunFinishedEvent), "Turn did not finish")
    require(bool(text_of(events).strip()), "Missing streamed text")
    return events


async def read_and_compact(settings: PySettings, marker: str) -> None:
    path = settings.workspace / "probe.txt"
    path.write_text(marker, encoding="utf-8")
    await seed_history(settings, "history")
    async with LocalRuntime(settings) as runtime:
        events = await turn(
            runtime,
            "history",
            "Call run_code with await read_file(path='probe.txt'). "
            "Return just the value read from the file. Remember it for the next turn.",
        )
        require(
            any(
                isinstance(e, ActivitySnapshotEvent)
                and e.activity_type == ACTIVITY_CODE_MODE_TOOL
                and e.content.get("toolName") == "read_file"
                for e in events
            ),
            "Missing Code Mode read",
        )
        require(
            any(isinstance(e, ToolCallResultEvent) and marker in e.content for e in events)
            and marker in text_of(events),
            "File marker missing from result or response",
        )
        info = runtime.session_info("history")
        routes = []
        for operation in ("web_search", "web_fetch"):
            native = operation in info.native_tool_names
            local = operation in info.nested_tool_names
            require(native != local, f"Expected one route for {operation}")
            routes.append(f"{operation} via {'native' if native else 'Code Mode'}")
        print(
            f"  streamed read_file, effort {info.reasoning_effort}, {', '.join(routes)}", flush=True
        )
        summary = await runtime.compact_session("history")
        require(summary.compacted, "Compaction did not change the seeded history")
    path.unlink()


async def resume(settings: PySettings, marker: str) -> None:
    async with LocalRuntime(settings) as runtime:
        events = await turn(runtime, "history", "Without tools, repeat the value from probe.txt.")
        require(marker in text_of(events), "Compacted history did not survive a restart")


async def web(settings: PySettings) -> None:
    async with LocalRuntime(settings) as runtime:
        events = await turn(
            runtime,
            "web",
            "Fetch https://example.com/ using WebFetch if available, otherwise call run_code "
            "with await web_fetch(url='https://example.com/'). Do not search or follow links. "
            "Only return the page heading.",
        )
        info = runtime.session_info("web")
        if "web_fetch" in info.native_tool_names:
            history = await load_thread_history(create_step_store(settings), "web") or []
            fetched = any(
                isinstance(part, NativeToolReturnPart)
                and part.tool_name == "web_fetch"
                and part.outcome == "success"
                for message in history
                for part in message.parts
            )
        else:
            fetched = any(
                isinstance(e, ToolCallResultEvent) and "Example Domain" in e.content for e in events
            )
        require(fetched and "Example Domain" in text_of(events), "Missing verified web fetch")


async def delegate(settings: PySettings) -> None:
    async with LocalRuntime(settings) as runtime:
        await turn(
            runtime,
            "parent",
            "This is a delegation integration test. First call load_capability with "
            "id='sub_agents' if needed. Then call delegate_task once with agent_name='self', "
            "model='probe', background=false and task='Reply with exactly CHILD_OK and use no "
            "tools'. Return its result. You must actually invoke the tool to pass the test.",
        )
        history = await load_thread_history(create_step_store(settings), "parent") or []
        calls = {
            part.tool_call_id
            for message in history
            for part in message.parts
            if isinstance(part, ToolCallPart)
            and part.tool_name == "delegate_task"
            and part.args_as_dict().get("model") == "probe"
        }
        require(bool(calls), "The parent did not select the named model option")
        require(
            any(
                isinstance(part, ToolReturnPart)
                and part.tool_call_id in calls
                and part.outcome == "success"
                and "CHILD_OK" in str(part.content)
                for message in history
                for part in message.parts
            ),
            "The selected child did not return the marker",
        )


BACKEND_SESSION_KEYS = {"claude": "claude_session_id", "google-ai": "acp_session_id"}
"""Bridged providers record the agent CLI session each response came from."""


async def backend_sessions(settings: PySettings, thread: str, provider: str) -> list[object]:
    key = BACKEND_SESSION_KEYS.get(provider)
    history = await load_thread_history(create_step_store(settings), thread) or []
    details = [m.provider_details or {} for m in history if isinstance(m, ModelResponse)]
    return [d[key] for d in details if key is not None and d.get(key) is not None]


async def cancel(settings: PySettings, provider: str) -> None:
    async with LocalRuntime(settings) as runtime:
        await turn(runtime, "stop", "Reply with OK only.")
        request = RunRequest(thread_id="stop", prompt="Count from 1 to 100, one number per line.")
        cancelled = False
        async for event in runtime.run_stream(request):
            if isinstance(event, TextMessageContentEvent) and not cancelled:
                cancelled = runtime.cancel("stop")
        require(cancelled and not runtime.cancel("stop"), "Cancellation did not release the turn")
        await turn(runtime, "stop", "Stop counting. Say READY and nothing else.")
    sessions = set(await backend_sessions(settings, "stop", provider))
    expected = 1 if provider in BACKEND_SESSION_KEYS else 0
    require(len(sessions) == expected, "Cancelling discarded the backend session")


async def restart(settings: PySettings, provider: str, marker: str) -> None:
    async with LocalRuntime(settings) as runtime:
        await turn(runtime, "restart", f"Remember the word {marker}. Reply with OK only.")
    async with LocalRuntime(settings) as runtime:
        events = await turn(runtime, "restart", "Without tools, repeat the word to remember.")
    require(marker in text_of(events), "A restart lost the conversation")
    if provider != "claude":
        return
    history = await load_thread_history(create_step_store(settings), "restart") or []
    last = next(m for m in reversed(history) if isinstance(m, ModelResponse))
    require(
        (last.provider_details or {}).get("claude_resumed_from"),
        "A restart replayed the history instead of resuming the saved Claude Code session",
    )


async def verify(target: str) -> bool:
    provider, _, requested = target.partition(":")
    prefix = canonical_provider(provider)
    stage = "discovery"
    try:
        require(prefix in PROVIDERS, "Unknown subscription provider")
        require(check_provider_status(prefix).signed_in, "Not signed in")
        async with asyncio.timeout(45):
            models = await live_models(prefix, ProbeSettings())
        model = select_model(prefix, requested, models)
        print(f"{provider_label(prefix)}  {len(models)} live models, testing {model}", flush=True)
        settings = probe_settings(Path.cwd(), prefix, model)
        marker = uuid4().hex[:12]
        for stage, check in (
            ("Code Mode and compaction", lambda: read_and_compact(settings, marker)),
            ("session resumption", lambda: resume(settings, marker)),
            ("subagent selection", lambda: delegate(settings)),
            ("cancellation keeps the session", lambda: cancel(settings, prefix)),
            ("restart continues the session", lambda: restart(settings, prefix, marker)),
            ("web fetch", lambda: web(settings)),
        ):
            async with asyncio.timeout(180):
                await check()
            print(f"  PASS  {stage}", flush=True)
    except (ProbeError, OSError, RuntimeError, ValueError, LookupError, ExceptionGroup) as exc:
        reason = str(exc) if isinstance(exc, ProbeError) else type(exc).__name__
        print(f"  FAIL  {provider}  {stage}  {reason}", flush=True)
        return False
    return True


def _emit_provider_checks() -> None:
    if (folder := os.environ.get("SLOP_GUARD_EVIDENCE")) is None:
        return
    raw_plan = os.environ.get("SLOP_GUARD_PLAN")
    names = (
        list(json.loads(raw_plan).get("checks", []))
        if raw_plan is not None
        else ["live_provider_subscriptions"]
    )
    if not names:
        return
    suite = ET.Element("testsuite", name="providers", tests=str(len(names)))
    for name in names:
        ET.SubElement(suite, "testcase", name=name)
    ET.ElementTree(suite).write(Path(folder) / "checks.xml", encoding="utf-8")


async def main(targets: list[str]) -> int:
    planned = "--planned" in targets
    targets = [item for item in targets if item != "--planned"]
    for name in tuple(os.environ):
        if name.startswith("PY_") and name != "PY_HOME":
            del os.environ[name]
    if not targets:
        targets = [p for p in PROVIDERS if check_provider_status(p).signed_in]
    if not targets:
        print("No signed-in subscription providers.")
        return 1
    failures = 0
    for target in dict.fromkeys(targets):
        with TemporaryDirectory(prefix="py-provider-") as tmp, chdir(tmp):
            if not await verify(target):
                failures += 1
    if failures == 0 and planned:
        _emit_provider_checks()
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
