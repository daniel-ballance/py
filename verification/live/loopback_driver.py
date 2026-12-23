"""Deterministic HTTP/SSE provider running only against the installed wheel."""

import asyncio
import json
import os
import re
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.profiles import ModelProfile

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import create_http_app
from py_agent.plugins import PluginContext, PluginRegistry, ProviderExtension, PyPlugin
from py_agent.protocol import ModelCatalogEntry


def _write_json_atomic(path: Path, payload: object) -> None:
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    tmp_path.replace(path)


class ReadyServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.ready = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.ready.set()


def is_directory_note(part):
    """Match only Harness's own working-directory note, which untrusted folders get as a prompt."""
    marker = 'kind="pydantic_ai.capability_instructions" capability="announce_working_directory"'
    if isinstance(part.content, str):
        return part.content.startswith(f"<system>The accompanying <pyai:data {marker}>")
    first = part.content[0]
    return getattr(first, "content", first) == f"<pyai:data {marker}>"


def new_inputs(messages, latest):
    """Return every user part after the latest response, except the working-directory note."""
    return [
        p.content
        for m in messages[latest + 1 :]
        for p in m.parts
        if p.part_kind == "user-prompt" and not is_directory_note(p)
    ]


def record_request(messages, trace, run_id):
    """Record only the new user parts and the run ID actually seen by the model."""
    latest = next((i for i, m in reversed(list(enumerate(messages))) if m.kind == "response"), -1)
    inputs = new_inputs(messages, latest)
    reset_markers = (["STEER_TOOL"], ["QUEUE_HOLD_A"], ["QUEUE_HOLD_B"])
    if inputs in reset_markers:
        trace.clear()
    if inputs and (trace or inputs in reset_markers) and inputs != ["RESTORE_TOOL"]:
        trace.append(
            {
                "inputs": inputs,
                "run": run_id,
                "preceding": [p.content for p in messages[latest].parts if p.part_kind == "text"],
            }
        )
        _write_json_atomic(Path("requests.json"), trace)
    return inputs


_REF_FILE_RE = re.compile(r'<referenced_file path="([^"\n]+)">')


def record_diff_request(messages, trace, run_id):
    """Record every model request and referenced_file attachment for diff review flows."""
    latest = next((i for i, m in reversed(list(enumerate(messages))) if m.kind == "response"), -1)
    inputs = [str(content) for content in new_inputs(messages, latest)]
    if inputs:
        attachments = [match for text in inputs for match in _REF_FILE_RE.findall(text)]
        trace.append({"inputs": inputs, "run": run_id, "attachments": attachments})
        _write_json_atomic(Path("diff_requests.json"), trace)
    return inputs


async def _wait_for_release() -> None:
    release = Path("release_hold")
    for _ in range(400):
        if await asyncio.to_thread(release.exists):
            return
        await asyncio.sleep(0.05)


def _diff_reply(inputs: list[str]) -> str | None:
    joined = "\n".join(str(item) for item in inputs)
    if "FOLLOWUP_AFTER_DIFF" in joined:
        return "DIFF_FOLLOWUP_OK"
    if "steer with @real.txt" in joined:
        return "DIFF_STEER_OK"
    return None


def record_once_request(probe, messages, *, thinking, run_id):
    """Record model, effort, window, native run ID, and inputs for one-prompt verification."""
    latest = next((i for i, m in reversed(list(enumerate(messages))) if m.kind == "response"), -1)
    inputs = new_inputs(messages, latest)
    if probe.once_trace or any(str(item).startswith("ONCE_") for item in inputs):
        probe.once_trace.append(
            {
                "model": probe.probe_spec,
                "effort": thinking,
                "window": probe.window,
                "run": run_id,
                "inputs": inputs,
            }
        )
        _write_json_atomic(Path("once_requests.json"), probe.once_trace)


class RequestProbe(FunctionModel):
    """The native run ID is present even when a merged message has no ID."""

    def __init__(
        self,
        *,
        record_all: bool = False,
        model_name: str = "probe:daily",
        trace: list | None = None,
        once_trace: list | None = None,
        window: int | None = None,
    ):
        profile = (
            ModelProfile(supports_thinking=True, context_window=window)
            if window is not None
            else None
        )
        super().__init__(stream_function=self.respond, profile=profile)
        self.probe_spec = model_name
        self.window = window
        self.trace = trace if trace is not None else []
        self.diff_trace = []
        self.once_trace = once_trace
        self.inputs = []
        self.record_all = record_all

    @asynccontextmanager
    async def request_stream(
        self, messages, model_settings, model_request_parameters, run_context=None
    ):
        assert run_context is not None
        self.inputs = record_request(messages, self.trace, run_context.run_id)
        if self.record_all:
            record_diff_request(messages, self.diff_trace, run_context.run_id)
        if self.once_trace is not None:
            thinking = (
                model_request_parameters.thinking
                if model_request_parameters.thinking is not None
                else (model_settings or {}).get("thinking")
            )
            record_once_request(
                self,
                messages,
                thinking=thinking,
                run_id=run_context.run_id,
            )
        async with super().request_stream(
            messages, model_settings, model_request_parameters, run_context
        ) as stream:
            yield stream

    async def respond(self, messages, info):
        _ = info
        if self.inputs in (["QUEUE_HOLD_A"], ["QUEUE_HOLD_B"]):
            tag = "A" if self.inputs == ["QUEUE_HOLD_A"] else "B"
            gate = Path(f"release_{tag.lower()}")
            yield f"HOLDING_{tag}"
            for _ in range(400):
                if await asyncio.to_thread(gate.exists):
                    break
                await asyncio.sleep(0.05)
            yield f" HOLD_{tag}_DONE"
            return
        if self.inputs == ["Follow up question"]:
            for chunk in ("ECHO_OK:\n\n- first", " row\n- last", " row\n\n> final", " quote"):
                yield chunk
                await asyncio.sleep(0.14)
            return
        if self.record_all and any("HOLD_DIFF_TURN" in str(item) for item in self.inputs):
            yield "HOLDING_DIFF_TURN..."
            await _wait_for_release()
            yield " HOLD_RELEASED"
            return
        if self.record_all and (reply := _diff_reply(self.inputs)) is not None:
            yield reply
            return
        yield (
            once_reply(messages, self.inputs)
            or queue_reply(messages, self.inputs)
            or tool_reply(messages)
        )


def once_reply(messages, inputs):
    if inputs == ["ONCE_TOOL"]:
        return {0: DeltaToolCall(name="run_code", json_args='{"code": "6 * 7"}')}
    if not inputs and any("ONCE_TOOL" in str(m) for m in messages[-3:]):
        return "ONCE_REVIEW_DONE"
    if inputs == ["ONCE_FOLLOWUP"]:
        return "ONCE_DAILY_DONE"
    return None


class _OnceProbePlugin(PyPlugin):
    name = "probe"

    def __init__(self, trace: list, once_trace: list) -> None:
        self._trace = trace
        self._once_trace = once_trace

    def provider(self, ctx: PluginContext) -> ProviderExtension:
        _ = ctx

        def resolve(model_id: str, _profile: str | None):
            window = 128_000 if model_id == "review" else 64_000
            return RequestProbe(
                model_name=f"probe:{model_id}",
                trace=self._trace,
                once_trace=self._once_trace,
                window=window,
            )

        async def models(_refresh) -> list[ModelCatalogEntry]:
            return [
                ModelCatalogEntry(
                    spec="probe:daily",
                    model_id="daily",
                    provider="probe",
                    reasoning_levels=["low", "medium"],
                    context_window=64_000,
                ),
                ModelCatalogEntry(
                    spec="probe:review",
                    model_id="review",
                    provider="probe",
                    reasoning_levels=["low", "high"],
                    context_window=128_000,
                ),
            ]

        return ProviderExtension(prefix="probe", resolve=resolve, models=models)


_EXACT_QUEUE_REPLIES = {
    ("USE_DETAIL",): "SECOND_STEER_RECEIVED",
    ("USE_NEW_PLAN", "USE_DETAIL"): "BOTH_STEERS_RECEIVED",
    ("DUP_PROMPT",): "DUP_PROMPT_OK",
    ("RACE_ORIG",): "RACE_ORIG_OK",
}


def queue_reply(messages, inputs):
    last_text = str(messages[-1])
    if "STEER_TOOL" in last_text or "RESTORE_TOOL" in last_text:
        code = (
            "await shell(command='until [ -f ../release_steer ]; do sleep 0.05; done', timeout=20)"
            if "STEER_TOOL" in last_text
            else "await shell(command='sleep 12')"
        )
        return {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
    exact = _EXACT_QUEUE_REPLIES.get(tuple(str(part) for part in inputs))
    if exact is not None:
        return exact
    if inputs and str(inputs[0]).startswith("NEXT_"):
        return "FOLLOW_UP_RECEIVED"
    if "USE_NEW_PLAN" in last_text:
        parts = [
            p
            for m in messages
            for p in m.parts
            if p.part_kind in ("tool-return", "user-prompt", "text", "tool-call")
        ]
        kinds = [p.part_kind for p in parts[-3:]]
        expected = ["tool-call", "tool-return", "user-prompt"]
        return (
            "STEER_RECEIVED_BEFORE_FINISH"
            if kinds == expected and parts[-2].tool_name == "run_code"
            else f"UNEXPECTED_SECOND_TURN: {kinds}"
        )
    return None


def tool_reply(messages):
    last_text = str(messages[-1])
    first_user = str(messages[0])
    if "LONG_TURN_CHECK" in first_user:
        rounds = len(messages) // 2
        if rounds >= 51:
            return "Long turn complete."
        args = json.dumps({"code": str(rounds)})
        return {0: DeltaToolCall(name="run_code", json_args=args)}
    if "TOOL_CHECK" in last_text and len(messages) == 1:
        code = '{"code": "await read_file(path=\'hello.py\')"}'
        return {0: DeltaToolCall(name="run_code", json_args=code)}
    if "TOOL_CHECK" in first_user and len(messages) == 3:
        if "print(42)" in last_text:
            return "TOOL_RESULT: hello.py prints 42."
        return f"TOOL_MISSING_OUTPUT: {last_text}"
    return file_reply(messages, last_text)


def file_reply(messages, last_text):
    if "MISSING_CHECK" in last_text and messages[-1].parts[0].part_kind == "user-prompt":
        args = json.dumps({"code": "await read_file(path='missing.txt')"})
        return {0: DeltaToolCall(name="run_code", json_args=args)}
    if "EDIT_CHECK" in last_text and messages[-1].parts[0].part_kind == "user-prompt":
        edit = (
            "source = await read_file(path='hello.py')\n"
            "print('    top_row')\nprint('    next_row')\n"
            "edit = await edit_file(path='hello.py', old_text='print(42)', new_text='print(43)')\n"
            "{'file_echo':source,'edit_echo':edit}"
        )
        return {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": edit}))}
    if "ATTACH_CHECK" in last_text:
        if "MARKER_ALPHA_99" in last_text:
            return "SEEN_ATTACHMENT: alpha.txt verified."
        return "MISSING_ATTACHMENT"
    return f"ECHO_OK: turn {len(messages)}"


async def main() -> None:
    ws = Path(sys.argv[1])
    db_path = Path(sys.argv[2])
    ready_file = Path(sys.argv[3])
    enable_git = len(sys.argv) > 5 and sys.argv[5] == "git"
    await asyncio.to_thread(ws.mkdir, parents=True, exist_ok=True)
    if not enable_git:
        await asyncio.to_thread((ws / "hello.py").write_text, "print(42)\n", encoding="utf-8")
        await asyncio.to_thread(
            (ws / "alpha.txt").write_text, "MARKER_ALPHA_99\n", encoding="utf-8"
        )

    if not enable_git and sys.argv[4] == "all":
        settings = PySettings(
            workspace=ws,
            model="probe:daily",
            reasoning_effort="medium",
            enabled_plugins=(),
            session_db=db_path,
            steering_mode="all",
        )
        plugins = PluginRegistry()
        plugins.register(_OnceProbePlugin([], []))
        runtime = LocalRuntime(settings, plugins=plugins)
    else:
        settings = PySettings(
            workspace=ws,
            enabled_plugins=("git",) if enable_git else (),
            session_db=db_path,
            steering_mode="all" if sys.argv[4] == "all" else "one-at-a-time",
        )
        runtime = LocalRuntime(settings, model=RequestProbe(record_all=enable_git))
    config = uvicorn.Config(create_http_app(runtime), host="127.0.0.1", port=0, log_level="error")
    server = ReadyServer(config)
    with config.bind_socket() as listener:
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        await server.ready.wait()
        await asyncio.to_thread(_write_json_atomic, ready_file, {"url": f"http://127.0.0.1:{port}"})
        await task


if __name__ == "__main__":
    asyncio.run(main())
