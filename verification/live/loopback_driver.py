"""Deterministic HTTP/SSE provider running only against the installed wheel."""

import asyncio
import json
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import create_http_app


class ReadyServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.ready = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.ready.set()


def record_request(messages, trace, run_id):
    """Record only the new user parts and the run ID actually seen by the model."""
    latest = next((i for i, m in reversed(list(enumerate(messages))) if m.kind == "response"), -1)
    inputs = [
        p.content for m in messages[latest + 1 :] for p in m.parts if p.part_kind == "user-prompt"
    ]
    if inputs == ["STEER_TOOL"]:
        trace.clear()
    if inputs and (trace or inputs == ["STEER_TOOL"]) and inputs != ["RESTORE_TOOL"]:
        trace.append(
            {
                "inputs": inputs,
                "run": run_id,
                "preceding": [p.content for p in messages[latest].parts if p.part_kind == "text"],
            }
        )
        Path("requests.json").write_text(json.dumps(trace))
    return inputs


class RequestProbe(FunctionModel):
    """The native run ID is present even when a merged message has no ID."""

    def __init__(self):
        super().__init__(stream_function=self.respond)
        self.trace = []
        self.inputs = []

    @asynccontextmanager
    async def request_stream(
        self, messages, model_settings, model_request_parameters, run_context=None
    ):
        assert run_context is not None
        self.inputs = record_request(messages, self.trace, run_context.run_id)
        async with super().request_stream(
            messages, model_settings, model_request_parameters, run_context
        ) as stream:
            yield stream

    async def respond(self, messages, info):
        _ = info
        if self.inputs == ["Follow up question"]:
            for chunk in ("ECHO_OK:\n\n- first", " row\n- last", " row\n\n> final", " quote"):
                yield chunk
                await asyncio.sleep(0.14)
            return
        yield queue_reply(messages, self.inputs) or tool_reply(messages)


def queue_reply(messages, inputs):
    last_text = str(messages[-1])
    if "STEER_TOOL" in last_text or "RESTORE_TOOL" in last_text:
        seconds = 3 if "STEER_TOOL" in last_text else 12
        args = json.dumps({"code": f"await shell(command='sleep {seconds}')"})
        return {0: DeltaToolCall(name="run_code", json_args=args)}
    if inputs == ["USE_DETAIL"]:
        return "SECOND_STEER_RECEIVED"
    if inputs == ["USE_NEW_PLAN", "USE_DETAIL"]:
        return "BOTH_STEERS_RECEIVED"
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
    await asyncio.to_thread(ws.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread((ws / "hello.py").write_text, "print(42)\n", encoding="utf-8")
    await asyncio.to_thread((ws / "alpha.txt").write_text, "MARKER_ALPHA_99\n", encoding="utf-8")

    settings = PySettings(
        workspace=ws,
        enabled_plugins=(),
        session_db=db_path,
        steering_mode="all" if sys.argv[4] == "all" else "one-at-a-time",
    )
    runtime = LocalRuntime(settings, model=RequestProbe())
    config = uvicorn.Config(create_http_app(runtime), host="127.0.0.1", port=0, log_level="error")
    server = ReadyServer(config)
    with config.bind_socket() as listener:
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        await server.ready.wait()
        await asyncio.to_thread(
            ready_file.write_text, json.dumps({"url": f"http://127.0.0.1:{port}"}), encoding="utf-8"
        )
        await task


if __name__ == "__main__":
    asyncio.run(main())
