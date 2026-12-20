"""Compare real turn transitions with the labelled, bounded TLC state graph."""

import argparse
import hashlib
import json
import re
import tempfile
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from itertools import product
from pathlib import Path

from py_agent.protocol import (
    LifecycleError,
    TurnPhase,
    TurnState,
    finish_turn,
    release_steer,
    request_cancel,
    request_steer,
    start_turn,
    switch_session,
)
from verification.check_sync import MANIFEST_PATH, ROOT, check_sync, sha256_file
from verification.run_tla import run_all_tla_specs

SNAPSHOT = Path(__file__).with_name("turns.json")
INITIAL = TurnState("1")
type Graph = dict[str, dict[str, str]]
type Step = Callable[[TurnState, str], TurnState]


def view(state: TurnState) -> str:
    tokens = state.tokens
    return (
        f"{state.session_id}:{state.phase}:{int(state.is_active)}:{state.completed_turns}:"
        f"{tokens.input_tokens}:{tokens.output_tokens}:{state.pending_steers}"
    )


def _label(action: str, source: str, target: str) -> str:
    if action == "FinishTurn":
        old, new = source.split(":"), target.split(":")
        return f"finish.{int(new[4]) - int(old[4])}.{int(new[5]) - int(old[5])}"
    return {
        "StartTurn": "start",
        "RequestSteer": "steer",
        "ReleaseSteer": "release",
        "ReleaseAll": "batch",
        "RequestCancel": "cancel",
        "SwitchSession": f"switch.{target.split(':', maxsplit=1)[0]}",
        "ResumeCurrent": f"switch.{source.split(':', maxsplit=1)[0]}",
        "RejectInvalidWhileActive": "reject",
    }[action]


def parse_graph(dot: str) -> Graph:
    fields = (
        "session_id",
        "phase",
        "active_runs",
        "completed_turns",
        "input_tokens",
        "output_tokens",
        "pending_steers",
    )
    states = {}
    edges = []
    roots = []
    for line in dot.splitlines():
        if not re.match(r"^-?\d", line):
            continue
        match = re.match(r'^(-?\d+) (?:-> (-?\d+) )?\[label=("(?:[^"\\]|\\.)*")', line)
        if not match:
            raise ValueError(line)
        src, dst, raw = match.groups()
        label = json.loads(raw)
        if dst is not None:
            edges.append((src, dst, label))
            continue
        values = dict(entry.removeprefix("/\\ ").split(" = ") for entry in label.splitlines())
        assert src not in states
        assert set(values) == set(fields)
        states[src] = ":".join(str(json.loads(values[key])) for key in fields)
        if "style = filled" in line:
            roots.append(states[src])
    assert roots == [view(INITIAL)]
    assert len(states) == len(set(states.values()))
    graph: Graph = {key: {} for key in states.values()}
    for src, dst, action in edges:
        start, end = states[src], states[dst]
        command = _label(action, start, end)
        assert command not in graph[start]
        graph[start][command] = end
    return graph


def regenerate(*, export: bool) -> None:
    with tempfile.TemporaryDirectory() as directory:
        dot = Path(directory) / "turns.dot"
        run_all_tla_specs("turn_lifecycle", graph=dot)
        graph = parse_graph(dot.read_text())
    if export:
        rows = [f'  "{key}": {json.dumps(graph[key], sort_keys=True)}' for key in sorted(graph)]
        SNAPSHOT.write_text("{\n" + ",\n".join(rows) + "\n}\n")
    else:
        assert graph == json.loads(SNAPSHOT.read_bytes()), "TLC graph differs from turns.json"


def step(state: TurnState, command: str) -> TurnState:
    match command.split("."):
        case ["start"]:
            return start_turn(state)
        case ["steer"]:
            return request_steer(state)
        case ["release" | "batch"]:
            return release_steer(state, together=command == "batch")
        case ["cancel"]:
            return request_cancel(state)
        case ["switch", session]:
            return switch_session(state, session)
        case ["finish", incoming, outgoing]:
            return finish_turn(state, input_delta=int(incoming), output_delta=int(outgoing))
        case _:
            raise ValueError(command)


def check_move(state: TurnState, command: str, target: str | None, execute: Step) -> TurnState:
    try:
        observed = execute(state, command)
    except LifecycleError:
        assert target is None, (state, command, target, "rejected")
        return state
    assert view(observed) == target, (state, command, target, observed)
    return observed


def replay(graph: Graph, execute: Step) -> list[str]:
    pending = deque([INITIAL])
    seen = set()
    exercised = []
    while pending:
        state = pending.popleft()
        key = view(state)
        if key in seen:
            continue
        seen.add(key)
        for command, target in graph[key].items():
            if command == "reject":
                assert target == key
                for invalid in ("start", "switch.1", "switch.2"):
                    check_move(state, invalid, None, execute)
            else:
                pending.append(check_move(state, command, target, execute))
            exercised.append(f"{key},{command},{target}")
    assert seen == graph.keys()
    return sorted(exercised)


def explore(graph: Graph) -> list[str]:
    """Generate traces independently of the graph, staying below its three-turn horizon."""
    commands = (
        "start",
        "steer",
        "release",
        "batch",
        "cancel",
        "finish.10.0",
        "finish.0.10",
        "switch.1",
        "switch.2",
    )
    sequences = []
    for trace in product(commands, repeat=4):
        state = INITIAL
        for command in trace:
            state = check_move(state, command, graph[view(state)].get(command), step)
        sequences.append(",".join(trace))
    return sequences


def detect_faults(graph: Graph) -> list[str]:
    def reset(state: TurnState, command: str) -> TurnState:
        if command == f"switch.{state.session_id}" and not state.is_active:
            return TurnState(state.session_id)
        return step(state, command)

    def drop_usage(state: TurnState, command: str) -> TurnState:
        result = step(state, command)
        return replace(result, tokens=state.tokens) if command.startswith("finish.") else result

    def cancel_early(state: TurnState, command: str) -> TurnState:
        result = step(state, command)
        return replace(result, phase=TurnPhase.IDLE) if command == "cancel" else result

    def drop_steer(state: TurnState, command: str) -> TurnState:
        return state if command == "steer" else step(state, command)

    def batch_one(state: TurnState, command: str) -> TurnState:
        return step(state, "release" if command == "batch" else command)

    detected = []
    for fault in (reset, drop_usage, cancel_early, drop_steer, batch_one):
        try:
            replay(graph, fault)
        except AssertionError:
            detected.append(fault.__name__)
    return detected


def inventory(graph: Graph) -> list[str]:
    return sorted(f"{src},{cmd},{dst}" for src in graph for cmd, dst in graph[src].items())


def digest(items: list[str]) -> str:
    return hashlib.sha256("".join(f"{item}\n" for item in items).encode()).hexdigest()


def run(report: Path) -> None:
    if not __debug__ or not check_sync()[0]:
        msg = "Model replay requires assertions and a synchronized manifest"
        raise RuntimeError(msg)
    graph = json.loads(SNAPSHOT.read_bytes())
    (area,) = json.loads(MANIFEST_PATH.read_bytes())["areas"]
    policy = area["conformance"]
    expected = inventory(graph)
    exercised = replay(graph, step)
    sequences = explore(graph)
    detected = detect_faults(graph)
    assert digest(expected) == policy["transitions_sha256"]
    assert exercised == expected
    assert len(set(sequences)) >= policy["min_sequences"]
    assert sorted(detected) == sorted(policy["negative_fixtures"])
    evidence = {
        "name": area["name"],
        "covered_sha256": {p: sha256_file(ROOT / p) for p in area["covered_sha256"]},
        "expected": expected,
        "exercised": exercised,
        "sequences": sequences,
        "detected": detected,
        "counterexamples": [],
    }
    data = {"version": 1, "manifest_sha256": sha256_file(MANIFEST_PATH), "areas": [evidence]}
    report.write_text(json.dumps(data) + "\n")
    print(f"Replayed {len(exercised)} transitions and {len(sequences)} traces, caught {detected}")


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export-graph", action="store_true")
    mode.add_argument("--report", type=Path)
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    if args.export_graph or args.formal:
        regenerate(export=args.export_graph)
    if args.report:
        run(args.report)


if __name__ == "__main__":
    main()
