#!/usr/bin/env python3
"""Drive Py and Pi in real Ghostty windows under Hyprland through Cua (cua-driver).

Stdlib only. Run from the Py checkout:

    uv run --locked python scripts/ux_review.py setup
    uv run --locked python scripts/ux_review.py seed
    uv run --locked python scripts/ux_review.py launch py --size wide -- -m MODEL
    uv run --locked python scripts/ux_review.py launch pi --size wide
    uv run --locked python scripts/ux_review.py do type /help ";;" key return ";;" shot help
    uv run --locked python scripts/ux_review.py tour
    uv run --locked python scripts/ux_review.py teardown

Each window lives on its own invisible Hyprland headless output, so it is rendered (and can be
captured) without covering the operator's screen. Wayland has one keyboard focus per seat, so
input briefly focuses the target window and then gives focus back.
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

OUTPUTS = {"py-ux": "PYUX", "pi-ux": "PIUX"}
SIZES = {"wide": (1180, 840), "normal": (740, 600), "narrow": (450, 300)}
INPUT_STEPS = frozenset({"type", "key", "hotkey", "click", "scroll"})
FOCUS_SETTLE_SECONDS, STEP_GAP_SECONDS = 0.12, 0.15


def repo_root() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False
    )
    return Path(out.stdout.strip() or ".").resolve()


def review_dir() -> Path:
    path = Path(os.environ.get("UX_REVIEW_DIR", repo_root() / ".ux-review"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def run(cmd: list[str], *, check: bool = False) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True, check=check)
    return (done.stdout + done.stderr).strip()


def hypr_list(what: str) -> list[dict[str, Any]]:
    return cast("list[dict[str, Any]]", json.loads(run(["hyprctl", what, "-j"]) or "[]"))


def hypr_dict(what: str) -> dict[str, Any]:
    parsed = json.loads(run(["hyprctl", what, "-j"]) or "{}")
    return cast("dict[str, Any]", parsed) if isinstance(parsed, dict) else {}


def dispatch(lua: str) -> None:
    # Hyprland's Lua config: `hyprctl dispatch` evaluates a dispatcher expression.
    run(["hyprctl", "dispatch", lua])


def cua(tool: str, args: dict[str, object], shot: Path | None = None) -> str:
    cmd = ["cua-driver", "call", tool, json.dumps(args)]
    if shot is not None:
        cmd += ["--screenshot-out-file", str(shot)]
    out = run(cmd)
    if '"code"' in out[:60] or out.startswith("error"):
        print(f"[cua {tool}] {out[:400]}", file=sys.stderr)
    return out


def monitors() -> dict[str, dict[str, Any]]:
    return {str(m["name"]): m for m in hypr_list("monitors")}


def client(title: str) -> dict[str, Any] | None:
    for c in hypr_list("clients"):
        if c.get("title") == title:
            return c
    return None


def cmd_setup(_args: argparse.Namespace) -> None:
    if shutil.which("cua-driver") is None:
        sys.exit("cua-driver not found: install the cua-driver package first")
    if "is running" not in run(["cua-driver", "status"]):
        env = dict(os.environ, CUA_DRIVER_RS_ENABLE_WAYLAND="1")
        log = review_dir() / "cua-driver.log"
        with log.open("w") as fh:
            subprocess.Popen(
                ["cua-driver", "serve"],
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        time.sleep(2)
    health = cua("health_report", {})
    if '"wayland_backend"' in health and '"skip"' in health.split('"wayland_backend"')[1][:80]:
        sys.exit("cua-driver runs without Wayland: `cua-driver stop` and rerun setup")
    have = monitors()
    for name in OUTPUTS.values():
        if name not in have:
            run(["hyprctl", "output", "create", "headless", name])
    time.sleep(0.5)
    for name, mon in monitors().items():
        if name in OUTPUTS.values():
            ws = mon["activeWorkspace"]["id"]
            print(f"{name}: {mon['width']}x{mon['height']} @ {mon['x']},{mon['y']} workspace {ws}")


def cmd_seed(args: argparse.Namespace) -> None:
    base = Path(args.dir) if args.dir else review_dir() / "scratch"
    for target in (base, base.with_name(base.name + "-pi")):
        if target.exists():
            shutil.rmtree(target)
        (target / "src").mkdir(parents=True)
        (target / "src" / "calc.py").write_text(
            "def add(a, b):\n    return a + b\n\n\ndef divide(a, b):\n    return a / b\n\n\n"
            "def mean(xs):\n    return sum(xs) / len(xs)\n",
            encoding="utf-8",
        )
        (target / "README.md").write_text("# Scratch\n\nA tiny calculator.\n", encoding="utf-8")
        (target / "long.txt").write_text(
            "".join(f"line {i}\n" for i in range(1, 401)), encoding="utf-8"
        )
        run(["git", "-C", str(target), "init", "-q"], check=True)
        run(["git", "-C", str(target), "add", "-A"], check=True)
        run(["git", "-C", str(target), "commit", "-qm", "init"], check=True)
        print(target)


def place(title: str, size: str) -> None:
    found = client(title)
    if found is None:
        sys.exit(f"no window titled {title}")
    mon = monitors().get(OUTPUTS[title])
    if mon is None:
        sys.exit("run `ux.py setup` first")
    width, height = SIZES[size]
    scale = float(mon["scale"])
    logical_w = int(int(mon["width"]) / scale)
    logical_h = int(int(mon["height"]) / scale)
    if width + 20 > logical_w or height + 20 > logical_h:
        sys.exit(f"{size} {width}x{height} does not fit {OUTPUTS[title]} ({logical_w}x{logical_h})")
    addr = found["address"]
    ws = mon["activeWorkspace"]["id"]
    dispatch(
        f'hl.dsp.window.move({{ workspace = "{ws}", follow = false, window = "address:{addr}" }})'
    )
    size_args = f"x = {width}, y = {height}, relative = false"
    dispatch(f'hl.dsp.window.resize({{ {size_args}, window = "address:{addr}" }})')
    x, y = int(mon["x"]) + 10, int(mon["y"]) + 10
    dispatch(f'hl.dsp.window.move({{ x = {x}, y = {y}, window = "address:{addr}" }})')
    time.sleep(1.0)  # let the client redraw at the new size before anyone captures it


def cmd_launch(args: argparse.Namespace) -> None:
    title = f"{args.app}-ux"
    if client(title) is None:
        scratch = review_dir() / ("scratch" if args.app == "py" else "scratch-pi")
        if args.app == "py":
            inner = ["uv", "run", "--locked", "--project", str(repo_root()), "py", *args.extra]
        else:
            inner = ["pi", *args.extra]
        script = review_dir() / f"run-{args.app}.sh"
        exports = "".join(f"export {shlex.quote(pair)}\n" for pair in args.env)
        script.write_text(
            f"#!/bin/bash\ncd {shlex.quote(str(scratch))}\n{exports}exec {shlex.join(inner)}\n",
            encoding="utf-8",
        )
        script.chmod(0o755)
        mon = monitors().get(OUTPUTS[title])
        if mon is None:
            sys.exit("run `ux.py setup` first")
        ws = mon["activeWorkspace"]["id"]
        # hyprctl prints a spurious "expected a dispatcher" error here; the exec still happens.
        dispatch(
            f'hl.exec_cmd("ghostty --title={title} -e {script}", '
            f'{{ workspace = "{ws} silent", float = true }})'
        )
        for _ in range(40):
            if client(title) is not None:
                break
            time.sleep(0.25)
        time.sleep(args.settle)
    place(title, args.size)
    print(title, SIZES[args.size])


def cmd_size(args: argparse.Namespace) -> None:
    place(args.title, args.size)


def cua_target(title: str) -> dict[str, object]:
    for w in json.loads(cua("list_windows", {}))["windows"]:
        if w["title"] == title:
            return {"pid": w["pid"], "window_id": w["window_id"]}
    sys.exit(f"cua cannot see {title}: is cua-driver running with CUA_DRIVER_RS_ENABLE_WAYLAND=1?")


def active_address() -> str:
    return str(hypr_dict("activewindow").get("address", ""))


def focus(address: str) -> None:
    dispatch(f'hl.dsp.focus({{ window = "address:{address}" }})')


def step(target: dict[str, object], name: str, rest: list[str]) -> None:
    desktop: dict[str, object] = {"scope": "desktop"}
    match name:
        case "shot":
            path = review_dir() / f"{rest[0]}.png"
            out = cua("get_window_state", target, shot=path)
            if "screenshot_error" in out:
                print(
                    f"capture failed for {path.name}; windows overlap or are off-output",
                    file=sys.stderr,
                )
            print(path)
        case "type":
            cua("type_text", {**desktop, "text": " ".join(rest), "delay_ms": 8})
        case "key":
            cua("press_key", {**desktop, "key": rest[0]})
        case "hotkey":
            cua("hotkey", {**desktop, "keys": rest})
        case "click":
            cua("click", {**target, "x": int(rest[0]), "y": int(rest[1])})
        case "scroll":
            cua(
                "scroll",
                {**desktop, "direction": rest[0], "amount": int(rest[1]) if rest[1:] else 3},
            )
        case "sleep":
            time.sleep(float(rest[0]))
        case _:
            sys.exit(f"unknown step {name}")


def do_steps(title: str, tokens: list[str]) -> None:
    target = cua_target(title)
    window = client(title)
    if window is None:
        sys.exit(f"no window titled {title}")
    mine, previous = str(window["address"]), active_address()
    steps: list[list[str]] = [[]]
    for word in tokens:
        if word == ";;":
            steps.append([])
        else:
            steps[-1].append(word)
    try:
        for name, *rest in (s for s in steps if s):
            if name in INPUT_STEPS:
                if active_address() != mine:
                    focus(mine)
                    time.sleep(FOCUS_SETTLE_SECONDS)
            elif previous and previous != mine and active_address() == mine:
                focus(previous)  # hand focus back while waiting or capturing
            step(target, name, rest)
            time.sleep(STEP_GAP_SECONDS)
    finally:
        if previous and previous != mine and active_address() != previous:
            focus(previous)


def cmd_do(args: argparse.Namespace) -> None:
    do_steps(args.title, args.steps)


TOUR = [
    "type /help ;; key return ;; sleep 0.8 ;; shot tour-help",
    "type /hotkeys ;; key return ;; sleep 0.8 ;; shot tour-hotkeys",
    "type / ;; sleep 0.6 ;; shot tour-slash-menu ;; key escape ;; hotkey ctrl u",
    "hotkey ctrl l ;; sleep 1 ;; shot tour-model-modal ;; key escape",
    "type /session ;; key return ;; sleep 0.8 ;; shot tour-session",
    "type /tree ;; key return ;; sleep 1 ;; shot tour-tree ;; key escape",
    "type /resume ;; key return ;; sleep 1 ;; shot tour-resume ;; key escape",
    "type /thinking ;; key return ;; sleep 0.8 ;; shot tour-thinking ;; key escape",
    "type /plugins ;; key return ;; sleep 0.8 ;; shot tour-plugins",
    "type !git status --short ;; key return ;; sleep 1.5 ;; shot tour-bang",
    "type /nope ;; key return ;; sleep 0.5 ;; shot tour-unknown",
]


def cmd_tour(args: argparse.Namespace) -> None:
    for line in TOUR:
        do_steps(args.title, line.split())


def cmd_teardown(_args: argparse.Namespace) -> None:
    for title, output in OUTPUTS.items():
        found = client(title)
        if found is not None:
            dispatch(f'hl.dsp.window.close({{ window = "address:{found["address"]}" }})')
        if output in monitors():
            run(["hyprctl", "output", "remove", output])
    print("closed review windows and headless outputs (cua-driver left running)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "setup", help="start cua-driver (Wayland) and create headless outputs"
    ).set_defaults(fn=cmd_setup)
    seed = sub.add_parser("seed", help="create scratch git repos for Py and Pi turns")
    seed.add_argument("--dir")
    seed.set_defaults(fn=cmd_seed)
    launch = sub.add_parser("launch", help="open py or pi in a sized Ghostty window")
    launch.add_argument("app", choices=["py", "pi"])
    launch.add_argument("--size", choices=sorted(SIZES), default="wide")
    launch.add_argument("--settle", type=float, default=4.0, help="seconds to let the app start")
    launch.add_argument(
        "--env", action="append", default=[], metavar="KEY=VALUE", help="e.g. PY_HOME=/tmp/home"
    )
    launch.set_defaults(fn=cmd_launch)
    size = sub.add_parser("size", help="resize a review window")
    size.add_argument("title", choices=sorted(OUTPUTS))
    size.add_argument("size", choices=sorted(SIZES))
    size.set_defaults(fn=cmd_size)
    do = sub.add_parser(
        "do", help="run steps: shot NAME | type TEXT | key K | hotkey K.. | sleep S"
    )
    do.add_argument("-t", "--title", default="py-ux", choices=sorted(OUTPUTS))
    do.add_argument("steps", nargs=argparse.REMAINDER)
    do.set_defaults(fn=cmd_do)
    tour = sub.add_parser("tour", help="screenshot a scripted tour of slash commands")
    tour.add_argument("-t", "--title", default="py-ux", choices=sorted(OUTPUTS))
    tour.set_defaults(fn=cmd_tour)
    sub.add_parser("teardown", help="close review windows and headless outputs").set_defaults(
        fn=cmd_teardown
    )
    argv = sys.argv[1:]
    extra: list[str] = []
    if argv[:1] == ["launch"] and "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    args = parser.parse_args(argv)
    args.extra = extra
    args.fn(args)


if __name__ == "__main__":
    main()
