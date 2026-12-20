---
name: tui-live-ux-review
description: Live UX review of Py's Textual TUI in real Ghostty windows on Omarchy/Hyprland, driven through Cua (cua-driver) and compared side by side with Pi. Use when asked to exercise, screenshot, judge or polish Py's terminal UI against Pi.
---

# Live UX review of Py's TUI (Ghostty + Cua, against Pi)

Drive Py and Pi in real Ghostty windows with real keystrokes, capture screenshots, judge Py against Pi's
UX qualities, fix what falls short in Textual/TCSS idioms, and re-verify each fix live. Pi is the
reference for *what* (look, feel, interaction), never for *how*: do not port Pi code or architecture.

Everything here is driven by [`scripts/ux_review.py`](../../../scripts/ux_review.py) (stdlib only). Screenshots and scratch
repos go to `.ux-review/` at the repo root (git-ignored) unless `UX_REVIEW_DIR` points elsewhere.

## Prerequisites

- Omarchy (Arch + Hyprland with the **Lua** config), `ghostty`, `hyprctl`, `uv`, `git`.
- Cua: the `cua-driver` package (`/usr/bin/cua-driver`). `cua-driver doctor` must pass.
  Optional: `cua-hyprland-plugin-load` (the plugin is discovery-only today; input does not need it).
- `pi` on `PATH` for the comparison window.
- A model login Py can use. `codex login` covers `openai-codex:*`; use a cheap model such as
  `openai-codex:gpt-6-luna` for live turns. Never fetch secrets yourself; ask the user to sign in.
- Read `AGENTS.md` first. It lists protected paths and the feature-map rule for new TUI behaviour.

## Setup

```bash
U=scripts/ux_review.py
python3 $U setup                     # cua-driver serve with Wayland on, headless outputs PYUX + PIUX
python3 $U seed                      # .ux-review/scratch and scratch-pi git repos for agent turns
python3 $U launch py --size wide -- -m openai-codex:gpt-6-luna
python3 $U launch pi --size wide
python3 $U do shot 00-startup        # .ux-review/00-startup.png
python3 $U do -t pi-ux shot pi-00-startup
```

Sizes (logical px, about 7.3 x 16 px per cell with the default Ghostty font): `wide` ~160x50,
`normal` ~100x36, `narrow` ~60x18. Change size mid-stream with `python3 $U size py-ux narrow`.

Launch defaults to `PY_HOME=.ux-review/py-home` inside the review directory. Override with
`--env PY_HOME=/absolute/path`. For example, run
`PY_HOME=... uv run --locked py plugins enable permissions --global` and add
`[plugins.permissions]\nmode = "read-only"` to get approval prompts.

## Driving

`do` takes steps separated by `;;`: `shot NAME`, `type TEXT`, `key KEY`, `hotkey K1 K2`, `click X Y`,
`scroll up|down N`, `sleep SECONDS`.

```bash
python3 $U do type "/help" ";;" key return ";;" sleep 0.8 ";;" shot help
python3 $U do type "Read src/calc.py and fix divide by zero" ";;" key return ";;" sleep 3 ";;" shot turn-a ";;" sleep 10 ";;" shot turn-b
python3 $U do key escape ";;" sleep 1 ";;" shot interrupted
python3 $U tour                      # scripted slash-command smoke tour, tour-*.png
python3 $U tour --suite layout --prefix p2-before-  # palette, pickers, multiline, scroll
python3 $U tour --suite sweep --prefix p3-after-   # layout and smoke at each size, no model
python3 $U tour --suite split --prefix p3-after-   # five live Py turns in scratch
python3 $U tour --suite steer --prefix p3-after-   # two live turns plus two follow-ups
python3 $U teardown                  # close windows, remove headless outputs
```

Keys use Cua names: `return`, `escape`, `tab`, `up`, `down`, `pageup`, `shift+tab`;
chords with `hotkey ctrl l`, `hotkey ctrl c`. Quit Py with `hotkey ctrl c ;; hotkey ctrl c`; the
Ghostty window closes with it, so relaunch after code changes.

## Matching code mode runs

Use a fresh pair of seeded scratch repos. `seed` replaces both scratch directories, including
their sessions. Quit the previous windows first. Pi ships `builtin:codemode`. Adding the tool
alone still permits direct calls. Set `codemode.mode` to `only` in the scratch project and
load the built-in explicitly when extension discovery is disabled. This uses the existing login.

```bash
mkdir -p .ux-review/scratch-pi/.pi
printf '%s\n' '{"defaultTools":["+codemode","+grep"],"codemode":{"mode":"only"}}' > .ux-review/scratch-pi/.pi/settings.json
python3 $U launch pi --size normal -- --provider openai-codex --model gpt-6-luna \
  --models openai-codex/gpt-6-luna --thinking low --no-mcp --no-extensions \
  -e builtin:codemode --approve --session-dir "$PWD/.ux-review/pi-sessions"
python3 $U tour -t pi-ux --suite codemode --prefix p2-pi-codemode-
python3 $U tour --suite codemode --prefix p2-py-codemode-
```

Use `--approve` only for the project you just seeded. This tour makes five live requests per
window, edits the scratch README and interrupts a sleep. Inspect each frame. Latency varies,
and a long assistant reply can scroll a successful tool offscreen. Rerun affected steps with
`do`. Save grouped and expanded states, verify script visibility, then compare the same
edit after resuming. Distinguish a tool failure from an interrupted script.

## Coverage checklist

Exercise each, screenshot before and after any fix:

- Startup banner, emblem, hints, `[Context]`/`[Skills]`/`[Plugins]` at wide, normal and narrow widths.
- Composer: multiline (shift+enter), paste (collapsed and ctrl+v twice), history (up/down), ctrl+a/e/w/u/k,
  `@file` completion with tab, `!cmd` and `!!cmd`, ctrl+g editor.
- Slash menu filtering and every command in `src/py_agent/interfaces/tui/commands.py`
  (`/help /hotkeys /model /thinking /session /sessions /resume /fork /tree /export /copy /compact
  /queue /plugins /diff /status /plan /clear /quit` and the rest).
- Streaming markdown: headings, lists, tables, code blocks, partial tokens mid-stream.
- Thinking blocks (raise effort with shift+tab, toggle with ctrl+t). Inspect bold headings
  and toggle again after resuming. A short turn may contain no thinking summary.
- F1 before typing, then search by prompt and check Enter dispatches and Esc restores focus.
  Include a match older than the ten most recent sessions. Close the palette before /quit.
- For a repeatable paste, ask for a five-line code block, run `/copy`, then send
  `hotkey ctrl v ;; shot collapsed ;; hotkey ctrl v ;; shot expanded` within one second.
  This replaces the desktop clipboard. Preserve and restore it locally without logging contents.
  Skip /copy when the original clipboard cannot be restored safely.
- Tool cards: read, edit (diff), write, shell, grep, long output (ctrl+o), failing tools.
- Start the split tour in a fresh session. Compare the same two reads compact and expanded.
  Check the heading precedes both, the second parallel call finishes first without moving,
  a caught error stays red and a 40-call loop has 36 more calls reachable with Ctrl+O.
  Keep the last line of `seq 1 1000` visible on expansion. Test a plugin plan summary too.
- Use a known line in src/calc.py for a nested edit. Compare its number, failure markers,
  group time and unique print/return text live, via /resume and after restarting the process
  with `-s SESSION`. Repeat for cancellation. Restart the server too when testing HTTP replay.
- Approvals (read-only permissions) and agent questions (answer and Esc decline).
  Inspect the collapsed denial reason, Ctrl+O traceback and duplicate status text.
- A missing file is a successful harness lookup with a missing-path result. Check the
  marker live and on replay. Run `/compact` after several tools and inspect the notice
  even when context changes without a change in message count.
- Esc mid-stream, mid-tool and while tool arguments are still streaming; queued follow-ups (Enter while
  running) and their restore into the editor after Esc (cursor must land at the end).
- In the steer tour confirm the follow-up appears once in the queue during the sleeping shell
  and during the streaming table, then once in the transcript after each turn. Adjust sleeps
  with `do` if the model starts slowly. Check repeated /resume titles at 60×18 afterwards.
- Model modal (filter, Tab scoped/all, effort, ctrl+f Fast), scoped models, session resume/fork/tree.
- After `/fork example`, verify `/tree` starts on the child. Up and Enter must switch
  to the parent. At 60x18 check actual options in every picker, not just the heading.
- Scrolling a long transcript (PgUp, Jump to latest), resize while streaming, bad model, clean quit.

## Rubric (judge every screen against Pi)

| Quality | Ask |
| --- | --- |
| Hierarchy | Is the one thing that matters brightest? Labels muted, values plain, chrome quiet. |
| Spacing | One blank row between blocks, no double gaps, no cramped stacks, aligned columns. |
| Colour restraint | Colour carries state (ok/error/running/neutral) only. No full-width red blocks. |
| Glyphs | Width-neutral glyphs only (check `unicodedata.east_asian_width`; `◐ ○ ● • → …` are ambiguous and render wide in Ghostty). |
| Jank | No flicker, frozen spinners, ticking clocks after a turn ends, stale frames after resize. |
| Focus | Composer focused after every modal; Esc always backs out; modals size to content. |
| Discoverability | Hints accurate and short; errors say what to do next. |
| States | Empty, loading, interrupted, declined and error states each look intentional. |
| Wording | Plain words, no internal names (hashes, `client shell`, model-facing instructions). |
| Narrow | 60x18 stays usable: nothing clipped mid-word that matters, footer degrades gracefully. |

## Gotchas

- Hyprland config is Lua. `hyprctl dispatch exec ...` fails; use `hl.exec_cmd(cmd, {workspace=...})`
  (it prints a bogus "expected a dispatcher" error but runs), `hl.dsp.window.move/resize/focus`.
- Windows on hidden workspaces are not rendered, so captures come back blank. `setup` creates headless
  outputs; each window lives on its own (overlapping windows fail with `surface_identity_unproven`).
- Headless outputs stay 1920x1080 at scale 1.25 (1536x864 logical) whatever `hl.monitor` says. A
  taller window captures with a white band at the bottom.
- `cua-driver serve` must run with `CUA_DRIVER_RS_ENABLE_WAYLAND=1`, otherwise native Wayland windows
  are invisible to it.
- Wayland has one keyboard focus: background and foreground delivery modes are refused (no libei
  portal, plugin mutation disabled). `ux_review.py` focuses the target, sends input with `scope: "desktop"`,
  then restores the previous focus. Keystrokes the user types in that window of time go to Py.
- Run only one input sequence at a time. The driver checks focus before input. A second
  `launch` with the same title only resizes the existing process, even after switching branches.
- Window-scoped clicks can fail with `background_unavailable` or `screenshot_context_missing`.
  Use Ctrl+O for group expansion and test individual card clicks with Textual's Pilot.
- Speculative reads can have a temporary ID. Match the claimed ID before judging duplicate
  cards. Check applied edit events for line numbers and checkpoint metadata for replay.
- Capture right after a resize can show the old frame; `ux_review.py` waits a second after placing.
- `python3 $U launch py -- ARGS`: everything after `--` goes to `py`.
- Textual CSS is read at startup; restart Py to see TCSS changes.
- Protected paths per `AGENTS.md`. `src/py_agent/interfaces/tui/indicators.py` and `widgets.py` are
  covered by `verification/manifest.json`; editing them needs `--formal` (TLA+, Java) and
  `verification/check_sync.py --update`.
- For a missing JDK, `mise install java@21` followed by
  `mise exec java@21 -- uv run --locked --group formal python scripts/check.py --formal`
  works without activating Java globally.
- Slop-guard runs in tier 1. Budget for it while fixing rather than after: no `#` comments in
  source, at most 350 lines per file, at most 12 public methods per class, zero `noqa` anywhere, and
  every new line must be executed by a test (tier 2 checks coverage of the diff). Put helpers in
  `lifecycle.py` or `tool_display.py` instead of growing `composer.py`, `stream.py` or `ToolCallCard`.
- With no local `main`, set `SLOP_GUARD_BASE` to the commit the review started from.
- Re-shoot every "after" screenshot from the final commit, not mid-refactor. Unit-check display
  helpers against every payload shape (CodeMode returns a bare list, `{"result": ...}`, or
  `{"output", "result", "error"}`), not only the one the live turn happened to produce.
- Check both `!printf` and tool shell output with two equally indented lines. The
  client collector, tool-result cleaner and Code Mode envelope parser can each strip
  the first indent. Test a bare return and a print followed by a returned value.
- A broken PTY flow may not be your fault: check out the base commit in a throwaway worktree and run
  the same flow before you debug your own diff.

## Reporting

Keep a findings table: severity (blocker / major / polish), area, issue, Pi comparison, evidence
(screenshot paths), status (fixed in SHA / open and why). Commit each fix separately with a
conventional-commit message, add or extend a flow in `verification/feature_map.yaml`,
`verification/live/` and `pyproject.toml` for new user-visible behaviour, then run:

```bash
uv run --locked python scripts/check.py --tier 1
uv run --locked python scripts/check.py --tier 2
uv run --locked python scripts/verify_live.py --flow tui_pty_turn_stream_and_tools
uv run --locked python scripts/guard.py check
python3 scripts/ux_review.py teardown
```
