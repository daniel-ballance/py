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
python3 $U tour --suite steer --prefix p4-after-   # tool, follow-up, Esc, text and two steers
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
- Slash menu filtering and every command in `src/py_agent/interfaces/tui/session/commands.py`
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
- In a new session run the steer tour. Pi uses Enter to steer, Alt+Enter for a separate
  follow-up and Esc to restore pending input. A steer is visible once above the composer,
  then once as a user message after the current tool batch or running script. Pick a
  delivery frame before KESTREL appears in the answer. FOLLOW must start a new turn.
  Check two instructions in order during the table, Alt+Up withdrawal, cursor at the end
  on Esc, and a last-instant steer that should become the next turn. Check /hotkeys too.
  Repeat via HTTP. Verify ordered user parts after tool returns in the model input,
  including when the tool result and prompts share a single request.
- In tmux send real M-Enter (often ESC + CR), then Ctrl+Q with a steer still pending.
  Capture both rows at 60x18. Verify two steers reach successive requests in one run,
  then two follow-ups reach separate runs. Repeat with both modes set to all and
  remap submit, follow-up and dequeue. Check /hotkeys and restore the draft.
  Inspect model inputs and `run_context.run_id` in the wheel flow. A merged request
  may lack a run ID, and Pydantic AI drains again after before_model_request hooks.
  A screenshot alone cannot prove where each instruction was delivered.
- For a combined sweep use `size py-ux 120x40`, `90x30` and `60x18`.
  These pixel sizes fit this Ghostty profile. Verify rows and columns with
  `stty -F /proc/$uv_pid/fd/0 size` using the review window's uv child.
  Give each size and mode its own `tour --prefix`. Run `--suite queues`
  with defaults and `--suite batched` with both modes set to all. Both run
  sleep 14 in scratch and submit two steers and two follow-ups. Wait for idle
  between tours if the provider takes longer than the scripted pause.
  For batched use F2 for `tui.input.submit` and F3 for `app.message.followUp`.
  For `--suite recall-keys` resume a session with a multi-read, edit and recall.
  Bind F6 to `app.model.select`, F7 to `app.session.resume`, F8 to
  `app.session.toggleSort`, F10 to `app.tools.expand`, F11 to
  `tui.select.confirm` and F12 to `tui.select.cancel`. Inspect hints, spend,
  the numbered edit and the recall count. Return a dictionary of child results
  alongside distinct printed output to check for repeated file bodies.
- Restart with a real @file after a client-side shell command. Compare the live
  prompt, snapshot user content, connected replay and ACP projection. File bodies
  belong in model history and snapshot metadata. Searching the serialized snapshot
  alone cannot tell whether they leaked into the transcript.
- After restart compare the original conversation, /fork and /tree. Check keys and latest
  prompts at 60x18. Cold-test legacy previews twice in **different processes** and count
  snapshot loads. An old edit without an applied patch must show an unnumbered excerpt.
  Verify dim timings on slow calls and individual fast durations with Ctrl+O.
- Model modal (filter, Tab scoped/all, effort, ctrl+f Fast), scoped models, session resume/fork/tree.
- After `/fork example`, verify `/tree` starts on the child. Up and Enter must switch
  to the parent. At 60x18 check actual options in every picker, not just the heading.
- Scrolling a long transcript (PgUp, Jump to latest), resize while streaming, bad model, clean quit.

## Background compaction

Use a fresh home and the disposable scratch repo. Keep the plugin opt-in. The example
below is the live review configuration. An ordinary 272k window takes too long to fill.
Run these once, after quitting the previous Py window.

```bash
U=scripts/ux_review.py
home="$PWD/.ux-review/compact-home"
PY_HOME="$home" uv run --locked py plugins enable background_compaction --global
PY_HOME="$home" uv run --locked py plugins enable plan --global
cat >> "$home/config.toml" <<'TOML'
[model_overrides."openai-codex:gpt-6-luna"]
context_window = 11000

[plugins.background_compaction]
clear_at = 75
prepare_at = 80
compact_at = 90
TOML
python3 "$U" launch py --timings --size normal --env PY_HOME="$home" -- -m openai-codex:gpt-6-luna
```

- Start with “The project codename is BLUEBIRD. Remember it.” Ask for a three-step
  plan with the first step active, edit a scratch file, steer during a shell call, then
  read successive blocks of 15–20 lines of a realistic fixture. Keep the fact out of
  the plan and files. Check /session after each turn near 80%. At 5k the portable
  summarizer often has fewer than 16 messages to work with. At 9k the retained tail
  can immediately cross 90% again. Use the smaller windows to exercise fallback.
- Once ready, cross 90% on a **new** turn by attaching a 1–2k-token file with @.
  Ask for the original codename without giving it away. Compare a plain text control
  and a plain text adoption. Ask separately for a second fact given only as a steer.
  Check another turn after adoption. The provider's measured usage can put a retained
  tail above 80% even if the immediate post-compaction estimate looked lower.
  The optional review launcher writes timing, compaction mode,
  thread and usage only to .ux-review/timings.jsonl. Times are seconds from entry
  into the runtime. A first tool argument can precede cutover, so distinguish first
  token from first assistant text. Record slow inline fallbacks separately.
- Observe the context drop, a single muted notice, plan continuity, original split
  cards and diffs after restart (Ctrl+Home). Adjacent requests may merge during
  compaction. Check every user message at the join. Test stale model, blocked and
  failed preparation, /compact during preparation, Escape and steering at cutover
  with the deterministic tests. The installed-wheel SVG flow holds the worker
  blocked while another turn finishes, then requires recall from an adopted summary.
- For Pi, save and restore the scratch project's .pi/settings.json. In the 272k
  model profile set compaction.enabled true, reserveTokens 266000 and keepRecentTokens
  1000. Read a 1k-token file to trigger automatic compaction. Capture the wait
  indicator and the final expandable card. No global Pi changes are needed.

## Rubric (judge every screen against Pi)

| Quality | Ask |
| --- | --- |
| Hierarchy | Is the one thing that matters brightest? Labels muted, values plain, chrome quiet. |
| Spacing | One blank row between blocks, no double gaps, no cramped stacks, aligned columns. |
| Colour restraint | Colour carries state (ok/error/running/neutral) only. No full-width red blocks. |
| Glyphs | Status marks (plan, picker, running) must be N or Na, e.g. ▸ ∘ ✓ ⊘. Keep Pi's typography (· … • — ↑ ↓ ← → ★ ─ ━ └): it's on the allowlist in `tests/test_tui_glyphs.py`. Geometric shapes such as ◐ ○ ● fall back to another font and are banned. Don't swap typography for look-alikes such as ∙ ⋯ ▴ ⟶ ╍. Check the primary font with fc-match and fc-query. Compare ▸ ∘ ✓ ⊘ in a scratch file via !cat at normal and 60×18. Check /session hanging indents, running footer, model picker and child tasks. The banner uses terminal block art. |
| Jank | No flicker, frozen spinners, ticking clocks after a turn ends, stale frames after resize. |
| Focus | Composer focused after every modal; Esc always backs out; modals size to content. |
| Discoverability | Hints accurate and short; errors say what to do next. |
| States | Empty, loading, interrupted, declined and error states each look intentional. |
| Wording | Plain words, no internal names (hashes, `client shell`, model-facing instructions). |
| Narrow | 60x18 stays usable: nothing clipped mid-word that matters, footer degrades gracefully. |

## Proving recall after compaction

- Plant the detail in an ordinary second turn. Py deliberately carries opening
  prompts and mid-tool corrections into portable summaries. Fill the context with
  unrelated work, then use `/compact` with a narrow focus. For automatic runs put
  the detail midway through a longer manifest and cross the thresholds above.
- Inspect the actual saved summary **and** the latest model history with
  `load_thread_history`. A hydrated transcript shows the original messages again.
  Only count a recovery if the detail is absent before asking. Create forks before
  the first question to avoid handing later tests the answer.
- Ask naturally without naming a tool. Check the lookup, answer and Ctrl+O excerpt
  after restart, on a fork and in an unrelated session. Delete a scratch file after
  a script returns only its length. The answer should come from the work log.
- With `--timings`, compare `recall_seconds` for each lookup, `first_text`, total
  turn `seconds`, `input`, `cached` and `output`. A second model request includes
  the whole prompt again. Use consecutive response usage to measure the input
  increase separately. Keep queries and returned text out of timing logs.

## Gotchas

- Hyprland config is Lua. `hyprctl dispatch exec ...` fails; use `hl.exec_cmd(cmd, {workspace=...})`
  (it prints a bogus "expected a dispatcher" error but runs), `hl.dsp.window.move/resize/focus`.
- Windows on hidden workspaces are not rendered, so captures come back blank. `setup` creates headless
  outputs; each window lives on its own (overlapping windows fail with `surface_identity_unproven`).
- Headless outputs stay 1920x1080 at scale 1.25 (1536x864 logical) whatever `hl.monitor` says. A
  taller window captures with a white band at the bottom.
- `cua-driver serve` must run with `CUA_DRIVER_RS_ENABLE_WAYLAND=1`, otherwise native Wayland windows
  are invisible to it.
- If `hyprctl locked` is true, ask the operator to unlock. A captured headless
  window can still look normal while Hyprland refuses focus.
- Wayland has one keyboard focus: background and foreground delivery modes are refused (no libei
  portal, plugin mutation disabled). `ux_review.py` focuses the target, sends input with `scope: "desktop"`,
  then restores the previous focus. Keystrokes the user types in that window of time go to Py.
- Run only one input sequence at a time. The driver checks focus before input. A second
  `launch` with the same title only resizes the existing process, even after switching branches.
- Desktop scrolling needs x and y even when Cua lists them as optional. The driver uses the
  centre of the focused Ghostty window in Hyprland desktop coordinates. Check the transcript
  moved and the jump-to-latest hint appeared before testing Ctrl+End.
- Window-scoped clicks can fail with `background_unavailable` or `screenshot_context_missing`.
  Use Ctrl+O for group expansion and test individual card clicks with Textual's Pilot.
- A listener may run after `ctx.emit()` returns. Build result cards from the
  completed call or handle either ordering. Test with a slow stream consumer.
- Speculative reads can have a temporary ID. Match the claimed ID before judging duplicate
  cards. Check applied edit events for line numbers and checkpoint metadata for replay.
- Capture right after a resize can show the old frame; `ux_review.py` waits a second after placing.
- `python3 $U launch py -- ARGS`: everything after `--` goes to `py`.
- Textual CSS is read at startup; restart Py to see TCSS changes.
- Protected paths per `AGENTS.md`. `src/py_agent/interfaces/tui/chrome/indicators.py` and `widgets.py` are
  covered by `verification/manifest.json`; editing them needs `--formal` (TLA+, Java) and
  `verification/check_sync.py --update`.
- For a missing JDK, `mise install java@21` followed by
  `mise exec java@21 -- uv run --locked --group formal python scripts/check.py --formal`
  works without activating Java globally.
- Slop-guard runs in tier 1. Budget for it while fixing rather than after: no `#` comments in
  source, at most 350 lines per file, at most 12 public methods per class, zero `noqa` anywhere, and
  every new line must be executed by a test (tier 2 checks coverage of the diff). Put helpers in
  `transcript/lifecycle.py` or `tools/display.py` instead of growing `composer.py`, `stream.py` or `ToolCallCard`.
- With no local `main`, set `SLOP_GUARD_BASE` to the commit the review started from.
- Re-shoot every "after" screenshot from the final commit, not mid-refactor. Unit-check display
  helpers against every payload shape (CodeMode returns a bare list, `{"result": ...}`, or
  `{"output", "result", "error"}`), not only the one the live turn happened to produce.
- Check both `!printf` and tool shell output with two equally indented lines. The
  client collector, tool-result cleaner and Code Mode envelope parser can each strip
  the first indent. Test a bare return and a print followed by a returned value.
- A broken PTY flow may not be your fault: check out the base commit in a throwaway worktree and run
  the same flow before you debug your own diff.

- Keep the checkout fixed throughout tier 2. Read every FAIL line and the exit status.
  Inspect the LCOV DA records for changed **statements**. A change inside a multiline
  expression may be charged to the opening assignment several lines above the diff.

To reproduce load-only races, run the affected flows under bounded CPU load on a
review machine. Stop just the load workers you created when the flows finish.

```bash
(
  workers=()
  trap 'kill "${workers[@]}" 2>/dev/null || true' EXIT
  for i in $(seq 32); do
    timeout 400 sh -c 'while :; do :; done' &
    workers+=("$!")
  done
  uv run --locked python scripts/verify_live.py --flow tui_pty_turn_stream_and_tools --flow tui_svg_state_gallery
)
```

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
