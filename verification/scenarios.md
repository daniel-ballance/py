# Manual checks

Things to try by hand after a change in each area. Most have automated coverage too, but these need someone to look at the result. Run the ones that match your change.

## Providers

- When real subscription credentials are signed in, run scripts/check.py --providers to exercise live model discovery, Code Mode, compaction, delegation, cancel that keeps the backend session, restart that resumes the saved Claude Code session, and web fetch.

## Compaction and recall

- Keep private and redacted tool output out of recall. Refuse deletion during a turn.
- Search inherited history and tool output over HTTP. Exclude later parent and sibling changes, isolate unrelated sessions and remove only the deleted fork's recall rows.
- Recover omitted facts from an earlier session checkpoint after a restart and fork. Check nested tool results, sibling isolation, deletion and compact and expanded recall cards on replay.
- Keep typing during a blocked summary, adopt once at cutover, recall the codename and replay original prompts after restart.
- After a background compaction cutover and speculative read_file, open /session at 60x18 and verify compaction cache-drop attribution, speculative read counts and a quiet footer.

## HTTP and ACP

- Replay HTTP recall results through ACP and verify live ACP conversation search, work log search and read updates include the matching snippets.
- Restart the Py ACP agent in T3 Code, call html_render from Code Mode and verify T3 shows the page inline under a t3-code.html_render row with its input and output. Reopen the thread and check the replay omits that input and output.
- Verify py --connect against a separate server workspace keeps ! shell output local, excludes !! output, attaches server @files, and persists only on the server.

## Pickers

- Check that /tree shows the latest prompt alongside the original and a stable key for repeated titles after resizing.
- Search /resume for a follow-up and check repeated titles have distinct keys at 60x18.
- With over ten sessions, search F1 for an older prompt and ID and verify the correct session opens.
- Open F1, verify Py commands are immediately discoverable, and search for a session by prompt or ID.
- Search /resume by first prompt at 60x18, verify run count and local time, then switch from a fork to its parent with Up and Enter in /tree.
- Launch py in a real terminal, open /model, /sessions, and /tree, verify filtering, selection, and Escape dismissal restore composer focus cleanly.
- Open /queue with queued follow-ups (and optional read-only steers), edit or remove individual items by stable ID under default and remapped keys, cancel with Escape without interrupting the active run, and stash stale revisions in the composer without duplicate sends during delivery races.

## Composer

- At 60x18 reveal the trailing blank line on Shift+Enter before typing, attach an image without expanding binary, and clear the draft with Ctrl+C.
- Keep search through terminal blur and update the count for a streamed reply without navigation.
- With search open, click the transcript, then PgUp and wait for a streamed reply: the view stays put. Blur the terminal, click back into the composer, and check the search box has closed.
- Paste a whole search query at once in a long resumed session with tool output and tables above the match: the first match is centred on screen every time, also on a second search after Esc.
- Search rendered text with Alt+S, wrap between hits and close back to the composer.
- Change editor, model, session, sort, select and tool bindings. Check /hotkeys, move to the line start, use picker shortcuts and expand tools with the new keys.
- Replay an attached @file after restarting both the connected client and server. Keep model context separate from the original user text in the TUI and ACP.
- Verify raw ESC+CR, CSI-u Alt+Enter, Ctrl+Q and plain Enter. Reject unknown actions, invalid chords and duplicate assignments.
- Queue a follow-up while steering in tmux. Require two successive corrections on one run and two later turns, then repeat with each queue set to all and remapped submit, follow-up and dequeue.
- Check /hotkeys, composer, pending strip and interrupt hints against the active bindings. Return an entire collapsed paste to the editor with the draft intact.
- Enter steers the next model request during a tool or text. Alt+Enter queues a separate turn. Esc restores both pending drafts.
- Check that a two-line indented !printf result preserves the first line indentation alongside the second.
- Drive / slash autocomplete, @file fuzzy attachment, !cmd, and !!cmd interactively in py and confirm clean transcript rendering and focus.
- In tmux --connect, open /queue during an active turn to edit one of two duplicate follow-ups with a leading slash and @alpha.txt attachment, cancel an edit with Escape, remove a third follow-up, and recover a delivery-race edit into the composer without duplicate send.
- Stage a one-prompt model and reasoning override with Use once in the picker, run a multi-step tool turn over HTTP/SSE, verify every request in the turn uses the override model, effort and window, and verify the next prompt reverts to the session default.

## Approvals

- Deny an edit and check the reason is visible before Ctrl+O, then decline a question and check the transcript shows Declined once.
- Trigger tool approval allow/deny, ask_user choices, workspace trust, and Escape cancellation of an active turn and verify composer unlocks cleanly.
- Approve an edit_file call in read-only permissions mode and confirm the dialog shows a coloured diff sized to its content, not raw JSON.

## Layout and transcript

- Append text to bullets, numbered items and quotes. Check their final rows match a full render without duplicates.
- Verify bracketed plan marks, inline feedback without toast overlays, chatgpt model notices, and Herdr state, model, local resume and pane release.
- Verify single-cell plan, model and running markers and hanging indents in /session at 60 columns.
- Open /session at 60x18 after compaction and speculative read_file to verify cache-drop attribution, speculative read counts, delegated separation and a quiet footer.
- After a priced turn the footer shows the session spend marked (sub); delegate a subagent and check `subagents ▸ N · ✓ N · $x` appears before the run state and its spend joins the total.
- Expand a 1,000-line shell result, verify its last line stays visible, and check interrupted calls are explicitly labelled.
- Verify a plan plugin can keep its compact expandable summary on a child card under the code heading.
- Verify slow child calls show individual durations and fast calls only show them after expansion.
- Steer mid-tool over HTTP, see the pending strip, verify delivery before the next response and restore an undelivered steer with Esc.
- In tmux, restart both Py and its server and verify the split cards, numbered diff, missing path and script output survive.
- After restart, compare each public child ID, call order, status, command output and edit hunk to its live group.
- Read a missing file inside run_code and verify the failed lookup has a cross both live and on replay.
- Return child tool results in a dictionary and print distinct script text. Require only the distinct text in Script output live and after restart.
- Print two indented lines and return an edit result from the same script. Check both lines retain the same indentation.
- Show a muted line numbers unavailable hint for older edit excerpts without an applied hunk.
- Edit a file inside run_code, check that the card shows coloured removed and added lines, and verify that the diff survives /resume.
- Inspect artifacts/live SVGs and tmux captures at 120x40 and 60x18 to verify streamed markdown, tool cards, status bar, and composer fit without clipping or overlap.
- Run /compact and verify the success notice when context changes without reducing the message count.
- Check a provider thinking heading for literal Markdown markers and verify Ctrl+T hides and restores its text.
- Resize to 60x18 and check the complete emblem, shortcuts, composer hint, thinking levels and scoped model choices.
- Launch py in a terminal narrower than 50 columns and confirm the startup emblem stays whole while the hints reflow beside or below it.
- Stream a long response, then confirm the idle footer appears and no responding indicator remains before further keyboard input.
- Resume a session of 100 or more turns and check the newest messages are on screen at the bottom first, the view stays there while older history fills in above, and the first prompt is reachable afterwards.
- Stream a table of 300 rows while typing in the composer and check the first words appear at once and every keystroke echoes without a visible stall.
- Ask for thirty numbers one per line and check each number is on its own line, and that scrolling up four rows and back down four rows clears the jump row.
- Launch fresh local py in a real PTY, type a draft before the first frame and verify every character reaches the composer, verify typed input survives Ctrl+L search while discovery completes, Escape, hydration and resizes, and verify early prompt submission runs once and missing sign-in exits cleanly.
- Hold an active writer on a shared session in another process, verify a second TUI client opens BusySessionModal without mounting a duplicate user card, restores the draft on Stay, forks the pinned settled checkpoint on Fork checkpoint and run, and supports Fork checkpoint and compact on busy /compact.

## CLI and delivery

- Run built-wheel py --version, py -p, and py -p --json outside the checkout and confirm fast cold start and zero unexpected .py/ side effects.
- Run py acp and py --acp without the ACP extra and verify the install hint goes to stderr while protocol stdout stays empty.
- Run py --telemetry --sessions from a wheel installed without the telemetry extra and verify Logfire is absent, the install hint goes to stderr, stdout stays empty and the exit code is 1.
- Run py acp --provider claude in T3 Code and verify the picker offers only Claude models with readable names, while py --provider claude without acp fails with a clean error.
- Run py --sessions in a project with a legacy .py/sessions.db and verify it is copied once under PY_HOME/sessions/ with one notice, leaving the legacy file unchanged.
- Start py acp --without-plugin subagents from T3 Code's launcher and verify sessions have no subagent tools while configured exclusions and a globally enabled permissions policy still apply, and that py --without-plugin subagents without acp fails with a clean error.

## Diff review

- Run py --connect with distinct client and server Git repos, open F1 Review captured diff after mutating disk, verify snapshot stability until r refresh, and ensure no client branch or file markers leak.
- Preserve an existing composer draft with @real.txt and an active selection across F1 Review unstaged diff, annotate an added line then an earlier removed line containing @trap.txt, verify deterministic old-before-new ordering and safe path code spans, and confirm real.txt attaches while trap.txt stays literal.
- Open /diff review during an active held turn, insert a review note without cancelling, submit it as a steer on the same run alongside an Alt+Enter follow-up on a new run, verify refresh stale/ambiguous/unavailable reconciliation and truncated hunk rejection, check 60x18 layout, and verify clean --resume replay.
