# Py (`py`)

![Py logo](assets/branding/py-python.svg)

A Textual TUI-based, AG-UI 1.0-powered Pydantic AI coding agent system inspired by Pi, implemented natively in Python 3.15 with strict `slop-guard` architectural discipline.

## Architecture

- [`src/py_agent/config`](src/py_agent/config) — Layered TOML config (`~/.py/config.toml` + `.py/config.toml`), `PySettings` (`PY_*` env vars), `McpServerConfig`, and plugin selection.
- [`src/py_agent/protocol`](src/py_agent/protocol) — Transport-agnostic `AgentRuntime` protocol and boundary models over AG-UI 1.0 (`ag_ui.core.BaseEvent`).
- [`src/py_agent/plugins`](src/py_agent/plugins) — `PyPlugin` contract, `PluginRegistry`, and built-in capabilities, providers and TUI extensions.
- [`src/py_agent/core/agent`](src/py_agent/core/agent) — Pydantic AI agent builder composing `LocalWorkspace`, `FileSystem`, `Shell`, `RepoContext`, `CodeMode` (with read-only speculative execution), `Caching`, `Thinking`, and `StepPersistence`.
- [`src/py_agent/core/session`](src/py_agent/core/session) — In-process `LocalRuntime` bridging `AGUIAdapter` (AG-UI 1.0 + usage) with SQLite `StepPersistence` history continuity and cancellation.
- [`src/py_agent/interfaces/acp`](src/py_agent/interfaces/acp) — Agent Client Protocol (ACP) over stdio, translating prompts, AG-UI events and persisted conversations for T3 Code and other ACP clients.
- [`src/py_agent/interfaces/cli`](src/py_agent/interfaces/cli) — Headless print (`-p`) and AG-UI JSONL (`--json`) runner.
- [`src/py_agent/interfaces/http`](src/py_agent/interfaces/http) — Starlette AG-UI 1.0 HTTP/SSE server (`--serve`) and `RemoteHttpRuntime` over `httpx2` (`--connect`).
- [`src/py_agent/interfaces/tui`](src/py_agent/interfaces/tui) — Textual 8 TUI (`PyApp`) with `MarkdownStream`, collapsible reasoning/tool cards, nested `CodeMode` activity, live context gauge, `/resume` hydration, `/fork`, interactive `/tree` branch modal, mid-run steering and follow-ups (`/queue`), `/compact`, `/skill:<name>`, Command Palette (`F1`), and plugin hooks.
- [`src/py_agent/bootstrap`](src/py_agent/bootstrap) — Composition root (`py` entrypoint) and `py.plugins` entry-point discovery.

## Usage

```bash
uv sync

# Launch the interactive Textual TUI (defaults to openai-codex:gpt-6.3-astra, low reasoning)
uv run py

# Headless print mode or AG-UI 1.0 JSONL event stream
uv run py -p "Summarize this repository"
uv run py -p "Summarize this repository" --json

# Serve Py over AG-UI 1.0 HTTP/SSE and connect the TUI or CLI remotely
uv run py --serve --host 127.0.0.1 --port 8765
uv run py --connect http://127.0.0.1:8765
uv run py --connect http://127.0.0.1:8765 -p "Summarize this repository"

# Inspect discovered skills, enabled plugins, or persisted sessions
uv run py --skills
uv run py --plugins
uv run py --sessions

# Opt-in Logfire / OpenTelemetry instrumentation (Logfire ships in the telemetry extra)
uv run --extra telemetry py --telemetry
```

## T3 Code and ACP

Run these commands in the Py checkout to install the ACP extra and print the executable path.

```bash
uv sync --locked --extra acp
printf '%s\n' "$PWD/.venv/bin/py"
```

In [T3 Code](https://t3.codes/docs/providers-acp), open **Settings → Providers → Add provider → Show more → Local ACP command**. Name it **Py**, enter the printed absolute path as the executable and add **one argument**, `acp`. Test the provider, then choose a Py model in a new thread. Keep the checkout and its virtual environment available to the machine running T3 Code.

Py uses its own provider credentials and configuration. For the default ChatGPT subscription, run `codex login` on that machine if you have not already signed in. To pin the initial model, add `--model` and the model spec as two more arguments. For a CLI smoke test, `uv run --locked --extra acp py acp` waits for ACP JSON-RPC on stdin.

To give each subscription its own T3 provider, add one Local ACP command per provider with the arguments `acp`, `--provider` and one of `chatgpt`, `claude`, `google-ai` or `x`, and name it after the provider. That instance lists only the provider's models, by name, for example **Claude Opus 5.5** for `claude:claude-opus-5-5`. It skips model discovery for the other subscriptions. It starts on your configured model if it belongs to the provider, otherwise on the first matching `scoped_models` entry, otherwise on the provider's first built-in model. `--model` must belong to the provider. Without `--provider`, names include the provider, as in **Google AI · Gemini 4 Carbon**. Sessions are shared, so every instance lists all of Py's saved sessions for the workspace.

**Py runs tools without approval by default.** Enable the [permissions plugin](#tool-permissions) with `py plugins enable permissions --global` to receive permission requests in T3. Set `mode = "read-only"` under `[plugins.permissions]` to ask before shell commands and writes. Enable `ask_user` for questions and `plan` for plan updates with the same plugin command. Restart the ACP agent after changing settings.

Each session uses the client's working directory and its Py history. Py honors saved [project trust](#project-trust) decisions without opening a terminal prompt. Add `--workspace` and an absolute directory to limit sessions to that root. Add `--without-plugin NAME`, repeated as needed, to leave plugins out of every ACP session without replacing `disabled_plugins`. A globally enabled permissions policy stays in effect. Only connect trusted clients. A client can supply session-specific stdio or HTTP MCP servers, including commands that run as your user. Disabling `mcp` explicitly or using `--no-plugins` disables these servers.

Py negotiates ACP v2 (draft `2.0.0-beta.4`) or v1. It accepts text, images, workspace file links and embedded text. One workspace per session is supported. New sessions can start with cached model choices while Py refreshes the list in the background. A refresh keeps your selection. With ACP v2, a prompt sent during a turn waits and runs next, and cancelling drops any that are waiting. Use `/compact` to summarize history or `/skill:<name>` to run a skill. T3 can cancel a turn, reopen saved sessions and, on v2, fork a session or remove it from Py’s session list. Deletion keeps the underlying SQLite records. Audio and additional working directories are unsupported.

Py makes most tool calls from a `run_code` script. T3 shows the script, with the output the model saw, and each call inside it as its own row. A live row carries the call's input and output, structured JSON as JSON, failures with their error and images up to 1 MB, four per call. Input and output over 12,000 characters are cut and marked. An MCP row is named after the tool that ran, such as `t3-code.html_render`. A server's generic `tool_call` dispatcher appears as the tool it names, with that tool's arguments. That lets T3 show `html_render` pages inline. Py sends no input or output for any call in a script that can reach a private or redacted tool.

Py does not save this live input and output. When T3 reopens a session, Py replays the script, its output and recall lookups, but not the other nested rows. `py -p --json` streams the same data as `py.code_mode_tool_io` activities.

### Following local `main` in T3 Code

**This is version selection at launch, not hot reload.** The direct `.venv/bin/py` setup above uses your checkout. To run only committed versions while developing Py, point T3’s Local ACP command at the absolute path of a separate launcher such as `~/.local/bin/py-t3-main`, with `acp` as its argument. This launcher is local to the machine, not installed by Py.

On each launch, `py-t3-main`:

1. Resolves `refs/heads/main` in the Py repository without fetching, switching branches or including uncommitted edits.
2. Creates or reuses a `git archive` snapshot in `~/.cache/py-t3-main/<commit>/` and runs `uv sync --locked --no-dev --extra acp --extra subscriptions --extra web` in that snapshot’s own environment.
3. For `acp` or `--acp` only, adds `self_reload` and `subagents` to the existing exclusions in `PY_DISABLED_PLUGINS`. T3 handles delegation, and Py’s interactive restart flow is TUI-only. This leaves both plugins available in the TUI when enabled globally.
4. Starts the snapshot’s `.venv/bin/py acp` in T3’s original working directory. Running processes keep their snapshots until they exit.

To use structured questions and checklists in both interfaces, run `py-t3-main plugins enable ask_user --global` and `py-t3-main plugins enable plan --global`. For a persistent checklist in T3 desktop or web, turn on **Settings → Appearance → Thread details → Agent tasks**.

After merging into local `main`, start a fresh ACP process to pick up the change. T3 can resume a saved conversation in that new process, so the same thread can span Py versions. A new message alone does not guarantee a new process. Refreshing the provider catalog can update picker labels without changing the running agent. Neither `/reload` nor the `self_reload` plugin is involved.

To check which commit is running on Linux, compare `git rev-parse refs/heads/main` in the Py checkout with the last directory name in `readlink /proc/<pid>/fd/9` (replace `<pid>` with the Py process ID). This launcher holds its snapshot lock on file descriptor 9.

## Which workspace does the TUI use?

With `--connect`, the runtime owns the agent's workspace. The client owns your terminal.

| Action | Where it runs | What reaches the model |
| --- | --- | --- |
| `@path` in a prompt | Runtime | Bounded text from the file when the turn starts |
| `Tab` in a prompt and `@` suggestions | Runtime | Only references you submit |
| `!command` | Client | Command and up to 4,000 characters of output in your next prompt after completion |
| `!!command` | Client | Nothing from the command |
| `Tab` in either shell mode | Client | Local path completion only |
| `/status`, `/diff` and the example `/notes` | Runtime | Nothing from the command |
| Clipboard, external editor and `/export` | Client | Only text you submit |

Py resolves explicit references within the runtime workspace. It considers up to 64 paths, reads up to 24,000 bytes per text file and includes up to 64,000 bytes of file content per turn. Missing files, binary files and paths outside the workspace stay as plain mentions. Py never substitutes a client file. Local shell output cannot trigger file expansion.

Client shell commands time out after 60 seconds. Press Escape while the agent is idle to cancel running client commands. Switching sessions or quitting cancels them and drops pending shell context. Commands you type directly run with your local permissions. The agent's tool policy applies to the agent's calls.

## Agent baseline

Run `uv run py --no-plugins` to skip built-ins, installed entry points and drop-ins for the process, including reloads. By default the model calls `run_code` to use the filesystem and shell. The shell runs with the user's permissions. Use trusted workspaces and plugins.

- The file tools accept any path on the host, as the shell already can. Relative paths resolve from the workspace. Tool permissions, rules and `protected_paths` govern writes outside the workspace as they do inside it, and those files carry no instruction authority. The file tools still refuse to write `.git`, `.env` files, keys and secrets at any depth; list other paths in `protected_paths` to require approval.
- Code Mode can start `read_file`, `list_files` and `grep` while arguments stream. The optional `eager` plugin can also execute writes and shell commands before generation finishes. Those effects can survive cancellation.
- Py stores shell job files and large tool results under `$PY_HOME/sessions/<workspace>/` (by default under `~/.py/sessions/`). When a `run_code` result exceeds 64,000 characters, the agent gets a preview and a path it can open with `read_file`. If that tool is disabled, the agent can use `read_tool_result` and `grep_tool_result`. Filesystem limits still apply.
- By default, Py does not cap model requests per turn. To set a ceiling, use a positive integer such as `request_limit = 100` at the top level of `config.toml` or set `PY_REQUEST_LIMIT=100` on the runtime host. A request can call several tools; the final answer also counts as a request.
- The baseline includes loop detection, stale-file reporting, cross-model history labels and a wrap-up reminder for usage limits. `/session` separates model tools, Code Mode tools, native tools and deferred capabilities.
- By default, above 70% estimated context use, Py tries clearing older tool results. Above 85%, Py tries provider-native compaction, a portable summary and a sliding window in order. Portable strategies protect at least 10% of the active model's context window as recent history, capped at 8,192 tokens, allowing whole tool call/result pairs to cross that floor across manual, automatic and background compaction. `/compact [focus]` runs that strategy on the idle conversation with the selected model, and focused `/compact <focus>` keeps the latest turn intact on shorter histories. Compaction runs inline. Py retains the source of native summaries in the session database so a different provider can resume a fork.
- Sessions and plans live outside the project, one folder per workspace, in `~/.py/sessions/<path>-<hash>/`. It holds `sessions.db`, `plans.db` and subagent transcripts, so `/resume` still lists only that workspace's sessions. `PY_HOME` moves the folder. `session_db` and `plan_db` in `config.toml`, or `PY_SESSION_DB` and `PY_PLAN_DB`, choose exact paths. The runtime host resolves them, so with `--connect` they stay on the server. If an older Py left `.py/sessions.db` or `.py/plans.db` in the workspace, Py copies each once with SQLite's backup, which is safe while an older Py still has it open. Py logs the new location and leaves the old file for you to delete.

## Model overrides

Use an exact model ID in `~/.py/config.toml` or a trusted project's `.py/config.toml`. Py merges fields for the same model, with project settings taking precedence. `chatgpt:` and `openai-codex:` identify the same subscription. Use only one spelling per file. A profile like `x@work:grok-4.7` has its own settings.

```toml
[model_overrides."chatgpt:gpt-6.3-astra"]
context_window = 200000
service_tier = "default"  # "fast" requests priority service

[model_overrides."claude:claude-opus-5-5"]
context_window = 150000
fast_mode = false
```

`context_window` is a positive token budget for the picker, context meter and compaction thresholds. It applies to the selected model, including model switches and subagents. Set it within the provider's supported window. Increasing the number cannot unlock a larger window. Keep using `model` and `scoped_models` to choose models.

Py reads the ChatGPT sign-in from `$CODEX_HOME/auth.json`, by default `~/.codex/auth.json`, like Codex. To send ChatGPT requests through a proxy or gateway, set `openai_codex_base_url` in `config.toml` or `PY_OPENAI_CODEX_BASE_URL` to its Codex backend URL, such as `https://gateway.example/backend-api/codex`. Use `https://`, or `http://` only for a loopback host such as `127.0.0.1`. Py then sends turns and model discovery there with your sign-in. Without a sign-in, choosing a ChatGPT model fails instead of bypassing the gateway. For a private certificate authority, point `SSL_CERT_FILE` at its bundle.

Speed settings are optional and independent of reasoning effort. [ChatGPT Fast](https://developers.openai.com/codex/speed) requests the Codex priority tier. [Claude Fast Mode](https://code.claude.com/docs/en/fast-mode) uses the Agent SDK's per-session settings. Availability and additional usage depend on the provider, account and model. Py leaves both unset by default. Unknown settings and options belonging to another provider fail validation.

### Selecting a model and speed

You can select a model and supported effort together, for example `/model chatgpt:gpt-6.3-astra:xhigh`. Open `/model` and highlight a model to see its supported effort levels, context budget and provider options. On models advertising Fast, press `Ctrl+F` to switch between standard and Fast, then `Enter` to apply. `Esc` discards the change. `Ctrl+S` saves the model ID only. The speed choice applies to the selected model for turns and manual compaction, including over `--connect`. Changing models or starting a new session restores the configured speed for that selection. Use the TOML settings above to make a speed preference permanent.

The footer shows the session's estimated spend at public API rates, like Pi: `$0.234`, marked `(sub)` when a subscription serves the model. It counts every response the session has made, including ones compaction has dropped, plus subagent work. With subagents, the footer also counts running, waiting and finished tasks. The footer marks a premium request with `Fast*`. The provider ultimately decides whether to serve it at that speed. Use `/session` to check the selection. Switching models immediately updates the context budget and clears the old usage estimate. Native tools and Code Mode routing reflect actual requests and appear after the selected model runs.

ChatGPT discovery distinguishes a model's default window from its maximum. Py uses the default unless you configure a budget. The picker offers reasoning levels Py can send. Catalog snapshots can be up to an hour old. Use `/reload` after changing accounts to refresh the server's catalog.

### Pasting images

Press **Ctrl+V** with an image on the system clipboard. Py inserts a marker such as `[image #1 PNG]`. Delete the marker to omit that image or press **Ctrl+C** to clear the draft. Py sends the image inline, including over `--connect`; it does not create a temporary file. Sent images can persist in session history. A busy session queues image prompts as follow-ups, since live steering is text-only.

Py recognizes PNG, JPEG, WebP and GIF up to 16 MiB each when the clipboard helper supplies image bytes (`wl-paste` on Wayland or `xclip` on X11). Large text pastes still collapse; press **Ctrl+V** again to expand one.

### Steering a running turn

Press **Enter** during a turn to guide the next model request. The current response and tool calls finish first, including an entire Code Mode script. Py shows the instruction above the editor until delivery, then places it in the transcript. Multiple instructions keep their order. A message that misses the end of a turn runs next.

Press **Alt+Enter** or **Ctrl+Q** to queue a follow-up after the turn. **Shift+Enter** or **Ctrl+J** inserts a newline. **Alt+Up** returns pending messages to the editor. **Esc** stops the turn and restores pending messages alongside your draft. Use `/queue` (or F1 -> Manage queued follow-ups) to inspect, edit in place, or remove individual queued follow-ups without touching your current draft, or `/queue clear` to withdraw everything.

By default Py delivers one steer per model request and one follow-up per new turn. Set either mode to `"all"` to send pending steers together or combine pending follow-ups into one prompt separated by blank lines. With `--connect`, set `steering_mode` on the server and `follow_up_mode` and keys on the client.

These are the default delivery modes and seven core shortcuts in `config.toml`. Put the two modes above any table headers. Under `[keybindings]`, quote the action names and include only the actions you want to change.

```toml
steering_mode = "one-at-a-time"
follow_up_mode = "one-at-a-time"

[keybindings]
"tui.input.submit" = "enter"
"tui.input.newLine" = ["shift+enter", "ctrl+j"]
"tui.input.tab" = "tab"
"app.message.followUp" = ["alt+enter", "ctrl+q"]
"app.message.dequeue" = "alt+up"
"app.interrupt" = "escape"
"app.editor.external" = "ctrl+g"
```

Stock Ghostty intercepts Pi’s Ctrl+Shift+F, Ctrl+Shift+Up/Down and Ctrl+Shift+O. Py keeps those shortcuts and lists alternatives first: **Alt+G** for search, **Alt+K** / **Alt+J** for the previous / next prompt and **Alt+I** for the previous `/tree` filter. If you already assign Alt+G, Alt+K, Alt+J or Alt+I to another action in the same context, your binding wins and that action keeps only Pi’s key. Two explicit assignments of one key still fail.

Press Alt+G to search the transcript, including expandable tool output. Enter and Shift+Enter cycle through matches. Esc returns to your draft.

Each entry replaces its defaults with a key or list of keys. Use `[]` to disable an optional action. Submit, interrupt, confirm and cancel each need a key. Py checks for conflicts within each context, so the same key can open the model picker and save a model there. See [all supported actions](src/py_agent/plugins/bundled_skills/py/references/configuration.md#composer-shortcuts) or use `/hotkeys` for your active shortcuts.

In `/resume`, **Ctrl+P** shows the shared runtime workspace once in the picker header. **Ctrl+Backspace** deletes an inactive session only when search is empty. To suspend Py in a job-control shell, set `"app.suspend" = "f8"` under `[keybindings]` and resume with `fg`. Suspend starts unbound because **Ctrl+Z** already undoes edits.

Py accepts CSI-u and the older Esc followed by carriage return for **Alt+Enter**. If a terminal strips Alt, use **Ctrl+Q**. A very fast Esc then Enter can send the same bytes as legacy Alt+Enter, even across separate terminal reads. Wait for the interrupt to register before pressing Enter. To queue unambiguously, use Ctrl+Q. For tmux 3.2 or later, enable `set -g extended-keys on` in `~/.tmux.conf`. On tmux 3.5 or later also add `set -g extended-keys-format csi-u`.

### Steering and resuming Claude and Gemini sessions

The `claude` and `google-ai` providers drive the agent CLI's own session. Steering or pressing `Esc` interrupts the turn in place. The next prompt continues the same session and reuses its prompt cache. Each turn sends only the messages the CLI has not seen.

Claude Code saves these sessions under `~/.claude/projects`, so they also appear in `claude --resume`. A new Py process, such as a T3 turn after the ACP agent exits, resumes the saved session at the last reply Py recorded. Py first checks that its own history still matches that reply. After an edit, rewind or missing transcript, Py replays a bounded summary of the history instead: up to about 100k tokens, with large tool results clipped and images described by type and size. Antigravity sessions do not survive a restart yet, so Gemini uses the same bounded replay there.

### Native capabilities under review

- **Daybreak.** Py shows whether the signed-in ChatGPT model catalog advertised Daybreak. This is informational. Py sends no access program and caches only the availability flag. The documented [Codex app-server selection](https://help.openai.com/en/articles/20001607-using-daybreak-in-codex-cli) belongs to a different transport from Py's Pydantic AI subscription adapter. [API access](https://developers.openai.com/api/docs/guides/daybreak) requires separate approval.
- **Claude Ultracode.** [Ultracode](https://code.claude.com/docs/en/workflows) can launch native workflows independently of reasoning effort. Py keeps `Workflow` disabled. The current Claude Agent SDK session bypasses permission prompts for its narrow tool list. Adding `Workflow` there would allow launches without Py approval. Support requires a per-launch permission decision, tracking native tasks and their usage separately from Harness children, and stopping those tasks on cancellation. The [Python SDK](https://platform.claude.com/docs/en/agent-sdk/python) exposes task IDs and `stop_task`. Terminal updates and notifications both need to be handled before teardown.

## Project trust

Py asks before loading a folder's `.py/config.toml`, Python plugins, YAML agents or skills in `.py/skills` and `.agents/skills`. A project can configure MCP servers and run Python on startup. Choose the folder, its parent and descendants, or just this session. You can also decline for this folder or just this session. Pressing Escape skips project resources for this session.

Without trust, Py keeps global settings, installed plugins, built-ins and user resources. Harness treats project `AGENTS.md` and `CLAUDE.md` as repository data. Those files and Py's session state alone never trigger a prompt. Trust controls startup resources. **Shell and file tools still run with your permissions.**

| Command | Effect |
| --- | --- |
| `py --trust` or `py --no-trust` | Override the local decision for this invocation, including reloads. |
| `py trust` | Save approval for the current folder and descendants. Use `-w PATH` to choose a folder. |
| `py trust --revoke` | Save a denial, even under a trusted parent. |
| `py trust --forget` | Remove this folder's decision and inherit again. |
| `py trust --list` | Show saved decisions. |
| `/trust` | Inspect local trust and update future launches. Restart Py to apply changes. |

The nearest saved folder in `~/.py/trust.json` wins after command-line overrides. Set `default_project_trust = "ask"` (default), `"always"` or `"never"` in the global `~/.py/config.toml` for folders with no decision. `PY_HOME` relocates both files. Print, JSON, listing and server modes never ask and skip undecided projects under `"ask"`. With `--connect`, the client and server each use their own local decision. Configure runtime trust on the server.

## Plugins

The default built-ins are `git`, `skills`, `chatgpt`, `claude`, `google-ai`, `x` and `recall`. The model picker labels the Codex subscription `chatgpt`. Both `chatgpt:` and `openai-codex:` select it. `openai:` uses the API. Pydantic AI can still resolve its own provider IDs when plugins are off.

```bash
uv run py plugins list
uv run py plugins enable plan
uv run py plugins enable web
```

Use `/plugins` to see active plugins, descriptions, origins and diagnostics. With `--connect`, the server and local client have separate lists. `/reload` reports additions, removals and changes to plugin metadata or drop-in entry files. If an import fails, the previous registry stays active.

`py plugins list` shows effective states and reports skipped project paths without reading untrusted settings. `py plugins list --trust` loads the project for this invocation, including Python code. Failed imports appear alongside healthy plugins and give the listing a nonzero exit status. Use `py --plugins` for active names only.

An explicit `enabled_plugins` list replaces the defaults. Existing configurations that set it to `["git"]` should add the plugins they want to keep. An empty list skips discovery. A project cannot disable globally enabled `permissions`. With discovery on, installed and global plugins load automatically unless disabled. Project drop-ins require folder trust.

| Opt-in built-in | Behavior |
| --- | --- |
| `permissions` | Checks individual tool calls and asks you to approve them in the TUI. |
| `ask_user` | Offers structured questions during interactive parent turns only. |
| `plan` | Harness Planning adds a live checklist, expandable change summaries and per-conversation tasks. |
| `web` | Prefers provider-native search and fetch independently. The `web` extra supplies local fallbacks inside Code Mode. |
| `mcp` | Discovers and runs in-process, stdio and HTTP tools inside Code Mode. |
| `subagents` | Delegates to a fresh Py context or a YAML specialist with separate, resumable history. |
| `self_reload` | Lets the agent request an interactive reload or restart. Manual `/reload` stays available. |
| `repair_tool_arguments` | Repairs malformed tool-call JSON, including the outer `run_code` arguments. Python errors inside the snippet still surface. |
| `eager` | Starts complete statements during streaming, including side effects. Requires unrestricted access. |
| `background_compaction` | Prepares a summary during a run or between turns so a later request can use it immediately. |

Package drop-ins may include `skills/` and `agents/` beside `__init__.py`. See the [plugin authoring guide](src/py_agent/plugins/bundled_skills/py/references/plugins.md) for provider, panel and TUI hooks.

### Git in the TUI

The default `git` plugin shows the branch or detached commit in the footer. With `--connect`, the server's plugin settings and checkout control both the badge and the commands. Git adds no agent tools. Command output stays out of model history.

| Command | What you see |
| --- | --- |
| `/status` | Short branch and working tree status, including untracked files. |
| `/diff` or `/diff stat` | Unstaged changes against the index, initially summarized by file. |
| `/diff staged` | Staged changes for the next commit. |
| `/diff full` or `/diff staged full` | The corresponding patch, already expanded. |
| `/diff review` or `/diff staged review` | Open the interactive diff review modal to annotate lines or hunks into the composer. |

Click a summary to toggle the patch captured with it. `Ctrl+O` expands or collapses all tool and diff cards. Press `F1` to review a captured diff card or a live unstaged or staged diff, then press `Esc` to insert the saved notes into the composer without sending. Run the command again for fresh changes. Py marks output truncated at 128 KiB or 2,000 lines.

### Installable plugins

The [project info example](examples/py-project-info) is an independent Python package. From this checkout, try it in Py's virtual environment with `uv` available on your path.

```bash
uv run py install ./examples/py-project-info
uv run py list
uv run py plugins list
uv run py
```

Run `/project-info` for the workspace's Python metadata. The package also supplies the deferred `project_info` Code Mode capability, the `project-brief` skill and the read-only `packaging-reviewer` agent.

- `py list` reads installed distribution names, versions and entry points without importing plugin code. `py plugins list` shows which plugins will run in this workspace.
- `py plugins disable project_info --global` turns off the plugin across workspaces. Use `enable` to restore it. Omit `--global` for a project setting that applies when the project is trusted.
- `py update py-project-info --from ./examples/py-project-info` rebuilds the local package. For an index installation, use `py update DISTRIBUTION`.
- `py remove py-project-info` uninstalls the distribution and leaves your settings intact.

Only install trusted packages. Installation can run build code and installed entry points load even in untrusted projects. Package changes use `uv pip` against the interpreter running Py. They affect every workspace using that environment and leave dependency manifests and lockfiles untouched. An exact `uv sync` can remove manually installed packages. Restart running sessions after replacing package code.

### Tool permissions

Py runs tools without approval by default. Enable `permissions` on the runtime host with `uv run py plugins enable permissions --global`, then run `/reload` or restart. Use `/permissions` to inspect the effective policy. Omit `--global` to enable it for a single trusted project.

| Mode | Harness behavior before explicit rules |
| --- | --- |
| `auto` (plugin default) | Allow ordinary writes. Ask about commands such as `git push`, `rm -rf`, installs and network clients. |
| `read-only` | Ask before shell commands and file writes. A YAML profile with `metadata.read_only: true` removes those tools entirely. |
| `full` | Skip mode prompts. Explicit rules and `max_mode` still apply. |

Each tool inside `run_code` is checked individually. The local and connected TUIs show the agent, tool, arguments and reason. Esc or the initial Enter denies the request. Choose **Allow once**, remember the same tool and command or path for this conversation when offered, or Tab to deny with feedback. Protected or managed requests require a fresh approval. Reloading or closing the runtime clears remembered decisions. This works independently of `ask_user`.

Foreground children send their own requests to the parent TUI. Headless runs and background children deny any call that still needs approval. The `eager` plugin only runs with unrestricted access. See `/session` for the reason when suppressed. Speculation skips reads covered by ask or deny rules.

For example, in `~/.py/config.toml` after enabling the plugin:

```toml
[plugins.permissions]
mode = "auto"
protected_paths = [".py/config.toml", ".env*"]
protected_commands = ["py plugins disable"]

[[plugins.permissions.rules]]
verdict = "deny"
command = "git push --force"

[[plugins.permissions.rules]]
verdict = "allow"
tools = ["mcp_call"]
args = { server = "docs", tool = "lookup" }
```

`deny` takes precedence over `ask`, then `allow`. In `auto` and `read-only`, MCP discovery is available and calls prompt by default. An exact server and tool pair can exempt a call. See [permission settings](src/py_agent/plugins/bundled_skills/py/references/configuration.md#tool-permissions) for managed rules and command patterns.

Global activation survives project plugin lists and reloads. Projects can add restrictions. An explicit `--no-plugins` launch skips the policy along with all other plugins. These checks govern Py tool calls. Trusted plugins run Python directly, MCP discovery can start configured processes, and shell command checks are heuristic. Use an OS sandbox for isolation.

### Interactive questions

Run `uv run py plugins enable ask_user` and use `/reload` or restart Py. For `--connect`, enable it on the runtime host. Harness exposes `ask_user_question` directly to the parent outside Code Mode. Each call can ask one to ten questions with two to six choices each. Children use `ask_parent` so the parent can decide when to involve you.

- Use the arrow keys to navigate. Press Space to toggle multiple selections and Enter to submit.
- Press Tab to type your own answer instead. Press Esc to decline the entire batch and let the turn continue.
- Answers are saved with the conversation. Avoid entering secrets.

Print mode (`-p`, including `--json`) and other headless runs omit the tool and its instructions. HTTP requests are headless by default. The connected TUI opts in per turn.

### Subagents

Run `uv run py plugins enable subagents` and restart Py or use `/reload`. No YAML profiles are required. Py loads Harness delegation and task controls on demand outside Code Mode. The parent can run up to four children concurrently, steer them, answer questions and resume a finished task by ID. Children share the workspace and usage budget. Only the parent can delegate.

Each child starts with a self-contained task and gets its own history. A `self` child uses Py's bound tools and Code Mode. A YAML specialist uses its own tools and can specify a model and effort. The parent receives results and questions. Child transcripts stay in separate Harness task files alongside the session database, by default under `sessions.db.subagents/` in the workspace's session folder.

- `/subagents` lists tasks for this conversation. Active tasks also appear above the composer.
- `/subagents <id>` opens that child's history in a separate view. Press Esc to return.
- `/subagents cancel <id>` stops a running task. A unique ID prefix works for either command.

Background tasks can continue between turns while the runtime stays open. Reports that arrive while the parent is idle reach its next turn. Reloading or closing the runtime stops outstanding work. Saved histories remain available for explicit follow-ups. A fork starts with its own task list.

#### Model choices

New `self` tasks inherit the parent's active model and reasoning effort by default. To offer alternatives, name each allowed pair in the plugin configuration. The parent sees the option name, model, effort and optional description. Each selection fixes both model and effort. The example requires the Claude provider and the `claude` extra.

```toml
[plugins.subagents]
max_running_tasks = 4

[plugins.subagents.models."big brain"]
model = "claude:claude-fable-5-2"
reasoning_effort = "low"
description = "Difficult reviews"
```

With this menu, selecting `big brain` always requests Low. If the parent itself is using Fable at another effort, a fresh `self` task can still inherit that pair. A resumed task reuses its previous menu key unless another key is selected. The TUI's `scoped_models` list is independent.

### Web search and fetch

Enable the plugin with `uv run py plugins enable web`. Start Py with `uv run --extra web py` to make both local tools available. For HTTP sessions, install the extra on the runtime host.

Each request uses the selected model's native tools where supported. For example, a model with native search alone can use `await web_fetch(url=...)` inside `run_code`. With neither native tool, one script can call `await web_search(query=...)`, follow a result's `href` with `web_fetch`, and return just the relevant text. Provider-hosted tools execute outside Code Mode.

These are the defaults once `web` is enabled.

```toml
[plugins.web]
native = true
local = true
search = true
fetch = true
# allowed_domains = ["docs.example.org"]
```

Set `local = false` for native only, or `native = false` for Code Mode only. Local queries go to DuckDuckGo and local fetches run on the runtime host. Without the extra, Py keeps available native tools and reports missing local dependencies in `/session`. Local-only mode requires the dependencies for the operations you enable.

Use either `allowed_domains` or `blocked_domains` with a nonempty list of domains. Local fetch applies these filters. Local search cannot enforce them, so filtered search requires compatible native search. For filtered local-only fetch, set `search = false`. Check `/session` after a turn for the selected tools and any restrictions.

Click a native web call to expand its arguments and result. Click **Sources** below an answer to see the web citations the provider supplied. Local tool activity appears inside the Code Mode card.

### MCP

Run `uv run py plugins enable mcp` and start Py with `uv run --extra mcp py`. For `--connect`, install the extra and configure MCP on the runtime host. Only enable servers you trust. A global search can start every configured command with your permissions.

```toml
[mcp_servers.docs]
url = "https://docs.example.com/mcp"
description = "Product documentation"
allowed_tools = ["search_docs", "read_page"]

[mcp_servers.notes]
command = "python"
args = ["notes_server.py"]
description = "Workspace notes"

[mcp_servers.workbench]
description = "In-process tools supplied by a plugin"
```

Use `headers` with HTTP and `env` with stdio. Commands run in the workspace. An entry with neither `url` nor `command` selects a [plugin factory of the same name](src/py_agent/plugins/bundled_skills/py/references/plugins.md#in-process-mcp-servers). Omit `allowed_tools` to permit all model-visible tools or set it to an explicit list of server tool names. When upgrading an older configuration, remove `native`, `local`, `defer_loading` and `tool_prefix` from MCP entries.

The model sees four helpers inside `run_code`. It can inspect the servers, find a tool, check its schema and use its result in one snippet.

```python
servers = await mcp_servers(query="documentation")
hits = await mcp_search(server=servers[0]["server"], query="search")
tool = hits["tools"][0]
schema = await mcp_describe(server=tool["server"], tool=tool["tool"])
if "query" in schema["input_schema"]["properties"]:
    print(await mcp_call(server=tool["server"], tool=tool["tool"], arguments={"query": "setup"}))
```

`mcp_servers` reads configuration without connecting. Omit `server` in `mcp_search` to search every server, up to five at once with a ten-second discovery timeout per server. Check `errors` for partial failures. Both searches return up to 20 entries per page. Pass `offset=20` for the second page.

Py opens connections on demand and shares Pydantic AI's in-memory tool lists across conversations. Server change notifications invalidate cached lists. Use `/mcp` for status, `/mcp <server>` for schemas or `/mcp refresh [server]` to reconnect and rediscover. Reloading or quitting closes the connections. Harness can retain nested results as conversation metadata. Py never builds a separate on-disk tool catalog.

### Herdr

Run `py plugins enable herdr --global` on the TUI machine and start Py inside a Herdr pane. The plugin reports idle, working and blocked states, shows the active model, and releases the pane on exit. It does nothing outside Herdr. Local sessions advertise a resume command with the session ID, workspace, session model, reasoning effort and any selected agent. Connected sessions omit resume details. The plugin never sends prompts, replies or tool arguments.

### Planning

Run `uv run py plugins enable plan` and start Py or use `/reload`. The agent gets Harness Planning's six standard tools inside Code Mode. Subtasks and dependencies stay off.

The TUI shows up to ten tasks above the composer in plan order. The panel uses `[>]` for active work, `[ ]` for pending and `[!]` for blocked steps. Both `[X]` completed and `[-]` cancelled steps count toward progress. The panel disappears when everything is resolved. Use `/plan` for the full list in order or `/plan clear` to clear this conversation's plan.

Click a plan change in the transcript to see the checklist as it was then. Code that also runs other tools or prints output keeps its normal tool card. Plans persist in SQLite and work with both local and HTTP sessions. `/fork` copies the current plan. A fork from a specific checkpoint copies the plan recorded there, so older checkpoints saved before plan tracking start with an empty list. Branches update independently.

When compaction removes the current plan, Py includes Harness's plan reminder in the first request after compaction. This also works with the optional `background_compaction` plugin.

### Finding earlier details

The default `recall` plugin lets the model search the current conversation for details left out of a summary. It can also search and read earlier public tool results, including calls inside `run_code` whose output the script never printed. Py records public results from the first turn and loads the search tools when the model needs them. Press `Ctrl+O` to see the matching excerpts. If the answer seems incomplete, ask Py to search the session for a distinctive word.

Py indexes saved messages on demand and stores successful public tool results in the same SQLite session database. Those results can contain file contents and command output. A fork inherits messages and logged results up to its checkpoint. Later changes on other branches stay separate. Deleting a session removes its search index and tool log. Py retains the underlying session snapshots.

For `--connect` and ACP, recall runs on the agent host. If you use an explicit `enabled_plugins` list, add `recall` there or run `py plugins enable recall`. Use `py plugins disable recall` to stop collecting new results and offering the search tools.

### Background compaction

Run `uv run py plugins enable background_compaction` to opt in. At 75% estimated window use Py tries to clear older tool results. At 80% it can prepare one summary per conversation, starting with native compaction and falling back to a portable summary. The worker keeps its result in memory. At 90% the foreground request can adopt it if the serving model and the summarized messages still match. Py keeps all newer messages and saves the source of an adopted native summary for provider switches.

A slow, stale or failed preparation falls back to the usual inline strategy without waiting for the worker. `/compact [focus]` discards pending work and runs the selected strategy immediately. A successful cutover shows a single dim notice per turn. Py stores each replaced prefix in the local session database so replay and exports retain the original transcript. Portable summaries and sliding-window fallbacks both share the active model's recent-context token floor (10% of the window, capped at 8,192 tokens) and retain short excerpts of the opening request and up to three recent mid-turn instructions (160 characters each). If the retained history is already above the preparation threshold, Py can start the next summary as soon as the turn ends. Background requests can consume tokens even if discarded. `/session` shows their state and reported usage separately for the current runtime.

To try later thresholds, set these whole percentages in `.py/config.toml` after enabling the plugin. Keep them strictly increasing between 0 and 100. A 95% cutover leaves half the default headroom for the next tool result or an underestimate.

```toml
[plugins.background_compaction]
clear_at = 80
prepare_at = 85
compact_at = 95
```

## Verification

Run from the repository root. Py uses a pinned Slop Guard revision in an isolated environment. It reads Git objects from `~/Code/slop-guard` or the repository specified by `SLOP_GUARD_FROM`. If the default clone is missing, Py fetches the pinned revision into a temporary directory. Uncommitted scanner edits have no effect.

| Command | What runs |
| --- | --- |
| `uv run --locked python scripts/check.py --tier 1` | Autofix, static checks, focused tests and the protected change plan |
| `uv run --locked python scripts/check.py --tier 2` | Strict static checks, drift check, full pytest suite, coverage, installed-wheel live flows, model replay and any additional checks selected by the reviewed policy |
| `uv run --locked python scripts/check.py --tier 3` | All verification areas, targeted mutation testing and the formal suite |
| `uv run --locked python scripts/check.py --live` | Installed-wheel CLI, real TCP with separate workspaces and a SQLite restart, tmux PTY, SVG captures and Tachyon |
| `uv run --locked python scripts/check.py --providers` | Opt-in subscription checks for all signed-in providers. Consumes quota and may incur charges |
| `uv run --locked python scripts/check.py --mutation` | Mutate lifecycle, permission, workspace, compaction and configuration decisions |
| `uv run --locked --group formal python scripts/check.py --formal` | Regenerate and compare the TLC graph, replay model transitions, run Z3 and CrossHair |

Limit live checks with `--providers chatgpt claude` or pin a discovered model with `--providers x:grok-4.7`. Each provider gets a disposable workspace, synthetic history, read-only file access and a fresh database. The checks use live discovery, select reasoning effort, stream a Code Mode read, compact and resume after restart, delegate to a named model, cancel and reuse a thread, and fetch `https://example.com/`. They ignore Py config files, user agents and premium speed options. No verification tier invokes this suite.

The default base is local `main`. Set `SLOP_GUARD_BASE` to the target ref or SHA when working against another branch. CI uses the PR base or the previous push SHA and replays receipts in a separate clean checkout.

### Verifying a change

The working tree supplies the requirements, and the merge base determines the diff, so a new area, test or live check applies in the same change. Any weakening relative to the base, such as a lower test floor or a removed required test, prints as a `Policy weakened` notice for the pull request.

```bash
uv run --locked python scripts/guard.py plan --base main
uv run --locked python scripts/guard.py verify --base main
uv run --locked python scripts/guard.py evidence --base main --json
```

Use the same base and optional `--full` flag throughout. The receipt lives in Git's private directory by default. Changing the candidate invalidates it. The evidence command checks the receipt without running the project. Keep receipts private because they contain raw test reports. Owners review guardrail, verification and CI changes at merge time through `.github/CODEOWNERS`. Review untracked files too.

The suite requires at least 371 passing cases, zero skips and 85% aggregate coverage. The reviewed policy also requires named tests and live checks by area. Slop Guard checks LCOV execution counts on changed production lines. Mutation testing includes every mutant selected by the function patterns in `scripts/mutate.py`, requires at least 90% killed and rejects untested, timed-out or unknown outcomes.

For a regression, use an unparameterized test with a unique name and a specific assertion message. The following command runs the current test against a temporary checkout of the old implementation and checks it against the candidate. It rejects unrelated failures. A reviewed area's `regressions` table can request the same evidence for a planned change. Retire that requirement once the base contains the fix.

```bash
uv run --locked python scripts/regression.py --base 1e2d071 --case test_same_session_preserves_usage 'same-session resume lost usage'
```

### Updating the lifecycle model

The checked-in graph covers two sessions, up to three completed turns and token deltas of zero or ten. Replay compares observable Python state after every reachable move, explores independent command sequences and requires three deliberately faulty implementations to be detected. This is bounded evidence. The formal suite additionally regenerates the graph with pinned TLC and checks the token and preview formulas.

After an intentional model change, run `uv run --locked python -m verification.conformance --export-graph` and review the graph and transition inventory. Reconcile the expected transition digest and negative fixtures in `verification/manifest.json` if the behavior changed. Refresh file digests with `uv run --locked python verification/check_sync.py --update`, then run the formal suite.
