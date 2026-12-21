# Py Configuration Reference

Py merges configuration from lowest to highest precedence:

1. Built-in `PySettings` defaults
2. Global `~/.py/config.toml` (override root via `PY_HOME`; legacy `~/.config/py/config.toml` is read if `~/.py/config.toml` does not exist)
3. Trusted project `<workspace>/.py/config.toml`
4. Environment variables prefixed with `PY_` (for example `PY_MODEL`, `PY_REASONING_EFFORT`, `PY_THEME`)
5. Explicit CLI flags (`-m/--model`, `--reasoning`, `-w/--workspace`, `--agent`)

Nested `[plugins.<name>]` and `[mcp_servers.<name>]` tables merge by name. When a project specifies an MCP `url`, `command`, `args` or `env`, supply the complete connection settings together. Only `description` and `allowed_tools` carry over from that global entry.

## Project trust

Py chooses the workspace from `-w`, `PY_WORKSPACE`, global configuration or the current directory before reading project TOML. A project cannot change its own trust or select a different workspace. Py checks the following in order.

1. `--trust` or `--no-trust` for this invocation.
2. The nearest folder decision in `$PY_HOME/trust.json` (default `~/.py/trust.json`). Approvals and denials cover descendants.
3. The global `default_project_trust` setting. With `"ask"`, only interactive launches with project settings, plugins, skills or YAML agents prompt. Headless, listing and server commands skip undecided projects.

Use `py trust` to approve a folder, `py trust --revoke` to deny it or `py trust --forget` to inherit again. Each accepts `-w PATH`. Use `py trust --list` to inspect saved choices. The TUI's `/trust` shows the current and saved decisions. Restart manually to apply a change. Reloads and agent-requested restarts keep the original decision. With `--connect`, client trust controls local resources only. The server resolves its own trust.

Declining skips project TOML (including MCP), drop-in plugins, YAML agents and both project skill roots. Harness treats project `AGENTS.md` and `CLAUDE.md` as repository data. User instructions remain authoritative. Trust does not restrict shell, file or Code Mode access.

## `config.toml` Keys

| Key | Type | Default | Description |
|---|---|---|---|
| `default_project_trust` | `str` | `"ask"` | Global only. Choose `"ask"`, `"always"` or `"never"` for undecided folders. |
| `model` | `str` | `"openai-codex:gpt-6.3-astra"` | Default `<provider>:<model>` spec |
| `model_overrides` | table | `{}` | Per-model context budget and subscription speed options. See [Model overrides](providers-and-tui.md#model-overrides). |
| `reasoning_effort` | `str \| bool` | `"low"` | `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`, `"minimal"`, or `false` |
| `steering_mode` | `str` | `"one-at-a-time"` | One pending steer per model request. Use `"all"` to deliver pending steers together. Set on the runtime host. |
| `follow_up_mode` | `str` | `"one-at-a-time"` | One new turn per follow-up. Use `"all"` to join queued prompts with blank lines in a single turn. Set on the TUI client. |
| `request_limit` | `int` | unset | Optional positive limit on model requests per turn, including the final answer. Omit for no cap. |
| `hide_thinking` | `bool` | `false` | Collapse thinking blocks to a 1-line label by default (`Ctrl+T` / `/thinking hide\|show`) |
| `fold_shell_into_code_mode` | `bool` | `true` | Fold `shell` into `run_code` via `FOLD_INTO_CODE_MODE`; set `false` to keep `shell` native |
| `scoped_models` | `list[str]` | `[]` | Ordered model specs or globs (e.g. `"claude:*"`) cycled via `Ctrl+P` / `Alt+P` |
| `theme` | `str` | `"tokyo-night"` | Active Textual theme name |
| `enabled_plugins` | `list[str]` | `["git", "skills", "chatgpt", "claude", "google-ai", "x"]` | Replaces the default built-in list. An empty list skips all discovery. |
| `no_plugins` | `bool` | `false` | Skip built-ins, entry points and drop-ins. The CLI flag `--no-plugins` persists across reloads. |
| `speculative_tools` | `list[str]` | `["read_file", "list_files", "grep"]` | Subset of these read-only tools that can start during streaming |
| `disabled_plugins` | `list[str]` | `[]` | Plugin names explicitly disabled (applies to built-in, drop-in, and entry-point plugins). `py acp --without-plugin NAME` adds a name for that ACP process without replacing this list. |
| `plugins.<name>` | `table` | `{}` | Arbitrary per-plugin configuration exposed as `ctx.config` |
| `mcp_servers.<name>` | `table` | `{}` | MCP server definitions (`url`, `headers`, `command`, `args`, `env`, `description`, `allowed_tools`) |
| `skill_dirs` | `list[str]` | `[]` | Extra skill directories prepended ahead of default search paths |
| `agent_dirs` | `list[str]` | `[]` | Extra YAML agent directories prepended ahead of default search paths |
| `enable_subagents` | `bool` | `true` | Allow the opt-in `subagents` plugin to delegate to `self` and YAML agents |
| `telemetry_enabled` | `bool` | `false` | Opt-in Logfire / OpenTelemetry instrumentation |
| `logfire_service_name` | `str` | `"py"` | Service name reported to Logfire when telemetry is enabled |
| `claude_cli_path` | `str \| null` | `null` | Optional explicit path to the `claude` CLI binary |
| `google_ai_cli_path` | `str \| null` | `null` | Optional explicit path to the `agy` CLI binary |
| `openai_codex_base_url` | `str \| null` | `null` | Codex backend URL for a ChatGPT proxy or gateway, e.g. `https://gateway.example/backend-api/codex`. `https://`, or `http://` only on a loopback host. Env: `PY_OPENAI_CODEX_BASE_URL`. |
| `session_db` | `path \| null` | `null` | Exact session database path. Default: `$PY_HOME/sessions/<path>-<hash>/sessions.db`. Env: `PY_SESSION_DB`. |
| `plan_db` | `path \| null` | `null` | Exact plan database path. Default: `plans.db` beside the default session database. Env: `PY_PLAN_DB`. |

Sessions and plans stay outside the project in one folder per workspace, so `/resume` lists only that workspace's sessions. The runtime host resolves the folder, so `--connect` clients keep none. When an older Py left `<workspace>/.py/sessions.db` or `plans.db`, Py copies each once with SQLite's backup, logs the new location and leaves the old file in place.

Py reads the ChatGPT sign-in from `$CODEX_HOME/auth.json`, by default `~/.codex/auth.json`. With `openai_codex_base_url` set, turns and model discovery go to that URL with the sign-in, and a ChatGPT model without a sign-in fails instead of bypassing it. `SSL_CERT_FILE` names a private certificate bundle.

## Composer shortcuts

In `config.toml` put the mode settings above any tables. Add a client-side `[keybindings]` table to change individual shortcuts. For example, to keep Enter for steering and use F3 or Ctrl+Q for a follow-up, set

```toml
[keybindings]
"app.message.followUp" = ["f3", "ctrl+q"]
"app.message.dequeue" = "f4"
```

Quote the dotted action name. Each value replaces the action’s default keys. A trusted project can override individual actions. Use a single key, a list or `[]` to disable an optional action. Keep at least one key each for `tui.input.submit`, `app.interrupt`, `tui.select.confirm` and `tui.select.cancel`. Py rejects unknown names, invalid keys and conflicting assignments. Reuse a key in separate contexts, for example F6 to open a model picker and F6 to save a model there. Check `/hotkeys` after `/reload`.

Ctrl+] and Ctrl+Alt+] jump forward or backward to the next character you type. Bind `"tui.editor.yank" = "f9"` to restore the last word or line deletion (unbound because Ctrl+Y is redo). Consecutive deletions accumulate. Each composer keeps up to 32 entries and 1 MiB of UTF-8 text, retaining the newest entry intact even if it alone exceeds that limit. Press Alt+Y immediately after yanking to cycle older entries.

Py uses the following Pi action names. The editor, transcript and app shortcuts apply when composing. Selection keys work in menus and pickers. The session list, scoped models and thinking pickers have their own shortcuts.

| Group | Configurable actions |
| --- | --- |
| `app` | `app.interrupt`, `app.clear`, `app.exit`, `app.suspend` |
| `app.clipboard` | `app.clipboard.pasteImage` |
| `app.editor` | `app.editor.external` |
| `app.message` | `app.message.followUp`, `app.message.dequeue`, `app.message.clearOnce`, `app.message.copy` |
| `app.model` | `app.model.select`, `app.model.cycleForward`, `app.model.cycleBackward` |
| `app.models` | `app.models.save`, `app.models.useOnce`, `app.models.enableAll`, `app.models.clearAll`, `app.models.toggleProvider`, `app.models.reorderUp`, `app.models.reorderDown` |
| `app.session` | `app.session.new`, `app.session.tree`, `app.session.fork`, `app.session.resume`, `app.session.toggleSort`, `app.session.toggleNamedFilter`, `app.session.rename`, `app.session.delete`, `app.session.togglePath`, `app.session.deleteNoninvasive` |
| `app.thinking` | `app.thinking.cycle`, `app.thinking.toggle`, `app.thinking.save`, `app.thinking.useOnce` |
| `app.tools` | `app.tools.expand` |
| Transcript search | `tui.altScreen.search` (Alt+G / Ctrl+Shift+F), `tui.altScreen.searchNext` (Enter / Ctrl+G), `tui.altScreen.searchPrevious` (Shift+Enter / Ctrl+Shift+G), `tui.altScreen.searchClose` (Esc, required). Navigation and close apply only during search. |
| `app.tree` | `app.tree.foldOrUp`, `app.tree.unfoldOrDown`, `app.tree.editLabel`, `app.tree.toggleLabelTimestamp`, `app.tree.filter.default`, `app.tree.filter.noTools`, `app.tree.filter.userOnly`, `app.tree.filter.labeledOnly`, `app.tree.filter.all`, `app.tree.filter.cycleForward`, `app.tree.filter.cycleBackward` (Alt+I / Ctrl+Shift+O) |
| `tui.altScreen` | `tui.altScreen.pageUp`, `tui.altScreen.pageDown`, `tui.altScreen.top`, `tui.altScreen.bottom`, `tui.altScreen.lineUp`, `tui.altScreen.lineDown` |
| `tui.altScreen` navigation | `tui.altScreen.halfPageUp`, `tui.altScreen.halfPageDown` (unbound), `tui.altScreen.previousPrompt` (Alt+K / Ctrl+Shift+Up), `tui.altScreen.nextPrompt` (Alt+J / Ctrl+Shift+Down) |
| `tui.editor` | `tui.editor.cursorUp`, `tui.editor.cursorDown`, `tui.editor.historyPrevious`, `tui.editor.historyNext`, `tui.editor.cursorLeft`, `tui.editor.cursorRight`, `tui.editor.cursorWordLeft`, `tui.editor.cursorWordRight`, `tui.editor.cursorLineStart`, `tui.editor.cursorLineEnd`, `tui.editor.pageUp`, `tui.editor.pageDown`, `tui.editor.deleteCharBackward`, `tui.editor.deleteCharForward`, `tui.editor.deleteWordBackward`, `tui.editor.deleteWordForward`, `tui.editor.deleteToLineStart`, `tui.editor.deleteToLineEnd`, `tui.editor.undo`, `tui.editor.jumpForward`, `tui.editor.jumpBackward`, `tui.editor.yank`, `tui.editor.yankPop` |
| `tui.input` | `tui.input.submit`, `tui.input.newLine`, `tui.input.tab`, `tui.input.copy` |
| `tui.select` | `tui.select.up`, `tui.select.down`, `tui.select.pageUp`, `tui.select.pageDown`, `tui.select.confirm`, `tui.select.cancel` |

`/tree` shows sessions, not entries. `default`, `noTools` and `all` show the same rows because there are no tool-result rows. `userOnly` requires a stored prompt; `labeledOnly` requires a session name. Shift+L renames a session and Shift+T shows the last run time on named sessions, not a label edit time. Ctrl+O cycles distinct sets of sessions, skipping duplicate views in either direction. Ctrl+T and Ctrl+A still select `noTools` and `all` directly and explain that they match the default. Ctrl+Left/Right or Alt+Left/Right fold or unfold branches and jump between branch segments.

The Alt+G, Alt+K, Alt+J and Alt+I fallbacks yield to your own bindings: if you assign one of those chords to another action in the same context, the fallback action keeps only its Pi key. Two explicit assignments of one key in a context are still rejected.

The history, editor paging, transcript line scrolling and direct tree, fork and resume actions start unbound. Up and Down still browse history at the draft boundaries. Ctrl+C copies a selection or clears the editor. Ctrl+D deletes forward or quits from an empty editor. Py supports the text part of `app.clipboard.pasteImage`. Ctrl+X cuts selected text and otherwise copies the last reply by default.

## Opt-in built-ins

Add `ask_user` for structured questions during interactive TUI turns. Headless requests never load this capability. Add `plan` for the conversation's to-do panel, `subagents` for [managed delegation](agents-and-skills.md#how-delegation-works), `mcp` for configured servers and `self_reload` for agent-requested interactive reloads. Existing explicit lists must include each desired built-in.

`repair_tool_arguments` repairs invalid JSON at the tool boundary. It leaves the Python inside `run_code` alone. `eager` executes complete statements while the model streams them. This can perform irreversible actions even if generation is interrupted. It requires unrestricted access. Check `/session` to see why Py suppressed it.

Enable `background_compaction` to prepare a summary during a run or between turns. Set `clear_at`, `prepare_at` and `compact_at` under `[plugins.background_compaction]` to whole percentages in strictly increasing order between 0 and 100. Defaults are 75, 80 and 90. Preparation may consume tokens even when the summary is discarded. `/session` shows background usage separately.

Enable `web` to prefer native search and fetch independently. Under `[plugins.web]`, `native`, `local`, `search` and `fetch` all default to true. Start with `uv run --extra web py` for local `web_search(query=...)` and `web_fetch(url=...)` fallbacks inside Code Mode. Set `local = false` for native only or `native = false` for Code Mode only. Check `/session` for missing dependencies and effective tools. Local searches use DuckDuckGo. Local fetch runs on the runtime host.

Supply at most one nonempty domain list, `allowed_domains` or `blocked_domains`. Filters apply to local fetch. Filtered search requires a compatible native provider. Set `search = false` when using filters with local-only fetch.

## Tool permissions

Enable `permissions` on the runtime host. Without it Py runs without approval prompts. Configure the built-in under `[plugins.permissions]`. Inspect the active settings with `/permissions`.

- `mode` defaults to `"auto"`. Harness asks about risky shell commands and allows ordinary writes. `"read-only"` asks before shell commands and writes. `"full"` skips these prompts. YAML `metadata.read_only` removes the corresponding tools.
- `max_mode` defaults to `"full"`. The stricter of the two modes wins. A hold imposed by this ceiling requires a person each time.
- `protected_paths` contains path globs and `protected_commands` contains shell command patterns. In `auto` or `read-only` these always require a person, even with an allow rule. Py rejects them with an effective mode of `full`.
- `ask_commands` replaces the default regular expressions that trigger prompts in `auto`. Use `protected_commands` to require approval for specific commands while retaining the default checks.
- Each `rules` entry has a `verdict` of `"deny"`, `"ask"` or `"allow"`, in decreasing priority. Optional fields are `tools` (a list of tool names or `"all"`), `command` (shell words), `args` (globs for string arguments) and `reason`. All specified fields must match. Use `command` to allow a shell command.
- `managed_rules` uses the same format. Managed asks require a person. A regular allow cannot override a managed restriction. Neither layer can override a denial.
- MCP calls ask by default in restricted modes. To allow a specific pair, use an allow rule with `tools = ["mcp_call"]` and exactly `args = { server = "docs", tool = "lookup" }`. Discovery can still start configured servers.
- Enabling the plugin globally keeps the global policy in effect when a trusted project changes its plugin list. Project modes may tighten it, paths and commands are added, and project allow rules are ignored. An explicit `--no-plugins` launch skips all built-ins.

```toml
[plugins.permissions]
mode = "auto"
protected_paths = [".py/config.toml", ".env*"]

[[plugins.permissions.managed_rules]]
verdict = "deny"
command = "git push --force"
reason = "Force pushes are disabled."
```

File tools accept any host path, like the shell. Relative paths resolve from the workspace, and these controls apply to paths outside it. The file tools still refuse to write `.git`, `.env` files, keys and secrets at any depth; add other paths to `protected_paths` if they need approval.

These controls apply at tool invocation. They do not sandbox Python plugins, shell programs or server processes.

## MCP servers

Enable `mcp` on the Py runtime host and use `uv run --extra mcp py`. Use only trusted configurations. Global tool search can launch every configured command. Give each server a short description. Use a URL with optional headers for HTTP, a command with optional arguments and environment variables for stdio, or a [named plugin factory](plugins.md#in-process-mcp-servers) for in-process use. Set `allowed_tools` to limit discovery and execution by exact name. An empty list denies all tools. Remove obsolete MCP keys `native`, `local`, `tool_prefix` and `defer_loading`.

Inside Code Mode, `await mcp_servers(query="docs")` searches configured names and descriptions offline. `await mcp_search(query="search", server="docs")` returns `tools`, `total` and per-server `errors`. Omit `server` to search all servers. Both helpers accept `offset` and return up to 20 rows. Use `await mcp_describe(server="docs", tool="search_docs")` for the input schema and `await mcp_call(server="docs", tool="search_docs", arguments={"query": "setup"})` to call it.

Use `/mcp` for connection state, `/mcp <server>` for tools and schemas and `/mcp refresh [server]` to reconnect. Py shares tool lists in memory until a server invalidates its list, a refresh, reload or shutdown.

Live ACP clients, such as T3 Code, see each nested call as `server.tool` with its input and output. A call to a server's generic `tool_call` dispatcher appears as `server.<name>` with the dispatched arguments. Py does not save that input or output, so a reopened session omits it.

## Managing Plugins from the CLI

```bash
py list                          # Installed packages and entry points, without importing plugins
py plugins list                  # Show effective states, origins, descriptions and diagnostics
py plugins list --no-trust       # Skip project settings and code for this invocation
py plugins enable plan           # Enable a plugin in .py/config.toml
py plugins disable my_plugin     # Disable any plugin in .py/config.toml
py plugins enable plan --global  # Write to ~/.py/config.toml instead
```

Project edits are saved even when trust is withheld. In that case `py plugins list` identifies the skipped paths. It cannot identify individual names inside an unopened file. The operator can inspect a reviewed project with `py plugins list --trust`, which executes plugin code without saving the choice.

Use [package commands](plugins.md#2-installable-python-packages) to manage distributions in Py's environment. Use the plugin's entry-point name to enable or disable it. With discovery active, enabling an installed entry point clears its disabled flag. An explicit name in `enabled_plugins` remains a requirement and will show as missing after uninstall.

## Context Files (`AGENTS.md` / `CLAUDE.md`)

- Global `~/.py/AGENTS.md` and `~/.py/CLAUDE.md` (when present) are loaded automatically via `RepoContext(extra_sources=...)`.
- Workspace `AGENTS.md` / `CLAUDE.md` and nested directory context files apply on top, with deeper files taking precedence.
