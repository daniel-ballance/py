# Py Configuration Reference

Py merges configuration from lowest to highest precedence:

1. Built-in `PySettings` defaults
2. Global `~/.py/config.toml` (override root via `PY_HOME`; legacy `~/.config/py/config.toml` is read if `~/.py/config.toml` does not exist)
3. Project `<workspace>/.py/config.toml`
4. Environment variables prefixed with `PY_` (for example `PY_MODEL`, `PY_REASONING_EFFORT`, `PY_THEME`)
5. Explicit CLI flags (`-m/--model`, `--reasoning`, `-w/--workspace`, `--agent`)

Nested `[mcp_servers.<name>]` and `[plugins.<name>]` tables deep-merge across global and project files so project config can add or override individual keys without erasing global entries.

## `config.toml` Keys

| Key | Type | Default | Description |
|---|---|---|---|
| `model` | `str` | `"openai-codex:gpt-6.3-astra"` | Default `<provider>:<model>` spec |
| `reasoning_effort` | `str \| bool` | `"low"` | `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`, `"minimal"`, or `false` |
| `hide_thinking` | `bool` | `false` | Collapse thinking blocks to a 1-line label by default (`Ctrl+T` / `/thinking hide\|show`) |
| `fold_shell_into_code_mode` | `bool` | `true` | Fold `shell` into `run_code` via `FOLD_INTO_CODE_MODE`; set `false` to keep `shell` native |
| `scoped_models` | `list[str]` | `[]` | Ordered model specs or globs (e.g. `"claude:*"`) cycled via `Ctrl+P` / `Alt+P` |
| `theme` | `str` | `"tokyo-night"` | Active Textual theme name |
| `enabled_plugins` | `list[str]` | `["git", "skills", "chatgpt", "claude", "google-ai", "x"]` | Replaces the default built-in list. An empty list skips all discovery. |
| `no_plugins` | `bool` | `false` | Skip built-ins, entry points and drop-ins. The CLI flag `--no-plugins` persists across reloads. |
| `speculative_tools` | `list[str]` | `["read_file", "list_files", "grep"]` | Subset of these read-only tools that can start during streaming |
| `disabled_plugins` | `list[str]` | `[]` | Plugin names explicitly disabled (applies to built-in, drop-in, and entry-point plugins) |
| `plugins.<name>` | `table` | `{}` | Arbitrary per-plugin configuration exposed as `ctx.config` |
| `mcp_servers.<name>` | `table` | `{}` | MCP server definitions (`url`, `headers`, `allowed_tools`, `tool_prefix`, `defer_loading`, `native`, `local`) |
| `skill_dirs` | `list[str]` | `[]` | Extra skill directories prepended ahead of default search paths |
| `agent_dirs` | `list[str]` | `[]` | Extra YAML agent directories prepended ahead of default search paths |
| `enable_subagents` | `bool` | `true` | Allow the opt-in `subagents` plugin to delegate to `self` and YAML agents |
| `telemetry_enabled` | `bool` | `false` | Opt-in Logfire / OpenTelemetry instrumentation |
| `logfire_service_name` | `str` | `"py"` | Service name reported to Logfire when telemetry is enabled |
| `claude_cli_path` | `str \| null` | `null` | Optional explicit path to the `claude` CLI binary |
| `google_ai_cli_path` | `str \| null` | `null` | Optional explicit path to the `agy` CLI binary |

## Opt-in built-ins

Add `ask_user` for structured questions during interactive TUI turns. Headless requests never load this capability. Add `plan` for the conversation's to-do panel, `subagents` for [managed delegation](agents-and-skills.md#how-delegation-works), `mcp` for configured servers and `self_reload` for agent-requested interactive reloads. Existing explicit lists must include each desired built-in.

`repair_tool_arguments` repairs invalid JSON at the tool boundary. It leaves the Python inside `run_code` alone. `eager` executes complete statements while the model streams them. This can perform irreversible actions even if generation is interrupted.

Enable `background_compaction` to prepare a summary during a run or between turns. Set `clear_at`, `prepare_at` and `compact_at` under `[plugins.background_compaction]` to whole percentages in strictly increasing order between 0 and 100. Defaults are 75, 80 and 90. Preparation may consume tokens even when the summary is discarded. `/session` shows background usage separately.

Enable `web` to prefer native search and fetch independently. Under `[plugins.web]`, `native`, `local`, `search` and `fetch` all default to true. Start with `uv run --extra web py` for local `web_search(query=...)` and `web_fetch(url=...)` fallbacks inside Code Mode. Set `local = false` for native only or `native = false` for Code Mode only. Check `/session` for missing dependencies and effective tools. Local searches use DuckDuckGo. Local fetch runs on the runtime host.

Supply at most one nonempty domain list, `allowed_domains` or `blocked_domains`. Filters apply to local fetch. Filtered search requires a compatible native provider. Set `search = false` when using filters with local-only fetch.

## Managing Plugins from the CLI

```bash
py plugins list                  # Show enabled/disabled built-in, global, project & entry-point plugins
py plugins enable plan           # Enable a plugin in .py/config.toml
py plugins disable my_plugin     # Disable any plugin in .py/config.toml
py plugins enable plan --global  # Write to ~/.py/config.toml instead
```

## Context Files (`AGENTS.md` / `CLAUDE.md`)

- Global `~/.py/AGENTS.md` and `~/.py/CLAUDE.md` (when present) are loaded automatically via `RepoContext(extra_sources=...)`.
- Workspace `AGENTS.md` / `CLAUDE.md` and nested directory context files apply on top, with deeper files taking precedence.
