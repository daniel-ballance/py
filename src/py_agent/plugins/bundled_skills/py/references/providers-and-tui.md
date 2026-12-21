# Providers, TUI Commands, Keybindings & Remote Mode

## Model Providers

Py uses `<provider>:<model_id>` syntax everywhere (`config.toml`, `-m/--model`, `/model`, `/scoped-models`):

| Prefix | Backing | Sign-in / Env |
|---|---|---|
| `chatgpt:` or `openai-codex:` | ChatGPT subscription via Codex OAuth | Codex sign-in |
| `claude:` | Claude subscription via Claude Agent SDK (`py[claude]`) | `py login claude` |
| `google-ai:` | Google AI Ultra via `agy acp` (`py[google-ai]`) | `py login google-ai` |
| `x:` / `x@profile:` | The X Subscription OAuth (`py[x]`) | `py login x` |
| `openai:` / `anthropic:` / `google:` / `xai:` | Standard API keys | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `XAI_API_KEY` |

Check status anytime via `py providers`. Fallback credential files are stored with `0600` permissions in `~/.py/auth/` (when OS keyring is unavailable).

## Model overrides

Add a table like `[model_overrides."chatgpt:gpt-6.3-astra"]` in Py's TOML config. Set `context_window` to a positive token count for the picker, context meter and compaction. The provider still determines the maximum. Trusted project settings override individual global fields. Exact IDs include the profile where applicable. `chatgpt:` and `openai-codex:` share a key.

Only ChatGPT accepts `service_tier = "fast"` or `"default"`. Only Claude accepts `fast_mode = true` or `false`. Both speed options can increase usage and depend on account access. Reasoning effort is separate.

## TUI Slash Commands

- `/model [query]` opens the searchable model picker (`Ctrl+L`) or switches directly. Highlight a model to see effort and provider options. `Tab` toggles scoped/all. `Ctrl+F` stages a standard or premium Fast request on supported models. `Enter` applies it, `Esc` discards it, and `Ctrl+S` saves only the model ID.
- `Fast*` indicates a premium request. Switch models or start a new session to return to configured speeds. Daybreak availability is read-only and Claude workflows are disabled.
- `/scoped-models` — multi-select & reorder models for `Ctrl+P` / `Alt+P` cycling.
- `/thinking [level]` (alias `/reasoning`) — open thinking effort picker or set directly (`Shift+Tab` cycles).
- `/resume [id]` — open interactive session picker (`Ctrl+R` rename, `Ctrl+D` delete, `Ctrl+S` sort, `Ctrl+N` named-only) or resume a thread ID directly.
- `/new`, `/fork [label]`, `/tree`, `/name <label>`, `/session`, `/sessions` — thread lifecycle & branching.
- `/permissions` shows the effective [tool policy](configuration.md#tool-permissions) when enabled. The approval prompt defaults to Deny. Choose Allow once, remember an eligible command or path for the conversation, or Tab to deny with feedback. Escape denies. No `ask_user` plugin is needed.
- `/compact [focus]` runs native compaction, summarization or a sliding window on the idle thread. Portable summaries and sliding-window fallbacks protect at least 10% of the active model's context window (capped at 8,192 tokens, keeping whole tool pairs), and focused `/compact <focus>` keeps the latest turn on shorter histories while preserving opening and recent correction excerpts. By default, automatic clearing starts above 70% estimated context use and full compaction above 85%. With `background_compaction`, defaults are 75% for clearing, 80% for preparing and 90% for applying. Manual compaction discards any prepared summary. `/session` shows background status and reported token use since the last runtime start or reload.
- The default `git` plugin shows the runtime branch or detached commit. `/status` shows short status. `/diff` and `/diff staged` show unstaged and staged summaries. Click to expand a saved patch, or start with `/diff full` or `/diff staged full`. With `--connect`, these commands use the server checkout. The agent never receives their output.
- With the `plan` plugin enabled, `/plan` shows every task in order and `/plan clear` clears this thread's list. The checklist prioritizes unfinished tasks and counts completed and cancelled steps as resolved. Click a change in the transcript to expand its saved checklist. Forks inherit the plan and then track changes independently.
- `/queue` shows pending steers and opens an interactive modal to edit or remove individual queued follow-ups in place (leading `/` or `!` stays literal text). `/queue clear` withdraws them.
- `/trust` shows local folder trust and changes saved decisions for future launches.
- `/plugins` shows plugin names, sources, descriptions and diagnostics. With `--connect` it separates the server and client inventories.
- `/reload` refreshes settings, plugins, skills, agents and models. Reports added, removed and changed plugins. Failed discovery keeps the previous registry active on that host.
- `/copy`, `/export [path]`, `/theme [name]`, `/skills`, `/agents`, `/hotkeys`, `/clear`, `/quit`.
- `!<cmd>` runs a shell command on the client. Once it finishes, the next prompt in this session includes the command and bounded output. `!!<cmd>` keeps the output local. Tab completes client paths in both modes. Escape cancels client commands when the agent is idle. Switching sessions discards pending output and cancels running commands.
- `@README.md` attaches a text file from the runtime workspace when the turn starts. Normal Tab completion and fuzzy `@` suggestions use runtime paths too. With `--connect`, the client never substitutes its own files. Run `/reload` to refresh the suggestions.

## Keybindings

| Key | Action |
|---|---|
| `Enter` | Send a prompt or steer the next model request during a turn |
| `Alt+Enter` / `Ctrl+Q` | Queue a follow-up after the current turn |
| `Shift+Enter` / `Ctrl+J` | Insert a newline |
| `Ctrl+L` | Open `/model` picker |
| `Ctrl+P` / `Alt+P` | Cycle scoped models forward / backward |
| `Shift+Tab` | Cycle thinking effort |
| `Ctrl+O` / `Ctrl+T` | Toggle all tool and diff cards / thinking cards |
| `Ctrl+C` (1x / 2x) | Copy selection or clear input / quit with resume hint |
| `Ctrl+D` | Quit when composer is empty |
| `Ctrl+X` | Cut selection or copy last assistant response |
| `Ctrl+G` | Edit prompt in `$VISUAL` / `$EDITOR` |
| `Ctrl+V` (2x) | Expand collapsed multi-line paste |
| `Alt+Up` / `Escape` | Recall queued prompts / cancel active run and restore queue |
| `F1` | Open Command Palette |
| `/` / `@` / `Tab` | Slash & arg completion / fuzzy workspace `@file` completion / path completion |

These are the defaults. Use `/hotkeys` to see the current keys and [configuration.md](configuration.md#composer-shortcuts) to remap them. By default, each model request receives one steer and each follow-up starts a new turn. To batch messages, set `steering_mode = "all"` on the runtime or `follow_up_mode = "all"` on the client.

Py handles both CSI-u and Esc + carriage return for Alt+Enter. Use Ctrl+Q if your terminal drops Alt. A very fast Esc then Enter can send the same bytes as legacy Alt+Enter, even across separate terminal reads. Wait for the interrupt to register before pressing Enter. To queue unambiguously, use Ctrl+Q. In tmux 3.2+ enable `set -g extended-keys on` in `~/.tmux.conf`. On 3.5+ also use `set -g extended-keys-format csi-u`.

## Headless & Remote AG-UI HTTP Mode

```bash
py -p "Summarize git status" --json          # Headless one-shot (NDJSON AG-UI events)
py --resume                                  # Launch TUI straight into session picker
py --continue                                # Resume most recent session
py --serve --host 127.0.0.1 --port 8765      # Serve LocalRuntime over AG-UI SSE + REST
py --connect http://127.0.0.1:8765           # Attach TUI or -p client to remote Py server
```
