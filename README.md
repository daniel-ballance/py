# Py (`py`)

![Py logo](assets/branding/py-python.svg)

A Textual TUI-based, AG-UI 1.0-powered Pydantic AI coding agent system inspired by Pi, implemented natively in Python 3.15 with strict `slop-guard` architectural discipline.

## Architecture

- [`src/py_agent/config`](src/py_agent/config) — Layered TOML config (`~/.config/py/config.toml` + `.py/config.toml`), `PySettings` (`PY_*` env vars), `McpServerConfig`, and plugin selection.
- [`src/py_agent/protocol`](src/py_agent/protocol) — Transport-agnostic `AgentRuntime` protocol and boundary models over AG-UI 1.0 (`ag_ui.core.BaseEvent`).
- [`src/py_agent/plugins`](src/py_agent/plugins) — `PyPlugin` contract, `PluginRegistry`, and built-in `git` (`/status`, `/diff`, `git:<branch>*`) and `plan` (Harness `Planning` + `/plan`, `plan:done/total`) plugins.
- [`src/py_agent/core/agent`](src/py_agent/core/agent) — Pydantic AI agent builder composing `LocalWorkspace`, `FileSystem`, `Shell`, `RepoContext`, `Skills`, `CodeMode` (with read-only speculative execution), `Caching`, `Thinking`, and `StepPersistence`.
- [`src/py_agent/core/session`](src/py_agent/core/session) — In-process `LocalRuntime` bridging `AGUIAdapter` (AG-UI 1.0 + usage) with SQLite `StepPersistence` history continuity and cancellation.
- [`src/py_agent/interfaces/cli`](src/py_agent/interfaces/cli) — Headless print (`-p`) and AG-UI JSONL (`--json`) runner.
- [`src/py_agent/interfaces/http`](src/py_agent/interfaces/http) — Starlette AG-UI 1.0 HTTP/SSE server (`--serve`) and `RemoteHttpRuntime` over `httpx2` (`--connect`).
- [`src/py_agent/interfaces/tui`](src/py_agent/interfaces/tui) — Textual 8 TUI (`PyApp`) with `MarkdownStream`, collapsible reasoning/tool cards, nested `CodeMode` activity, live context gauge, `/resume` hydration, `/fork`, interactive `/tree` branch modal, mid-run follow-up queuing (`/queue`), `/compact`, `/skill:<name>`, Command Palette (`Ctrl+P`), and plugin hooks.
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

# Opt-in Logfire / OpenTelemetry instrumentation
uv run py --telemetry
```

## Verification

```bash
# Tier 1: fast inner loop (autofix, static, slop-guard, unit tests)
uv run --locked python scripts/check.py --tier 1

# Tier 2: PR gate (strict static, manifest drift sync, vulture, pytest + 85% cov + JUnit gate, live harness)
uv run --locked python scripts/check.py --tier 2

# Live verification bundle only (locked built wheel, tmux PTY TUI, SVG exports, Python 3.15 Tachyon)
uv run --locked python scripts/check.py --live

# Formal verification (manifest drift sync, TLA+ TLC, Z3 SMT proofs, CrossHair symbolic execution)
uv run --locked --group formal python scripts/check.py --formal
```
