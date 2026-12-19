---
name: project-brief
description: Summarize a Python package's declared interpreter support, extras and entry points for a contributor getting started.
---

# Python package brief

Load the `project_info` capability and call `await project_info()` in Code Mode for the workspace summary.
Check the relevant package's `pyproject.toml` for scripts, build backend and dependency groups. In a monorepo, distinguish the root workspace from the requested member.

Explain which extras apply to the user's task. Keep development groups separate from installable extras.
If the version is dynamic, identify its source when available and leave the value open unless verified.
