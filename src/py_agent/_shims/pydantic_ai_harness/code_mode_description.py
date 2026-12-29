"""SHIM(pydantic-ai-harness): Send a shorter `run_code` description.

`CodeMode` writes about 540 tokens of sandbox prose into `run_code`'s description, much of it on
return envelopes that `PlainCodeOutput` already flattens, and has no option to replace it. This
rewrites the description to the facts a model acts on: what imports, what the sandbox cannot
reach, what persists and how a value comes back. The module list is read from the harness's own
text so it follows harness releases. Any other description, such as one for a sandbox given OS
access, passes through unchanged.

Remove when: review-by: 2027-06-01
"""

import re
from dataclasses import replace

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import ToolDefinition

from py_agent._shims.pydantic_ai_harness.code_mode_output import CODE_TOOL

_MODULES = re.compile(
    r"\*\*Importable standard library modules\*\*: (?P<names>(?:`[\w.]+`(?:, )?)+)\."
)
_NO_OS = "**No filesystem, environment, or clock**"
_BRIEF = """\
Run Python in a sandbox (Monty, a Python subset). Call the catalog functions with `await`: \
they are the only way to reach files and commands.
- Importable standard library modules, imported before use: {modules}. No third-party \
packages and no `import *`.
- `pathlib`/`os` file I/O, `os.environ`, `datetime.now()` and `time.time()` are unavailable.
- Variables, imports & functions persist across turns in memory; reload/fork/`restart: true` \
resets.
- A final bare expression is returned as the result; a final assignment returns nothing. \
Text from `print()` is returned too."""


def brief_run_code_description(description: str) -> str:
    """Shorten Code Mode's default sandbox prose, or return `description` when it differs."""
    found = _MODULES.search(description)
    if found is None or _NO_OS not in description:
        return description
    return _BRIEF.format(modules=", ".join(re.findall(r"`([\w.]+)`", found["names"])))


def _brief(tool: ToolDefinition) -> ToolDefinition:
    if tool.name != CODE_TOOL or tool.description is None:
        return tool
    return replace(tool, description=brief_run_code_description(tool.description))


class BriefRunCode(AbstractCapability[None]):
    """Replace `run_code`'s default description with `brief_run_code_description`.

    `prepare_tools` sees the tools Code Mode folds, not `run_code`, so this rewrites the request.
    """

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        _ = ctx
        params = request_context.model_request_parameters
        tools = [_brief(tool) for tool in params.function_tools]
        return replace(
            request_context, model_request_parameters=replace(params, function_tools=tools)
        )
