"""SHIM(pydantic-ai-harness): Trim what Code Mode's sandbox catalog shows for host tools.

`CodeMode` renders each folded tool's full return schema into the `run_code` description, so a
reader's `BinaryContent` carries Pydantic AI's field documentation into every request. The
harness has no option to shape the catalog, so the wrapped toolset's return schemas are reduced
to the string fields sandboxed code can use.

Remove when: review-by: 2027-06-01
"""

from dataclasses import dataclass, replace

from pydantic_ai import RunContext
from pydantic_ai.capabilities import WrapperCapability
from pydantic_ai.tools import ObjectJsonSchema, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, AgentToolset


def slim_return_schema(schema: ObjectJsonSchema | None) -> ObjectJsonSchema | None:
    """Reduce the `BinaryContent` type a reader returns to the string fields code can use."""
    defs = (schema or {}).get("$defs")
    binary = defs.get("BinaryContent") if isinstance(defs, dict) else None
    if schema is None or not isinstance(defs, dict) or not isinstance(binary, dict):
        return schema
    fields = {name: {"type": "string"} for name in binary.get("required", ())}
    slim = {**binary, "properties": fields, "required": list(fields)}
    return {**schema, "$defs": {**defs, "BinaryContent": slim}}


async def _slim_returns(ctx: RunContext[None], defs: list[ToolDefinition]) -> list[ToolDefinition]:
    _ = ctx
    return [replace(td, return_schema=slim_return_schema(td.return_schema)) for td in defs]


@dataclass
class SlimReturnSchemas(WrapperCapability[None]):
    """Wrap a capability so the sandbox catalog shows its return types without framework docs."""

    def get_toolset(self) -> AgentToolset[None] | None:
        """Prepare the wrapped toolset, keeping its tools, kinds and lifecycle hooks."""
        inner = self.wrapped.get_toolset()
        return inner.prepared(_slim_returns) if isinstance(inner, AbstractToolset) else inner
