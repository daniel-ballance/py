"""SHIM(pydantic-ai-harness): Accept `list[dict[str, Any]]` for `list[TypedDict]` tool params.

On a fresh Code Mode REPL, Monty runs `ty` against Python stubs generated from each tool's
`parameters_json_schema`. Because `list` is invariant and `TypedDict` is not assignable to `dict`,
passing a variable such as `plan = [{"content": "Step 1", "status": "in_progress"}]` to
`write_plan(items=plan)`, `update_task_statuses(updates=updates)`, or
`edit_file(path=..., replacements=edits)` fails static type checking before the tool runs.
Widening `list[TypedDict]` parameter schemas to `list[TypedDict] | list[dict[str, Any]]` keeps the
`TypedDict` definitions in the catalog and preserves the tool's strict Pydantic runtime validation.

Remove when: review-by: 2027-06-01
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import WrapperCapability
from pydantic_ai.tools import ObjectJsonSchema, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, AgentToolset

_PROP_META_KEYS = frozenset({"description", "default", "title"})


def _plain_dict_array() -> dict[str, Any]:
    return {"type": "array", "items": {"type": "object", "additionalProperties": True}}


def _is_object_with_properties(schema: object) -> bool:
    return (
        isinstance(schema, Mapping)
        and schema.get("type") == "object"
        and isinstance(schema.get("properties"), Mapping)
    )


def _is_typed_dict_item(item: object, defs: Mapping[str, object]) -> bool:
    if not isinstance(item, Mapping):
        return False
    ref = item.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        return _is_object_with_properties(defs.get(ref.removeprefix("#/$defs/")))
    return _is_object_with_properties(item)


def _is_typed_dict_array(node: object, defs: Mapping[str, object]) -> bool:
    return (
        isinstance(node, Mapping)
        and node.get("type") == "array"
        and _is_typed_dict_item(node.get("items"), defs)
    )


def _is_plain_dict_array(node: object) -> bool:
    if not isinstance(node, Mapping) or node.get("type") != "array":
        return False
    items = node.get("items")
    return (
        isinstance(items, Mapping)
        and items.get("type") == "object"
        and "properties" not in items
        and items.get("additionalProperties", True) is True
    )


def _widen_union_branches(
    branches: list[Any], defs: Mapping[str, object]
) -> tuple[list[Any], bool]:
    if any(_is_plain_dict_array(branch) for branch in branches):
        return branches, False
    widened: list[Any] = []
    changed = False
    for branch in branches:
        widened.append(branch)
        if not changed and _is_typed_dict_array(branch, defs):
            widened.append(_plain_dict_array())
            changed = True
    return widened, changed


def _widen_property(prop: object, defs: Mapping[str, object]) -> tuple[object, bool]:
    if not isinstance(prop, Mapping):
        return prop, False
    if _is_typed_dict_array(prop, defs):
        meta = {key: value for key, value in prop.items() if key in _PROP_META_KEYS}
        array_branch = {key: value for key, value in prop.items() if key not in _PROP_META_KEYS}
        return {**meta, "anyOf": [array_branch, _plain_dict_array()]}, True
    for union_key in ("anyOf", "oneOf"):
        branches = prop.get(union_key)
        if isinstance(branches, list):
            widened, changed = _widen_union_branches(branches, defs)
            if changed:
                return {**prop, union_key: widened}, True
    return prop, False


def widen_list_typed_dict_params(tool_def: ToolDefinition) -> ToolDefinition:
    """Widen `list[TypedDict]` parameter schemas to also accept `list[dict[str, Any]]`."""
    schema: ObjectJsonSchema = tool_def.parameters_json_schema
    properties = schema.get("properties")
    if not isinstance(properties, Mapping):
        return tool_def
    raw_defs = schema.get("$defs")
    defs: Mapping[str, object] = raw_defs if isinstance(raw_defs, Mapping) else {}
    new_props: dict[str, Any] = {}
    changed = False
    for name, prop in properties.items():
        widened, prop_changed = _widen_property(prop, defs)
        new_props[name] = widened
        changed = changed or prop_changed
    if not changed:
        return tool_def
    return replace(tool_def, parameters_json_schema={**schema, "properties": new_props})


async def _widen_tool_defs(
    ctx: RunContext[None], defs: list[ToolDefinition]
) -> list[ToolDefinition]:
    _ = ctx
    return [widen_list_typed_dict_params(td) for td in defs]


@dataclass
class AcceptDictLists(WrapperCapability[None]):
    """Wrap a capability so `list[TypedDict]` parameters accept plain `list[dict[str, Any]]`."""

    def get_toolset(self) -> AgentToolset[None] | None:
        """Prepare the wrapped toolset, keeping its tools, validators and lifecycle hooks."""
        inner = self.wrapped.get_toolset()
        return inner.prepared(_widen_tool_defs) if isinstance(inner, AbstractToolset) else inner
