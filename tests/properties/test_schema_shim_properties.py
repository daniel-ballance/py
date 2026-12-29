"""Hypothesis properties for shims that rewrite tool JSON Schemas."""

from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from pydantic_ai.tools import ToolDefinition

from py_agent._shims.pydantic_ai_harness.code_mode_typed_dict_lists import (
    widen_list_typed_dict_params,
)

_ENTRY = {
    "type": "object",
    "properties": {"key": {"type": "string"}},
    "required": ["key"],
}
_BRANCHES: tuple[dict[str, Any], ...] = (
    {"type": "array", "items": {"$ref": "#/$defs/Entry"}},
    {"type": "array", "items": _ENTRY},
    {"type": "array", "items": {"type": "string"}},
    {"type": "string"},
    {"type": "null"},
)


_ENTRIES = st.fixed_dictionaries(
    {"key": st.text(max_size=3)}, optional={"extra": st.integers(0, 9)}
)
_VALUES = st.one_of(
    st.lists(_ENTRIES, max_size=3),
    st.lists(st.text(max_size=3), max_size=3),
    st.text(max_size=3),
    st.none(),
)


@st.composite
def _params(draw: st.DrawFn) -> dict[str, Any]:
    """Draw a parameter schema that usually contains a `list[TypedDict]` branch."""
    typed = draw(st.sampled_from(_BRANCHES[:2]))
    if draw(st.booleans()):
        return typed
    others = draw(st.lists(st.sampled_from(_BRANCHES), max_size=2))
    return {draw(st.sampled_from(("anyOf", "oneOf"))): [typed, *others]}


@pytest.mark.property
@settings(max_examples=500)
@given(param=_params(), value=_VALUES)
@example(param={"oneOf": [_BRANCHES[0], _BRANCHES[4]]}, value=[{"key": "a"}])
def test_widening_never_rejects_a_value_the_tool_accepted(
    param: dict[str, Any], value: object
) -> None:
    schema = {
        "$defs": {"Entry": _ENTRY},
        "type": "object",
        "properties": {"entries": param},
        "required": ["entries"],
    }
    widened = widen_list_typed_dict_params(
        ToolDefinition(name="tool", parameters_json_schema=schema)
    ).parameters_json_schema
    if Draft202012Validator(schema).is_valid({"entries": value}):
        assert Draft202012Validator(widened).is_valid({"entries": value})
