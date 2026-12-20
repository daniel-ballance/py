"""Public, bounded Code Mode card annotations shared by activity events and history."""

from hashlib import sha256
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

CODE_GROUP = "py.code_group"
_MAX_ORDER_DIGITS = 9
MAX_CALL_OUTPUT = 12_000
MAX_GROUP_OUTPUT = 36_000


def output_digest(value: str) -> str:
    """Compare an echoed value to an omitted output without keeping another full copy."""
    return sha256(value.encode("utf-8", errors="replace")).hexdigest()


class CodeCall(BaseModel):
    """One dispatched child. Never include internal tool metadata or arbitrary plugin inputs."""

    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, serialize_by_alias=True
    )

    tool_call_id: str
    tool_name: str
    summary: str
    status: Literal["started", "finished", "failed", "interrupted"] = "started"
    card_args: dict[str, str | int] = Field(default_factory=dict)
    card_output: str = ""
    clipped_digest: str = ""
    echo_chars: int = Field(default=0, ge=0, exclude_if=lambda size: size == 0)
    elapsed: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    missing: bool = False
    diff: str = ""
    edits: list[dict[str, str]] = Field(default_factory=list)

    @property
    def parent(self) -> str:
        return self.tool_call_id.rpartition("__")[0]

    @property
    def order(self) -> int:
        suffix = self.tool_call_id.rpartition("__")[2]
        return int(suffix) if suffix.isdecimal() and len(suffix) <= _MAX_ORDER_DIGITS else 0


class CodeGroup(BaseModel):
    """A frozen-in-time rendering of one invocation, in dispatch order."""

    calls: list[CodeCall]
    elapsed: float
