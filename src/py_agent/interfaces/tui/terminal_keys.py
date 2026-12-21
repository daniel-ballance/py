"""Recognize legacy Alt+Enter before Textual falls back to replaying plain Enter."""

from collections.abc import Mapping
from contextlib import AbstractContextManager
from enum import StrEnum

from py_agent._shims.textual_ansi_keys import extra_ansi_sequence


class _LegacyKey(StrEnum):
    ALT_ENTER = "alt+enter"


def terminal_keys(sequences: Mapping[str, object] | None = None) -> AbstractContextManager[None]:
    """Extend Textual's key lookup only while this interactive client owns the terminal."""
    return extra_ansi_sequence("\x1b\r", (_LegacyKey.ALT_ENTER,), sequences)
