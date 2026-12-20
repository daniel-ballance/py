"""Recognize legacy Alt+Enter before Textual falls back to replaying plain Enter."""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from enum import StrEnum

from textual._ansi_sequences import ANSI_SEQUENCES_KEYS


class _LegacyKey(StrEnum):
    ALT_ENTER = "alt+enter"


@contextmanager
def terminal_keys(sequences: Mapping[str, object] = ANSI_SEQUENCES_KEYS) -> Generator[None]:
    """Extend Textual's ANSI lookup only while this interactive client owns the terminal."""
    if not isinstance(sequences, dict):
        yield
        return
    key = "\x1b\r"
    binding = (_LegacyKey.ALT_ENTER,)
    sequences.setdefault(key, binding)
    try:
        yield
    finally:
        if sequences.get(key) is binding:
            del sequences[key]
