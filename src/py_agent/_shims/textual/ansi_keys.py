"""SHIM(textual): Map an extra terminal escape sequence to a key in Textual's private ANSI table.

Textual has no public way to recognise another escape sequence as a key: its lookup table lives in
the private `textual._ansi_sequences` module. Legacy terminals send ESC+CR for Alt+Enter, which
Textual otherwise reads as a plain Enter.

Remove when: review-by: 2027-06-01
"""

from collections.abc import Generator, Mapping
from contextlib import contextmanager

from textual._ansi_sequences import ANSI_SEQUENCES_KEYS


@contextmanager
def extra_ansi_sequence(
    sequence: str, keys: tuple[str, ...], table: Mapping[str, object] | None = None
) -> Generator[None]:
    """Read `sequence` as `keys` while the block runs, unless the table already maps it."""
    sequences = ANSI_SEQUENCES_KEYS if table is None else table
    if not isinstance(sequences, dict):
        yield
        return
    sequences.setdefault(sequence, keys)
    try:
        yield
    finally:
        if sequences.get(sequence) is keys:
            del sequences[sequence]
