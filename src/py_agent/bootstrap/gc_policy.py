"""Garbage-collector policy for one `py` process.

Startup imports Pydantic AI, the provider SDKs, Harness and Textual, which build about half a
million long-lived objects (modules, classes, validation schemas). With the collector running, each
of its passes walks them all again: about a third of startup and half of the TUI's CPU while it
streams. So the collector pauses while startup builds them, they are frozen out of future passes
once the agent exists, and the interpreter's final pass at exit skips them too.

After startup the youngest generation is collected every `YOUNG_THRESHOLD` allocations rather than
2,000. Textual makes and drops many short-lived messages and layout objects, and fewer passes let
more of them die before a pass promotes them, which halves the TUI's collection time.
"""

import atexit
import gc

YOUNG_THRESHOLD = 20_000


def begin_startup() -> None:
    """Pause cyclic collection until `finish_startup`, and freeze everything left at exit."""
    if gc.isenabled():
        gc.disable()
        atexit.unregister(gc.freeze)
        atexit.register(gc.freeze)


def finish_startup() -> None:
    """Freeze the objects startup built and resume collecting; later calls change nothing."""
    if not gc.isenabled():
        gc.freeze()
        gc.set_threshold(YOUNG_THRESHOLD)
        gc.enable()
