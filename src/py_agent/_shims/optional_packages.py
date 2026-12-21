"""SHIM(python-stdlib): Probe optional provider extras via `importlib.util.find_spec`.

Python's PEP 810 `lazy import` defers module loading until attribute access, but checking whether
an optional extra is installed without executing heavy SDK imports (`acp`, `claude_agent_sdk`,
`fastmcp`, `openai`) requires `importlib.util.find_spec`, which `no-dynamic-import` restricts
outside bootstrap/shim boundaries.

Remove when: review-by: 2027-06-01
"""

import sys
from importlib.util import find_spec


def has_top_level_package(name: str) -> bool:
    """Return True when top-level package `name` is discoverable without importing it."""
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return find_spec(name) is not None
    except ImportError, ValueError:
        return False
