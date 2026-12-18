"""Hypothesis profiles including derandomized CI and opt-in CrossHair symbolic execution."""

import importlib.util

from hypothesis import settings

settings.register_profile("ci", derandomize=True, max_examples=100)
if importlib.util.find_spec("hypothesis_crosshair_provider") is not None:
    settings.register_profile("crosshair", backend="crosshair", max_examples=50)
