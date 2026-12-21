"""SHIM(pydantic-ai-slim): Build a bridged stream's parts through StreamedResponse's parts manager.

A custom `StreamedResponse` turns another SDK's deltas into Pydantic AI events only through
`StreamedResponse._parts_manager`, a private attribute whose type lives in the private
`pydantic_ai._parts_manager` module. Pydantic AI has no public accessor for either.

Remove when: review-by: 2027-06-01
"""

from dataclasses import dataclass

from pydantic_ai._parts_manager import ModelResponsePartsManager
from pydantic_ai.models import StreamedResponse


@dataclass(kw_only=True)
class PartsStreamedResponse(StreamedResponse):
    """A `StreamedResponse` whose parts manager bridged subclasses reach by a public name."""

    @property
    def parts_manager(self) -> ModelResponsePartsManager:
        """The manager that turns deltas into this response's parts and stream events."""
        return self._parts_manager


__all__ = ["ModelResponsePartsManager", "PartsStreamedResponse"]
