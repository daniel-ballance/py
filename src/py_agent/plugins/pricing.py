"""Estimate model spend at public API rates, including subscription-served responses."""

from collections.abc import Iterable
from dataclasses import replace

from pydantic_ai.messages import ModelMessage, ModelResponse

from py_agent.config.providers import price_provider


def response_cost(response: ModelResponse) -> float:
    """Price one response with genai-prices, or `0.0` when its model or usage can't be priced."""
    if response.model_name is None:
        return 0.0
    provider = response.provider_name
    if provider is not None and response.pricing_provider is None:
        mapped = price_provider(provider)
        if mapped != provider:
            response = replace(response, pricing_provider=mapped)
    try:
        return float(response.cost().total_price)
    except LookupError, ValueError:
        return 0.0


def messages_cost(messages: Iterable[ModelMessage]) -> float:
    """Sum the API-rate cost of every response in a history."""
    return sum(response_cost(m) for m in messages if isinstance(m, ModelResponse))
