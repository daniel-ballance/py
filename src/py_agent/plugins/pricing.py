"""Estimate model spend at public API rates, including subscription-served responses."""

from collections.abc import Iterable
from dataclasses import replace

from genai_prices import __version__ as rates_version
from pydantic_ai.messages import ModelMessage, ModelResponse

from py_agent._shims.pydantic_ai_slim.private import fallback_pricing_model
from py_agent.config.providers import price_provider


def pricing_version() -> str:
    """Name the rates in use; a saved cost is only as current as the rates that produced it.

    The leading revision covers Py's own rules, such as which API a subscription is priced as.
    """
    return f"2:{rates_version}"


def response_cost(response: ModelResponse) -> float:
    """Price one response with genai-prices, or `0.0` when its model or usage can't be priced."""
    model_name = response.model_name
    if model_name is None:
        return 0.0
    provider = response.provider_name
    if provider is not None and response.pricing_provider is None:
        mapped = price_provider(provider)
        if mapped != provider:
            response = replace(response, pricing_provider=mapped)
    try:
        try:
            return float(response.cost().total_price)
        except LookupError:
            fallback = fallback_pricing_model(
                response.pricing_provider or response.provider_name, model_name
            )
            if fallback is None:
                return 0.0
            return float(replace(response, model_name=fallback).cost().total_price)
    except LookupError, ValueError:
        return 0.0


def messages_cost(messages: Iterable[ModelMessage]) -> float:
    """Sum the API-rate cost of every response in a history."""
    return sum(response_cost(m) for m in messages if isinstance(m, ModelResponse))
