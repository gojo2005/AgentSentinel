"""Normalize one model response without adding duplicate adapter and provider data."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any


def _field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def token_count(value: Any) -> int | None:
    """Only an explicit nonnegative integer represents a known count."""
    return value if type(value) is int and value >= 0 else None


def extract_token_usage(response: Any) -> dict[str, Any]:
    """Prefer normalized fields and fill gaps from raw usage, once per call."""
    metadata = _field(response, "response_metadata")
    # ChatLiteLLM fills missing fields with zero in usage_metadata. Its raw
    # token_usage preserves which counts were actually reported.
    if (
        isinstance(metadata, Mapping)
        and metadata.get("model_provider") == "litellm"
        and "token_usage" in metadata
    ):
        response = metadata["token_usage"]
        metadata = None
    sources = (
        _field(response, "usage_metadata"),
        _field(metadata, "usage_metadata"),
        _field(metadata, "token_usage"),
        _field(metadata, "usage"),
        _field(response, "token_usage"),
        _field(response, "usage"),
        metadata,
        response,
    )

    def first(*aliases: str) -> int | None:
        for source in sources:
            for alias in aliases:
                value = token_count(_field(source, alias))
                if value is not None:
                    return value
        return None

    inputs = first("input_tokens", "prompt_tokens")
    outputs = first("output_tokens", "completion_tokens")
    total = first("total_tokens")
    complete = inputs is not None and outputs is not None
    # Some adapters default a missing total to zero even for nonempty calls.
    if complete and (total is None or (total == 0 and inputs + outputs > 0)):
        total = inputs + outputs

    usage = dict(available=complete, input_tokens=inputs, output_tokens=outputs, total_tokens=total)
    for source in sources:
        cached = token_count(_field(source, "cached_tokens"))
        if cached is None:
            cached = token_count(_field(source, "cache_read_input_tokens"))
        if cached is None:
            cached = token_count(_field(_field(source, "input_token_details"), "cache_read"))
        if cached is None:
            cached = token_count(_field(_field(source, "prompt_tokens_details"), "cached_tokens"))
        if cached is not None:
            usage["cached_tokens"] = cached
            break
    return usage


def recorded_cost(estimate: Any) -> Decimal | None:
    """Read only available, finite USD estimates. Never reprice history."""
    if not isinstance(estimate, Mapping) or estimate.get("available") is not True:
        return None
    if estimate.get("currency", "USD") != "USD":
        return None
    try:
        amount = Decimal(str(estimate.get("amount_usd")))
    except (InvalidOperation, ValueError):
        return None
    return amount if amount.is_finite() and amount >= 0 else None


@dataclass
class UsageTotals:
    """Sum known fields independently and retain coverage for each subtotal."""

    total_llm_calls: int = 0
    failed_llm_calls: int = 0
    calls_with_usage: int = 0
    calls_with_cost: int = 0
    known_input_tokens: int | None = None
    known_output_tokens: int | None = None
    known_total_tokens: int | None = None
    known_estimated_cost_usd: Decimal | None = None
    calls_with_input: int = 0
    calls_with_output: int = 0
    calls_with_total: int = 0

    def add(self, usage: dict, cost: Decimal | None, failed: bool = False) -> None:
        self.total_llm_calls += 1
        self.failed_llm_calls += int(failed)
        self.calls_with_usage += int(usage["available"])
        if usage["input_tokens"] is not None:
            self.calls_with_input += 1
            self.known_input_tokens = (self.known_input_tokens or 0) + usage["input_tokens"]
        if usage["output_tokens"] is not None:
            self.calls_with_output += 1
            self.known_output_tokens = (self.known_output_tokens or 0) + usage["output_tokens"]
        if usage["total_tokens"] is not None:
            self.calls_with_total += 1
            self.known_total_tokens = (self.known_total_tokens or 0) + usage["total_tokens"]
        if cost is not None:
            self.calls_with_cost += 1
            self.known_estimated_cost_usd = (self.known_estimated_cost_usd or Decimal(0)) + cost

    def summary(self) -> dict[str, Any]:
        calls = self.total_llm_calls
        return {
            **vars(self),
            "token_usage_coverage": self.calls_with_usage / calls if calls else None,
            "cost_coverage": self.calls_with_cost / calls if calls else None,
        }
