"""Tests for versioned provider model cost estimation."""

from datetime import date
from decimal import Decimal

import pytest

from app.monitoring.pricing import PRICING_VERSION, estimate_model_cost


@pytest.mark.parametrize(
    ("provider", "model", "rate_input", "rate_output"),
    [
        ("Anthropic", "anthropic/claude-sonnet-5", "2", "10"),
        ("Gemini", "gemini/gemini-4-argon", "2", "10"),
    ],
)
def test_model_cost_uses_separate_decimal_rates_and_records_provenance(
    provider: str,
    model: str,
    rate_input: str,
    rate_output: str,
) -> None:
    estimate = estimate_model_cost(
        provider,
        model,
        {
            "available": True,
            "input_tokens": 1_000,
            "output_tokens": 500,
            "total_tokens": 1_500,
        },
        as_of=date(2026, 11, 9),
    )

    expected = (
        Decimal("1000") * Decimal(rate_input)
        + Decimal("500") * Decimal(rate_output)
    ) / Decimal(1_000_000)
    assert estimate["available"] is True
    assert Decimal(estimate["amount_usd"]) == expected
    assert estimate["currency"] == "USD"
    assert estimate["unit"] == "USD per 1 million tokens"
    assert estimate["pricing_version"] == PRICING_VERSION
    assert estimate["source"].startswith("https://")
    assert estimate["verified_on"] == "2026-11-09"


def test_unknown_model_pricing_is_unavailable() -> None:
    estimate = estimate_model_cost(
        "Groq",
        "configured-groq-model",
        {
            "available": True,
            "input_tokens": 1_000,
            "output_tokens": 500,
            "total_tokens": 1_500,
        },
        as_of=date(2026, 11, 9),
    )

    assert estimate["available"] is False
    assert estimate["amount_usd"] is None
    assert estimate["reason"] == "model_pricing_unavailable"


def test_unavailable_token_usage_is_not_priced() -> None:
    estimate = estimate_model_cost(
        "Gemini",
        "gemini/gemini-4-argon",
        {
            "available": False,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        },
        as_of=date(2026, 11, 9),
    )

    assert estimate["available"] is False
    assert estimate["amount_usd"] is None
    assert estimate["reason"] == "token_usage_unavailable"


def test_expired_pricing_is_not_applied() -> None:
    estimate = estimate_model_cost(
        "Gemini",
        "gemini/gemini-4-argon",
        {
            "available": True,
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
        },
        as_of=date(2026, 12, 1),
    )

    assert estimate["available"] is False
    assert estimate["reason"] == "pricing_expired"


@pytest.mark.parametrize(
    "model, expected",
    [("openai/gpt-oss-20b", "0.000222"), ("groq/openai/gpt-oss-120b", "0.000432")],
)
def test_groq_exact_pricing_and_cached_subset(model, expected):
    estimate = estimate_model_cost(
        "  GrOq ", model,
        {"available": True, "input_tokens": 1000, "cached_tokens": 250, "output_tokens": 200},
        as_of=date(2026, 12, 21),
    )
    assert estimate["available"]
    assert Decimal(estimate["amount_usd"]) == Decimal(expected)
    assert estimate["source"].startswith("https://console.groq.com/docs/model/")


def test_groq_unpriced_and_zero_are_distinct():
    usage = {"available": True, "input_tokens": 0, "output_tokens": 0}
    day = date(2026, 12, 21)
    model = "openai/gpt-oss-20b"
    assert estimate_model_cost("Groq", model + "-unknown", usage, as_of=day)["amount_usd"] is None
    assert estimate_model_cost("OpenAI", model, usage, as_of=day)["amount_usd"] is None
    assert Decimal(estimate_model_cost("Groq", model, usage, as_of=day)["amount_usd"]) == 0
    usage["input_tokens"] = 1
    assert Decimal(estimate_model_cost("Groq", model, usage, as_of=day)["amount_usd"]) == Decimal("0.00000017")
