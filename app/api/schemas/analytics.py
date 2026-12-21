"""Analytics response. Rates and coverage are fractions in [0, 1]."""

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from pydantic import BaseModel

from app.api.schemas.execution import ExecutionSummary


class UsageMetrics(BaseModel):
    """Each known subtotal includes only calls reporting that particular field."""

    total_llm_calls: int
    failed_llm_calls: int
    known_input_tokens: int | None
    known_output_tokens: int | None
    known_total_tokens: int | None
    known_estimated_cost_usd: Decimal | None
    calls_with_input: int
    calls_with_output: int
    calls_with_total: int
    calls_with_usage: int
    calls_with_cost: int
    token_usage_coverage: float | None
    cost_coverage: float | None


class Breakdown(UsageMetrics):
    provider: str | None
    model: str | None = None


class DailyMetrics(BaseModel):
    date: str
    runs: int | None = None
    average_latency_ms: float | None
    known_total_tokens: int | None


class TokenRun(BaseModel):
    run_id: UUID
    started_at: datetime
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int


class AnalyticsOverview(UsageMetrics):
    total_executions: int
    successful_executions: int
    failed_executions: int
    incomplete_executions: int
    success_rate: float | None
    failure_rate: float | None
    latency_sample_count: int
    average_latency_ms: float | None
    p95_latency_ms: float | None
    median_latency_ms: float | None
    total_tool_calls: int
    failed_tool_calls: int
    provider_breakdown: list[Breakdown]
    model_breakdown: list[Breakdown]
    daily: list[DailyMetrics]
    recent_executions: list[ExecutionSummary]
    highest_token_runs: list[TokenRun]
    latency_outliers: list[ExecutionSummary]
    evaluation_count: int
    evaluation_averages: dict[str, float | None]
    diagnostic_counts: dict[str, int]
