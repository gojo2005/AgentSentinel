"""Bounded SQLite projections for execution analytics and dashboard trends."""

import heapq
import json
import math
from collections import defaultdict
from datetime import date, datetime, time, timezone
from itertools import groupby

from sqlalchemy import and_, case, func, select
from sqlalchemy.orm import Session

from app.monitoring.usage import UsageTotals, extract_token_usage, recorded_cost
from app.storage.execution_queries import execution_summaries
from app.storage.diagnostic_repository import DiagnosticReportRepository
from app.storage.evaluation_repository import EvaluationResultRepository
from app.storage.models import ExecutionEventORM as Event

MIN_P95_SAMPLES = 20
TREND_DAYS = 90


def _run_rows(session: Session, runs):
    """Rank durations before joining model calls so multi-call runs count once."""
    latency = case((runs.c.status != "running", runs.c.duration_ms))
    ranked = select(
        runs,
        latency.label("latency"),
        func.row_number().over(order_by=(latency.asc().nulls_last(), runs.c.run_id)).label("rank"),
        func.count(latency).over().label("samples"),
        func.avg(latency).over().label("mean"),
    ).subquery()
    # SQLite JSON1 returns just these two subobjects. A malformed historical
    # document means unknown usage and cost, never a failed overview request.
    usage = case(
        (func.json_valid(Event.metadata_json),
         func.json_extract(Event.metadata_json, "$.token_usage", "$.estimated_cost"))
    )
    query = (
        select(
            ranked, Event.event_id, Event.provider, Event.model,
            Event.status.label("call_status"), usage.label("accounting"),
        )
        .outerjoin(Event, and_(Event.run_id == ranked.c.run_id, Event.event_type == "llm_call"))
        .order_by(ranked.c.started_at.desc(), ranked.c.run_id.desc())
        .execution_options(yield_per=128)
    )
    return session.execute(query).mappings()


def overview(
    session: Session, project: str | None = None,
    start_date: date | None = None, end_date: date | None = None,
) -> dict:
    """Stream narrow rows. Memory scales with model cardinality, not trace size."""
    # Filter whole runs by their UTC start before computing ranks or usage.
    runs = execution_summaries(project=project)
    scope = None
    if start_date or end_date:
        query = select(runs)
        if start_date:
            query = query.where(runs.c.started_at >= datetime.combine(start_date, time.min, timezone.utc))
        if end_date:
            query = query.where(runs.c.started_at <= datetime.combine(end_date, time.max, timezone.utc))
        runs = query.subquery()
        scope = select(runs.c.run_id)
    usage = UsageTotals()
    providers = defaultdict(UsageTotals)
    models = defaultdict(UsageTotals)
    daily = {}
    recent, slowest, largest = [], [], []
    completed = failed = incomplete = tools = failed_tools = 0
    samples = 0
    mean = p95 = None
    middle = []

    for run_id, rows in groupby(_run_rows(session, runs), key=lambda row: row.run_id):
        run = UsageTotals()
        for row in rows:
            if row.event_id is None:
                continue
            raw, estimate = json.loads(row.accounting) if row.accounting else (None, None)
            counts = extract_token_usage(raw)
            cost = recorded_cost(estimate)
            provider = (row.provider or "").strip() or None
            model = (row.model or "").strip() or None
            for bucket in (usage, providers[provider], models[provider, model], run):
                bucket.add(counts, cost, row.call_status == "failure")

        completed += row.status == "completed"
        failed += row.status == "failed"
        incomplete += row.status == "running"
        tools += row.tool_calls
        failed_tools += row.failed_tools
        samples, mean = row.samples, row.mean
        if row.rank in ((samples + 1) // 2, (samples + 2) // 2) and row.latency is not None:
            middle.append(row.latency)
        if samples >= MIN_P95_SAMPLES and row.rank == math.ceil(samples * 0.95):
            p95 = row.latency

        if len(recent) < 10:
            recent.append(row)
        if row.latency is not None:
            heapq.heappush(slowest, (row.latency, run_id, row))
            if len(slowest) > 10:
                heapq.heappop(slowest)
        if run.known_total_tokens is not None and run.calls_with_total == run.total_llm_calls:
            heapq.heappush(largest, (run.known_total_tokens, run_id, {
                "run_id": run_id, "started_at": row.started_at,
                "input_tokens": run.known_input_tokens if run.calls_with_input == run.total_llm_calls else None,
                "output_tokens": run.known_output_tokens if run.calls_with_output == run.total_llm_calls else None,
                "total_tokens": run.known_total_tokens,
            }))
            if len(largest) > 10:
                heapq.heappop(largest)

        day = row.started_at.date().isoformat()
        if day in daily or len(daily) < TREND_DAYS:
            point = daily.setdefault(day, {"sum": 0, "count": 0, "tokens": None, "runs": 0})
            point["runs"] += 1
            if row.latency is not None:
                point["sum"] += row.latency
                point["count"] += 1
            if run.known_total_tokens is not None:
                point["tokens"] = (point["tokens"] or 0) + run.known_total_tokens

    median = sum(middle) / len(middle) if middle else None
    terminal = completed + failed
    return {
        **usage.summary(),
        **EvaluationResultRepository(session).statistics(project, run_ids=scope),
        "diagnostic_counts": DiagnosticReportRepository(session).status_counts(project, run_ids=scope),
        "total_executions": terminal + incomplete,
        "successful_executions": completed,
        "failed_executions": failed,
        "incomplete_executions": incomplete,
        "success_rate": completed / terminal if terminal else None,
        "failure_rate": failed / terminal if terminal else None,
        "latency_sample_count": samples,
        "average_latency_ms": mean,
        "p95_latency_ms": p95,
        "median_latency_ms": median,
        "total_tool_calls": tools,
        "failed_tool_calls": failed_tools,
        "provider_breakdown": [
            {"provider": provider, **bucket.summary()} for provider, bucket in providers.items()
        ],
        "model_breakdown": [
            {"provider": provider, "model": model, **bucket.summary()}
            for (provider, model), bucket in models.items()
        ],
        "daily": [
            {"date": day, "runs": point["runs"], "known_total_tokens": point["tokens"],
             "average_latency_ms": point["sum"] / point["count"] if point["count"] else None}
            for day, point in sorted(daily.items())
        ],
        "recent_executions": recent,
        "highest_token_runs": [row for _, _, row in sorted(largest, reverse=True)],
        "latency_outliers": [
            row for value, _, row in sorted(slowest, reverse=True)
            if samples >= 3 and median and value >= 2 * median
        ],
    }
