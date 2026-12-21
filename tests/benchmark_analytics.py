"""Manual offline benchmark using only synthetic in-memory SQLite records."""

import os
import tracemalloc
from datetime import datetime, timedelta, timezone
from statistics import median
from time import perf_counter
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, insert
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool


def main():
    """Measure the local ASGI round trip separately from allocation tracing."""
    os.environ.update(
        DATABASE_URL="sqlite:///:memory:", PYTHON_DOTENV_DISABLED="1",
        LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_OFFLINE_MODE="true",
        LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false",
    )
    from app.api.main import app
    from app.dashboard.api_client import fetch_overview
    from app.storage.database import get_db
    from app.storage.models import Base, ExecutionEventORM

    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})

    def isolate():
        with Session(engine) as session:
            yield session

    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        batch = []
        for index in range(1000):
            run = uuid4()
            start = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=index)
            for step, kind in enumerate(("run_started", "llm_call", "tool_call", "llm_call", "run_completed")):
                llm = kind == "llm_call"
                metadata = {}
                if llm and index % 4:
                    metadata["token_usage"] = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
                    if index % 2:
                        metadata["estimated_cost"] = {"available": True, "amount_usd": "0.00002420"}
                batch.append(dict(
                    run_id=run, event_id=uuid4(), agent_name="benchmark", event_type=kind,
                    timestamp=start + timedelta(milliseconds=step * 10),
                    status="started" if step == 0 else "success",
                    duration_ms=100 + index if step == 4 else 10,
                    provider="Groq" if llm else None, model="openai/gpt-oss-20b" if llm else None,
                    input="x" * 1024, output="y" * 1024, metadata=metadata,
                ))
            if len(batch) >= 500:
                connection.execute(insert(ExecutionEventORM.__table__), batch)
                batch.clear()

    counts = {"sql": 0, "http": 0}

    @event.listens_for(engine, "before_cursor_execute")
    def trace(*args):
        counts["sql"] += 1

    app.dependency_overrides[get_db] = isolate
    try:
        with TestClient(app) as client:
            class LocalDashboard:
                def get(self, path):
                    counts["http"] += 1
                    response = client.get(path)
                    response.raise_for_status()
                    return response.json()

            dashboard = LocalDashboard()
            result = fetch_overview(dashboard)
            assert result["total_executions"] == 1000
            assert result["total_llm_calls"] == 2000
            assert result["token_usage_coverage"] == 0.75
            assert result["cost_coverage"] == 0.5
            assert result["known_total_tokens"] == 180000
            print("1000 runs, 5000 events, 2000 model calls")
            print("Known tokens / USD:", result["known_total_tokens"], result["known_estimated_cost_usd"])
            print("Usage / cost coverage:", result["token_usage_coverage"], result["cost_coverage"])
            timings = []
            for _ in range(7):
                counts.update(sql=0, http=0)
                started = perf_counter()
                result = fetch_overview(dashboard)
                timings.append((perf_counter() - started) * 1000)
                assert counts == {"sql": 3, "http": 1}
            print("Queries and dashboard requests per snapshot:", counts)
            print("Warm dashboard round trips ms:", [round(t, 2) for t in timings])
            print("Median ms:", round(median(timings), 2))
            endpoint_times = []
            for _ in range(7):
                started = perf_counter()
                response = client.get("/api/v1/analytics/overview")
                endpoint_times.append((perf_counter() - started) * 1000)
                assert response.status_code == 200
            print("Warm endpoint ms:", [round(t, 2) for t in endpoint_times])
            print("Endpoint median ms:", round(median(endpoint_times), 2))
            print("Response bytes:", len(response.content))
            tracemalloc.start()
            fetch_overview(dashboard)
            print("Peak traced Python allocations for one warm snapshot (bytes):",
                  tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()


if __name__ == "__main__":
    main()
