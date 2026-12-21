"""Integration tests for the AgentSentinel FastAPI endpoints."""

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event as sql_event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.api.main import app
from app.api.routes import agent as agent_routes
from app.diagnostics import service as diagnostic_service
from app.evaluation import service as evaluation_service
from app.diagnostics.schemas import DiagnosticFinding, DiagnosticReport
from app.evaluation.schemas import EvaluationResult
from app.monitoring.event_logger import EventLogger
from app.monitoring.schemas import ExecutionEvent
from app.storage.database import get_db
from app.storage.diagnostic_repository import DiagnosticReportRepository
from app.storage.evaluation_repository import EvaluationResultRepository
from app.storage.event_repository import ExecutionEventRepository
from app.storage.models import Base, ExecutionEventORM


@pytest.fixture
def api_engine(tmp_path: Path) -> Iterator[Engine]:
    """Create and dispose of an isolated temporary SQLite database."""
    database_path = tmp_path / "api_tests.db"
    engine = create_engine(
        f"sqlite:///{database_path}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def api_session_factory(api_engine: Engine) -> sessionmaker[Session]:
    """Create sessions bound to the temporary API test database."""
    return sessionmaker(
        bind=api_engine,
        autoflush=False,
        autocommit=False,
    )


@pytest.fixture
def db_session(api_session_factory: sessionmaker[Session]) -> Iterator[Session]:
    """Provide a session for seeding records in the temporary database."""
    with api_session_factory() as session:
        yield session


@pytest.fixture
def client(
    api_session_factory: sessionmaker[Session],
) -> Iterator[TestClient]:
    """Create a TestClient whose database dependency uses only the test DB."""
    def override_get_db() -> Iterator[Session]:
        with api_session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_db, None)


def make_event(
    run_id: UUID,
    timestamp: datetime,
    *,
    event_type: Literal[
        "run_started",
        "llm_call",
        "tool_call",
        "run_completed",
        "run_failed",
    ],
    status: Literal["started", "success", "failure"],
) -> ExecutionEvent:
    """Build a valid execution event with deterministic fields."""
    return ExecutionEvent(
        run_id=run_id,
        event_type=event_type,
        timestamp=timestamp,
        agent_name="api-test-agent",
        status=status,
        tool_name="test-tool" if event_type == "tool_call" else None,
        input={"source": "api-test"},
        output={"result": "ok"} if status == "success" else None,
        duration_ms=2_000 if event_type in {"run_completed", "run_failed"} else None,
        error="simulated failure" if event_type == "run_failed" else None,
        metadata={"test": True},
    )


def persist_execution(
    session: Session,
    run_id: UUID,
    started_at: datetime,
    *,
    terminal: bool = True,
    failed: bool = False,
) -> list[ExecutionEvent]:
    """Persist a run's start, tool call, and optional terminal event."""
    events = [
        make_event(
            run_id,
            started_at,
            event_type="run_started",
            status="started",
        ),
        make_event(
            run_id,
            started_at + timedelta(seconds=1),
            event_type="tool_call",
            status="success",
        ),
    ]
    if terminal:
        events.append(
            make_event(
                run_id,
                started_at + timedelta(seconds=2),
                event_type="run_failed" if failed else "run_completed",
                status="failure" if failed else "success",
            )
        )

    repository = ExecutionEventRepository(session)
    for event in reversed(events):
        repository.save(event)
    return events


def make_evaluation(run_id: UUID, timestamp: datetime) -> EvaluationResult:
    """Build a valid evaluation result for a run."""
    return EvaluationResult(
        run_id=run_id,
        timestamp=timestamp,
        correctness_score=0.9,
        relevance_score=0.8,
        context_relevance_score=0.7,
        hallucination_score=0.1,
        overall_score=85,
        passed=True,
        feedback="The result is supported.",
        evaluator="rule_based",
        metadata={"test": True},
    )


def make_report(
    run_id: UUID,
    timestamp: datetime,
    *,
    title: str = "Test diagnostic finding",
) -> DiagnosticReport:
    """Build a valid diagnostic report containing one finding."""
    finding = DiagnosticFinding(
        category="reliability",
        severity="medium",
        title=title,
        description="A diagnostic condition was detected.",
        evidence=["test evidence"],
        recommendation="Review the condition.",
        metadata={"test": True},
    )
    return DiagnosticReport(
        run_id=run_id,
        timestamp=timestamp,
        overall_status="warning",
        findings=[finding],
        summary="A test diagnostic report.",
        metadata={"test": True},
    )


def test_health_endpoint_returns_healthy_service(client: TestClient) -> None:
    """The health endpoint identifies AgentSentinel as healthy."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "application": "AgentSentinel",
    }


def test_agent_endpoint_returns_expected_response(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mocked agent run returns its answer and shared run identifier."""
    run_id = uuid4()

    def create_test_logger() -> EventLogger:
        return EventLogger()

    def run_test_agent(question: str, *, logger: EventLogger) -> str:
        logger.log_event(
            run_id=run_id,
            event_type="run_started",
            agent_name="api-test-agent",
            status="started",
            input={"question": question},
        )
        logger.log_event(
            run_id=run_id,
            event_type="run_completed",
            agent_name="api-test-agent",
            status="success",
            output={"answer": "A test answer."},
        )
        return "A test answer."

    monkeypatch.setattr(
        agent_routes,
        "create_production_event_logger",
        create_test_logger,
    )
    monkeypatch.setattr(agent_routes, "run_agent", run_test_agent)

    response = client.post(
        "/api/v1/agent/run",
        json={"question": "What is the test answer?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "run_id": str(run_id),
        "question": "What is the test answer?",
        "answer": "A test answer.",
        "status": "completed",
    }


@pytest.mark.parametrize("question", ["", "   ", "\t\n"])
def test_agent_endpoint_rejects_empty_questions(
    client: TestClient,
    question: str,
) -> None:
    """Empty and whitespace-only questions fail request validation."""
    response = client.post("/api/v1/agent/run", json={"question": question})

    assert response.status_code == 422


def test_agent_endpoint_rejects_questions_over_maximum_length(
    client: TestClient,
) -> None:
    """Oversized questions are rejected before agent execution."""
    response = client.post(
        "/api/v1/agent/run",
        json={"question": "q" * 4001},
    )

    assert response.status_code == 422


def test_agent_endpoint_returns_safe_error_on_execution_failure(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent errors return a generic message without exception details."""
    def fail_agent(question: str, *, logger: EventLogger) -> str:
        raise RuntimeError("sensitive provider token and stack details")

    monkeypatch.setattr(
        agent_routes,
        "create_production_event_logger",
        EventLogger,
    )
    monkeypatch.setattr(agent_routes, "run_agent", fail_agent)

    response = client.post(
        "/api/v1/agent/run",
        json={"question": "Run the mocked agent."},
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Agent execution failed."}
    assert "sensitive" not in response.text
    assert "stack details" not in response.text


def test_agent_endpoint_returns_generic_error_on_timeout(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provider timeouts do not expose exception details through the API."""
    def timeout_agent(question: str, *, logger: EventLogger) -> str:
        raise TimeoutError("provider timeout with sensitive-api-key-value")

    monkeypatch.setattr(
        agent_routes,
        "create_production_event_logger",
        EventLogger,
    )
    monkeypatch.setattr(agent_routes, "run_agent", timeout_agent)

    response = client.post(
        "/api/v1/agent/run",
        json={"question": "Run the mocked agent."},
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Agent execution failed."}
    assert "sensitive-api-key-value" not in response.text


def test_execution_list_groups_paginates_and_sorts_newest_first(
    client: TestClient,
    db_session: Session,
) -> None:
    """Execution listing paginates distinct runs in newest-first order."""
    base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
    oldest_run_id, middle_run_id, newest_run_id = uuid4(), uuid4(), uuid4()
    persist_execution(db_session, oldest_run_id, base_time)
    persist_execution(
        db_session,
        middle_run_id,
        base_time + timedelta(minutes=1),
        failed=True,
    )
    persist_execution(
        db_session,
        newest_run_id,
        base_time + timedelta(minutes=2),
        terminal=False,
    )

    first_page = client.get("/api/v1/executions", params={"limit": 2})

    assert first_page.status_code == 200
    payload = first_page.json()
    assert payload["total"] == 3
    assert payload["limit"] == 2
    assert payload["offset"] == 0
    assert [item["run_id"] for item in payload["items"]] == [
        str(newest_run_id),
        str(middle_run_id),
    ]
    assert [item["status"] for item in payload["items"]] == ["running", "failed"]
    assert [item["total_events"] for item in payload["items"]] == [2, 3]

    second_page = client.get(
        "/api/v1/executions",
        params={"limit": 2, "offset": 2},
    )
    assert second_page.status_code == 200
    assert [item["run_id"] for item in second_page.json()["items"]] == [
        str(oldest_run_id)
    ]


def test_execution_detail_and_events_are_chronological(
    client: TestClient,
    db_session: Session,
) -> None:
    """Execution detail and events endpoints return events chronologically."""
    run_id = uuid4()
    started_at = datetime(2026, 2, 1, tzinfo=timezone.utc)
    expected_events = persist_execution(db_session, run_id, started_at)
    usage_event = ExecutionEvent(
        run_id=run_id,
        event_type="llm_call",
        timestamp=started_at + timedelta(milliseconds=500),
        agent_name="api-test-agent",
        provider="Groq",
        model="configured-model",
        status="success",
        duration_ms=120,
        metadata={
            "token_usage": {
                "available": True,
                "input_tokens": 11,
                "output_tokens": 7,
                "total_tokens": 18,
            },
            "estimated_cost": {
                "available": True,
                "amount_usd": "0.000092000000",
                "currency": "USD",
                "pricing_version": "test-version",
            },
        },
    )
    ExecutionEventRepository(db_session).save(usage_event)
    expected_events.insert(1, usage_event)

    detail = client.get(f"/api/v1/executions/{run_id}")
    event_list = client.get(f"/api/v1/executions/{run_id}/events")

    assert detail.status_code == 200
    detail_payload = detail.json()
    assert detail_payload["summary"]["run_id"] == str(run_id)
    assert detail_payload["summary"]["status"] == "completed"
    assert detail_payload["summary"]["total_events"] == 4
    expected_ids = [str(event.event_id) for event in expected_events]
    assert [event["event_id"] for event in detail_payload["events"]] == expected_ids
    assert detail_payload["events"][1]["metadata"]["token_usage"] == {
        "available": True,
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }
    assert detail_payload["events"][1]["metadata"]["estimated_cost"][
        "pricing_version"
    ] == "test-version"

    assert event_list.status_code == 200
    assert event_list.json()["run_id"] == str(run_id)
    assert [event["event_id"] for event in event_list.json()["events"]] == expected_ids
    assert event_list.json()["events"][1]["metadata"]["token_usage"] == {
        "available": True,
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }
    assert event_list.json()["events"][1]["metadata"]["estimated_cost"][
        "amount_usd"
    ] == "0.000092000000"


def test_nonexistent_execution_returns_404(client: TestClient) -> None:
    """Unknown execution IDs return 404."""
    run_id = uuid4()

    response = client.get(f"/api/v1/executions/{run_id}")
    assert response.status_code == 404

    events_response = client.get(
        f"/api/v1/executions/{run_id}/events"
    )
    assert events_response.status_code == 404


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
    ],
)
def test_execution_list_rejects_invalid_pagination(
    client: TestClient,
    params: dict[str, int],
) -> None:
    """Execution pagination validates limit and offset bounds."""
    response = client.get("/api/v1/executions", params=params)

    assert response.status_code == 422


def test_evaluation_list_is_paginated_and_newest_first(
    client: TestClient,
    db_session: Session,
) -> None:
    """Evaluation listing returns newest results first with pagination."""
    base_time = datetime(2026, 3, 1, tzinfo=timezone.utc)
    results = [
        make_evaluation(uuid4(), base_time + timedelta(minutes=index))
        for index in range(3)
    ]
    repository = EvaluationResultRepository(db_session)
    for result in results:
        repository.save(result)

    first_page = client.get("/api/v1/evaluations", params={"limit": 2})

    assert first_page.status_code == 200
    payload = first_page.json()
    assert payload["total"] == 3
    assert payload["limit"] == 2
    assert payload["offset"] == 0
    assert [item["evaluation_id"] for item in payload["items"]] == [
        str(results[2].evaluation_id),
        str(results[1].evaluation_id),
    ]

    second_page = client.get(
        "/api/v1/evaluations",
        params={"limit": 2, "offset": 2},
    )
    assert [item["evaluation_id"] for item in second_page.json()["items"]] == [
        str(results[0].evaluation_id)
    ]


def test_create_evaluation_endpoint_persists_result_and_supports_history(
    client: TestClient,
    db_session: Session,
) -> None:
    run_id = uuid4()
    persist_execution(db_session, run_id, datetime(2026, 3, 10, tzinfo=timezone.utc))
    request = {
        "question": "What is the capital of France?",
        "answer": "Paris",
        "reference_answer": "Paris",
        "context": "Paris is the capital of France.",
    }

    first = client.post(
        f"/api/v1/executions/{run_id}/evaluations",
        json=request,
    )
    second = client.post(
        f"/api/v1/executions/{run_id}/evaluations",
        json=request,
    )
    history = client.get(f"/api/v1/executions/{run_id}/evaluations")

    assert first.status_code == 201
    assert first.json()["evaluator"] == "rule_based"
    assert first.json()["run_id"] == str(run_id)
    assert first.json()["correctness_score"] == 1
    assert second.status_code == 201
    assert second.json()["evaluation_id"] != first.json()["evaluation_id"]
    assert len(history.json()) == 2


def test_create_evaluation_endpoint_rejects_unknown_run_and_invalid_input(
    client: TestClient,
) -> None:
    unknown_run = uuid4()
    missing_run_response = client.post(
        f"/api/v1/executions/{unknown_run}/evaluations",
        json={"question": "Question", "answer": "Answer"},
    )
    invalid_input_response = client.post(
        f"/api/v1/executions/{unknown_run}/evaluations",
        json={"question": " ", "answer": "Answer"},
    )

    assert missing_run_response.status_code == 404
    assert missing_run_response.json() == {"detail": "Execution not found."}
    assert invalid_input_response.status_code == 422


def test_create_evaluation_endpoint_supports_mocked_llm_judge(
    client: TestClient,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = uuid4()
    persist_execution(db_session, run_id, datetime(2026, 3, 11, tzinfo=timezone.utc))
    judge_calls: list[UUID] = []

    class MockJudge:
        def evaluate(
            self,
            question: str,
            answer: str,
            run_id: UUID,
            reference_answer: str | None = None,
            context: str | None = None,
        ) -> EvaluationResult:
            judge_calls.append(run_id)
            return EvaluationResult(
                run_id=run_id,
                correctness_score=0.8,
                relevance_score=0.8,
                hallucination_score=0.1,
                overall_score=83,
                passed=True,
                evaluator="llm_judge",
                feedback="Mocked result.",
            )

    monkeypatch.setattr(evaluation_service, "LLMJudge", MockJudge)
    response = client.post(
        f"/api/v1/executions/{run_id}/evaluations",
        json={
            "question": "Question",
            "answer": "Answer",
            "evaluator": "llm_judge",
        },
    )

    assert response.status_code == 201
    assert response.json()["evaluator"] == "llm_judge"
    assert judge_calls == [run_id]


def test_create_evaluation_endpoint_hides_llm_configuration_details(
    client: TestClient,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    run_id = uuid4()
    persist_execution(db_session, run_id, datetime(2026, 3, 12, tzinfo=timezone.utc))

    def fail_configuration() -> None:
        raise ValueError("provider key must not be returned")

    monkeypatch.setattr(evaluation_service, "LLMJudge", fail_configuration)
    response = client.post(
        f"/api/v1/executions/{run_id}/evaluations",
        json={
            "question": "Question",
            "answer": "Answer",
            "evaluator": "llm_judge",
        },
    )

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail.startswith("The configured LLM judge is unavailable.")
    assert "Correlation ID: " in detail
    assert "provider key" not in response.text
    assert "ValueError" in caplog.text
    assert "provider key must not be returned" not in caplog.text


def test_create_evaluation_endpoint_hides_llm_execution_errors(
    client: TestClient,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    run_id = uuid4()
    persist_execution(db_session, run_id, datetime(2026, 3, 13, tzinfo=timezone.utc))

    class FailingJudge:
        def evaluate(
            self,
            question: str,
            answer: str,
            run_id: UUID,
            reference_answer: str | None = None,
            context: str | None = None,
        ) -> EvaluationResult:
            raise RuntimeError("unredacted provider credential")

    monkeypatch.setattr(evaluation_service, "LLMJudge", FailingJudge)
    response = client.post(
        f"/api/v1/executions/{run_id}/evaluations",
        json={
            "question": "Question",
            "answer": "Answer",
            "evaluator": "llm_judge",
        },
    )

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail.startswith("Evaluation could not be completed.")
    assert "Correlation ID: " in detail
    assert "credential" not in response.text
    assert "RuntimeError" in caplog.text
    assert "unredacted provider credential" not in caplog.text


def test_create_evaluation_endpoint_hides_persistence_errors(
    client: TestClient,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    run_id = uuid4()
    persist_execution(db_session, run_id, datetime(2026, 3, 14, tzinfo=timezone.utc))

    def fail_save(
        self: EvaluationResultRepository,
        result: EvaluationResult,
    ) -> EvaluationResult:
        raise RuntimeError("sensitive database credential")

    monkeypatch.setattr(
        evaluation_service.EvaluationResultRepository,
        "save",
        fail_save,
    )
    response = client.post(
        f"/api/v1/executions/{run_id}/evaluations",
        json={"question": "Question", "answer": "Answer"},
    )

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail.startswith("Evaluation result could not be saved.")
    assert "Correlation ID: " in detail
    assert "credential" not in response.text
    assert "RuntimeError" in caplog.text
    assert "sensitive database credential" not in caplog.text


def test_get_evaluation_by_id_and_unknown_id(
    client: TestClient,
    db_session: Session,
) -> None:
    """Evaluation detail returns a stored result and 404 for an unknown ID."""
    result = make_evaluation(uuid4(), datetime(2026, 3, 1, tzinfo=timezone.utc))
    EvaluationResultRepository(db_session).save(result)

    response = client.get(f"/api/v1/evaluations/{result.evaluation_id}")
    missing = client.get(f"/api/v1/evaluations/{uuid4()}")

    assert response.status_code == 200
    assert response.json()["evaluation_id"] == str(result.evaluation_id)
    assert response.json()["run_id"] == str(result.run_id)
    assert response.json()["evaluator"] == result.evaluator
    assert missing.status_code == 404


def test_execution_evaluations_and_execution_existence(
    client: TestClient,
    db_session: Session,
) -> None:
    """Run evaluations are returned, empty when absent, and 404 for unknown runs."""
    base_time = datetime(2026, 4, 1, tzinfo=timezone.utc)
    run_id = uuid4()
    no_evaluation_run_id = uuid4()
    persist_execution(db_session, run_id, base_time)
    persist_execution(
        db_session,
        no_evaluation_run_id,
        base_time + timedelta(minutes=1),
    )
    results = [
        make_evaluation(run_id, base_time + timedelta(minutes=2)),
        make_evaluation(run_id, base_time + timedelta(minutes=3)),
    ]
    repository = EvaluationResultRepository(db_session)
    for result in results:
        repository.save(result)

    response = client.get(f"/api/v1/executions/{run_id}/evaluations")
    empty = client.get(
        f"/api/v1/executions/{no_evaluation_run_id}/evaluations"
    )
    missing = client.get(f"/api/v1/executions/{uuid4()}/evaluations")

    assert response.status_code == 200
    assert [item["evaluation_id"] for item in response.json()] == [
        str(result.evaluation_id) for result in results
    ]
    assert empty.status_code == 200
    assert empty.json() == []
    assert missing.status_code == 404


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
    ],
)
def test_evaluation_list_rejects_invalid_pagination(
    client: TestClient,
    params: dict[str, int],
) -> None:
    """Evaluation pagination validates limit and offset bounds."""
    response = client.get("/api/v1/evaluations", params=params)

    assert response.status_code == 422


def test_diagnostic_list_is_paginated_and_newest_first(
    client: TestClient,
    db_session: Session,
) -> None:
    """Diagnostic listing returns newest reports first with pagination."""
    base_time = datetime(2026, 5, 1, tzinfo=timezone.utc)
    reports = [
        make_report(uuid4(), base_time + timedelta(minutes=index))
        for index in range(3)
    ]
    repository = DiagnosticReportRepository(db_session)
    for report in reports:
        repository.save(report)

    first_page = client.get("/api/v1/diagnostics", params={"limit": 2})

    assert first_page.status_code == 200
    payload = first_page.json()
    assert payload["total"] == 3
    assert payload["limit"] == 2
    assert payload["offset"] == 0
    assert [item["report_id"] for item in payload["items"]] == [
        str(reports[2].report_id),
        str(reports[1].report_id),
    ]

    second_page = client.get(
        "/api/v1/diagnostics",
        params={"limit": 2, "offset": 2},
    )
    assert [item["report_id"] for item in second_page.json()["items"]] == [
        str(reports[0].report_id)
    ]


def test_get_diagnostic_report_includes_findings_and_unknown_id(
    client: TestClient,
    db_session: Session,
) -> None:
    """Report detail includes its nested findings and missing reports return 404."""
    report = make_report(
        uuid4(),
        datetime(2026, 5, 1, tzinfo=timezone.utc),
        title="Nested API finding",
    )
    DiagnosticReportRepository(db_session).save(report)

    response = client.get(f"/api/v1/diagnostics/{report.report_id}")
    missing = client.get(f"/api/v1/diagnostics/{uuid4()}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["report_id"] == str(report.report_id)
    assert payload["run_id"] == str(report.run_id)
    assert len(payload["findings"]) == 1
    assert payload["findings"][0]["finding_id"] == str(
        report.findings[0].finding_id
    )
    assert payload["findings"][0]["title"] == "Nested API finding"
    assert missing.status_code == 404


def test_execution_diagnostic_reports_and_execution_existence(
    client: TestClient,
    db_session: Session,
) -> None:
    """Run reports are returned, empty when absent, and 404 for unknown runs."""
    base_time = datetime(2026, 6, 1, tzinfo=timezone.utc)
    run_id = uuid4()
    no_report_run_id = uuid4()
    persist_execution(db_session, run_id, base_time)
    persist_execution(
        db_session,
        no_report_run_id,
        base_time + timedelta(minutes=1),
    )
    reports = [
        make_report(run_id, base_time + timedelta(minutes=2)),
        make_report(run_id, base_time + timedelta(minutes=3)),
    ]
    repository = DiagnosticReportRepository(db_session)
    for report in reports:
        repository.save(report)

    response = client.get(f"/api/v1/executions/{run_id}/diagnostics")
    empty = client.get(f"/api/v1/executions/{no_report_run_id}/diagnostics")
    missing = client.get(f"/api/v1/executions/{uuid4()}/diagnostics")

    assert response.status_code == 200
    assert [item["report_id"] for item in response.json()] == [
        str(report.report_id) for report in reports
    ]
    assert empty.status_code == 200
    assert empty.json() == []
    assert missing.status_code == 404


def test_create_diagnostic_endpoint_persists_report_without_evaluation(
    client: TestClient,
    db_session: Session,
) -> None:
    run_id = uuid4()
    persist_execution(
        db_session,
        run_id,
        datetime(2026, 6, 10, tzinfo=timezone.utc),
        failed=True,
    )

    first = client.post(f"/api/v1/executions/{run_id}/diagnostics")
    second = client.post(f"/api/v1/executions/{run_id}/diagnostics")
    history = client.get(f"/api/v1/executions/{run_id}/diagnostics")

    assert first.status_code == 201
    assert first.json()["overall_status"] == "critical"
    assert first.json()["run_id"] == str(run_id)
    assert any(
        finding["category"] == "run_failure"
        for finding in first.json()["findings"]
    )
    assert second.status_code == 201
    assert second.json()["report_id"] != first.json()["report_id"]
    assert len(history.json()) == 2


def test_create_diagnostic_endpoint_rejects_unknown_run(
    client: TestClient,
) -> None:
    response = client.post(f"/api/v1/executions/{uuid4()}/diagnostics")

    assert response.status_code == 404
    assert response.json() == {"detail": "Execution not found."}


def test_create_diagnostic_endpoint_hides_internal_error_and_returns_correlation_id(
    client: TestClient,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    run_id = uuid4()
    persist_execution(
        db_session,
        run_id,
        datetime(2026, 6, 11, tzinfo=timezone.utc),
        failed=True,
    )

    def fail_diagnosis(self: object, *args: object, **kwargs: object) -> None:
        raise RuntimeError("api_key=sk-12345678901234567890")

    monkeypatch.setattr(
        diagnostic_service.RuleBasedDiagnosticEngine,
        "diagnose",
        fail_diagnosis,
    )
    response = client.post(f"/api/v1/executions/{run_id}/diagnostics")

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail.startswith("Diagnostics could not be completed.")
    assert "Correlation ID: " in detail
    assert "sk-12345678901234567890" not in response.text
    assert "RuntimeError" in caplog.text
    assert "sk-12345678901234567890" not in caplog.text


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
    ],
)
def test_diagnostic_list_rejects_invalid_pagination(
    client: TestClient,
    params: dict[str, int],
) -> None:
    """Diagnostic pagination validates limit and offset bounds."""
    response = client.get("/api/v1/diagnostics", params=params)

    assert response.status_code == 422

def test_empty_analytics(client: TestClient) -> None:
    response = client.get("/api/v1/analytics/overview")
    assert response.status_code == 200
    data = response.json()
    for key in ("total_executions", "total_llm_calls", "total_tool_calls", "latency_sample_count"):
        assert data[key] == 0
    for key in ("failure_rate", "success_rate", "average_latency_ms", "p95_latency_ms",
                "known_total_tokens", "known_estimated_cost_usd", "cost_coverage", "token_usage_coverage"):
        assert data[key] is None
    assert data["model_breakdown"] == data["daily"] == data["recent_executions"] == []


def test_analytics_partial_usage_recovery_and_filters(client, db_session):
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    completed, failed, incomplete = uuid4(), uuid4(), uuid4()
    persist_execution(db_session, completed, start)
    persist_execution(db_session, failed, start, failed=True)
    persist_execution(db_session, incomplete, start, terminal=False)
    events = ExecutionEventRepository(db_session)
    for run_id, provider, model, status, metadata in [
        (completed, "Groq", "m1", "success", {
            "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "estimated_cost": {"available": True, "amount_usd": "0"},
        }),
        (completed, "OpenAI", "m2", "success", {
            "token_usage": {"input_tokens": 10, "output_tokens": 7},
            "estimated_cost": {"available": True, "amount_usd": "0.000000170000"},
        }),
        (failed, "Groq", "m1", "failure", {}),
        (incomplete, "Groq", "m1", "success", {
            "token_usage": {"input_tokens": 5, "output_tokens": False, "total_tokens": -1},
            "estimated_cost": {"available": True, "amount_usd": "NaN"},
        }),
    ]:
        events.save(ExecutionEvent(
            run_id=run_id, event_type="llm_call", timestamp=start + timedelta(milliseconds=500),
            status=status, agent_name="agent", provider=provider, model=model, metadata=metadata,
        ))
    events.save(make_event(completed, start, event_type="tool_call", status="failure"))
    data = client.get("/api/v1/analytics/overview").json()
    assert data["total_executions"] == 3
    assert data["successful_executions"] == data["failed_executions"] == data["incomplete_executions"] == 1
    assert data["success_rate"] == data["failure_rate"] == 0.5
    assert data["total_llm_calls"] == data["total_tool_calls"] == 4
    assert data["failed_llm_calls"] == data["failed_tool_calls"] == 1
    assert data["known_input_tokens"] == 15
    assert data["known_output_tokens"] == 7
    assert data["known_total_tokens"] == 17
    assert data["token_usage_coverage"] == data["cost_coverage"] == 0.5
    assert data["calls_with_input"] == 3
    assert float(data["known_estimated_cost_usd"]) == pytest.approx(0.00000017)
    assert data["average_latency_ms"] == 2000
    assert data["latency_sample_count"] == 2
    assert data["highest_token_runs"][0]["total_tokens"] == 17
    assert len(data["provider_breakdown"]) == len(data["model_breakdown"]) == 2
    groq = next(item for item in data["provider_breakdown"] if item["provider"] == "Groq")
    assert groq["total_llm_calls"] == 3
    assert groq["known_total_tokens"] == 0
    assert float(groq["known_estimated_cost_usd"]) == 0
    assert groq["cost_coverage"] == pytest.approx(1 / 3)

    for status, target in [("failed", failed), ("completed", completed), ("incomplete", incomplete)]:
        page = client.get("/api/v1/executions", params={"status": status, "provider": "groq"}).json()
        assert page["total"] == 1
        assert page["items"][0]["run_id"] == str(target)
    page = client.get("/api/v1/executions?model=m2&provider=Groq").json()
    assert page["total"] == 0
    page = client.get("/api/v1/executions?model=m2").json()
    assert page["total"] == 1 and page["items"][0]["total_events"] == 6
    page = client.get("/api/v1/executions?model=m2&offset=2").json()
    assert page["total"] == 1 and page["items"] == []
    assert client.get("/api/v1/executions?status=bogus").status_code == 422


def test_latency_and_query_bounds(client, db_session, api_engine):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    statements = []

    def trace(connection, cursor, statement, parameters, context, many):
        statements.append(statement.lower())

    sql_event.listen(api_engine, "before_cursor_execute", trace)
    try:
        for count in range(1, 22):
            run_id = uuid4()
            db_session.add(ExecutionEventORM(
                event_id=uuid4(), run_id=run_id, agent_name="test", timestamp=start,
                event_type="run_completed", status="success",
                duration_ms=None if count == 21 else (count - 1) * 100,
            ))
            db_session.commit()
            if count not in (1, 19, 20, 21):
                continue
            statements.clear()
            data = client.get("/api/v1/analytics/overview").json()
            assert len(statements) == 3
            assert all("execution_events.input" not in sql and "execution_events.output" not in sql
                       and "execution_events.error" not in sql for sql in statements)
            assert data["latency_sample_count"] == min(20, count)
            assert data["average_latency_ms"] == (min(20, count) - 1) * 50
            assert data["p95_latency_ms"] == (1800 if count >= 20 else None)
            if count >= 20:
                assert data["median_latency_ms"] == 950
                assert [run["duration_ms"] for run in data["latency_outliers"]] == [1900]
            statements.clear()
            first = client.get("/api/v1/executions?limit=1").json()
            assert len(statements) <= 2
            assert first["total"] == count
            assert len(first["items"]) == 1
            # Only SQLite's project extraction may reference metadata. No JSON
            # document or input/output payload may appear in the projection.
            for sql in statements:
                projected = sql.replace("json_valid(execution_events.metadata)", "").replace(
                    "json_extract(execution_events.metadata,", ""
                )
                assert "execution_events.metadata" not in projected
                assert "execution_events.input" not in sql and "execution_events.output" not in sql
            assert first == client.get("/api/v1/executions?limit=1").json()
    finally:
        sql_event.remove(api_engine, "before_cursor_execute", trace)


def test_terminal_duration_is_last_known_not_largest(client, db_session):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    run_id = uuid4()
    for index, duration in enumerate([12000, 0, None]):
        record = make_event(run_id, start + timedelta(seconds=index),
                            event_type="run_completed", status="success")
        record.duration_ms = duration
        ExecutionEventRepository(db_session).save(record)
    assert client.get("/api/v1/analytics/overview").json()["average_latency_ms"] == 0
    assert client.get("/api/v1/executions").json()["items"][0]["duration_ms"] == 0
    assert client.get(f"/api/v1/executions/{run_id}").json()["summary"]["duration_ms"] == 0


def test_real_graph_to_history_and_analytics(client, api_session_factory, monkeypatch):
    """Exercise the deployed logging path with an offline model and temporary sink."""
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from app.agent import graph
    from app.agent.model_factory import ChatModelSelection
    from app.storage import event_sink

    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr(event_sink, "SessionLocal", api_session_factory)
    responses = iter([
        AIMessage(content="", tool_calls=[
            {"id": "calculator-1", "name": "calculator", "args": {"expression": "3/0"}}
        ], usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}),
        AIMessage(content="Division by zero is undefined.", response_metadata={
            "token_usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
        }),
    ])
    selection = ChatModelSelection(RunnableLambda(lambda messages: next(responses)),
                                   "Groq", "openai/gpt-oss-20b")
    monkeypatch.setattr(graph, "create_chat_model", lambda tools: selection)
    result = client.post("/api/v1/agent/run", json={"question": "Calculate 3/0"})
    assert result.status_code == 200
    run = result.json()
    detail = client.get(f"/api/v1/executions/{run['run_id']}").json()
    assert detail["summary"]["status"] == "completed"
    assert [e["event_type"] for e in detail["events"]] == [
        "run_started", "llm_call", "tool_call", "llm_call", "run_completed",
    ]
    assert detail["events"][2]["status"] == "failure"
    assert detail["events"][2]["metadata"]["duration_scope"] == "individual"
    failure = detail["events"][2]
    assert failure["metadata"]["error_category"] == "division_by_zero"
    assert "division by zero" in failure["error"] and failure["output"] is None
    path = f"/api/v1/executions/{run['run_id']}/diagnostics"
    report = client.post(path).json()
    finding = next(f for f in report["findings"] if f["category"] == "tool_failure")
    assert finding["metadata"]["error_category"] == "division_by_zero"
    assert "denominator" in finding["recommendation"] and "zero" in finding["likely_cause"]
    assert client.get(path).json() == [report]
    snapshot = client.get("/api/v1/analytics/overview").json()
    assert snapshot["known_total_tokens"] == 37
    assert snapshot["token_usage_coverage"] == 1
    assert snapshot["success_rate"] == 1
    assert snapshot["failed_tool_calls"] == 1
    assert snapshot["total_llm_calls"] == 2


def test_history_pages_keep_global_statistics(client, db_session):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for passed in (True, False, None):
        result = make_evaluation(uuid4(), start)
        result.passed = passed
        result.overall_score = 80 if passed else None
        EvaluationResultRepository(db_session).save(result)
    page = client.get("/api/v1/evaluations?status=unknown&evaluator=rule_based").json()
    assert page["total"] == 1 and page["items"][0]["passed"] is None
    assert page["evaluation_count"] == 3 and page["pass_rate"] == 0.5
    assert page["evaluation_averages"]["overall_score"] == 80
    for status in ("healthy", "critical", "critical"):
        report = make_report(uuid4(), start)
        report.overall_status = status
        DiagnosticReportRepository(db_session).save(report)
    page = client.get("/api/v1/diagnostics?status=critical&limit=1").json()
    assert page["total"] == 2 and len(page["items"]) == 1
    assert page["status_counts"] == {"healthy": 1, "critical": 2, "warning": 0}


def test_old_malformed_accounting_and_durations_do_not_break_metrics(client, db_session):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    run_id = uuid4()
    for kind in ("llm_call", "run_completed"):
        db_session.add(ExecutionEventORM(
            event_id=uuid4(), run_id=run_id, agent_name="test", timestamp=start,
            event_type=kind, status="success", duration_ms=-5,
            metadata_json={"token_usage": "invalid", "estimated_cost": {"available": True, "amount_usd": -1}},
        ))
    db_session.commit()
    data = client.get("/api/v1/analytics/overview").json()
    assert data["average_latency_ms"] is None
    assert data["known_total_tokens"] is data["known_estimated_cost_usd"] is None
    assert data["cost_coverage"] == data["token_usage_coverage"] == 0
    assert client.get(f"/api/v1/executions/{run_id}").json()["summary"]["duration_ms"] is None


def test_agent_response_reports_incomplete_monitoring(client, monkeypatch, caplog):
    from langchain_core.messages import AIMessage
    from app.agent import graph
    from app.storage.event_sink import SQLAlchemyEventSink

    def unavailable(self, event):
        raise RuntimeError("private database failure details")

    monkeypatch.setattr(SQLAlchemyEventSink, "write_event", unavailable)
    monkeypatch.setattr(graph.agent, "invoke", lambda *a, **kw: {"messages": [AIMessage(content="OK")]})
    response = client.post("/api/v1/agent/run", json={"question": "Hello"})
    assert response.status_code == 200
    assert response.json()["monitoring_complete"] is False
    assert response.json()["answer"] == "OK"
    assert "Event persistence failed" in caplog.text
    assert "private database failure details" not in response.text + caplog.text


GROQ_ID = "groq/openai/gpt-oss-20b"
GEMINI_ID = "gemini/gemini-3.5-flash-lite"


@pytest.fixture
def offline_models(monkeypatch, api_session_factory):
    """Use the installed LiteLLM adapter with an offline SDK boundary and isolated sink."""
    import litellm
    from app.storage import event_sink

    monkeypatch.setattr(event_sink, "SessionLocal", api_session_factory)
    monkeypatch.setenv("AGENTSENTINEL_LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_API_KEY", "offline-groq")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-google")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = []

    def complete(**params):
        calls.append(params)
        return {"choices": [{"message": {"role": "assistant", "content": "Answer"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}

    monkeypatch.setattr(litellm, "completion", complete)
    return calls, complete


def test_model_discovery_and_request_isolation(client, offline_models):
    calls, _ = offline_models
    response = client.get("/api/v1/models")
    assert response.status_code == 200 and not calls
    assert "offline-" not in response.text and "API_KEY" not in response.text
    models = {entry["id"]: entry for entry in response.json()["models"]}
    assert models[GROQ_ID]["is_default"] and models[GEMINI_ID]["configured"]
    assert not models["openai/gpt-4.1-mini"]["configured"]
    for spec in ({"provider": "Gemini", "model": GEMINI_ID}, {},
                 {"provider": "groq", "model": "openai/gpt-oss-20b"}):
        result = client.post("/api/v1/agent/run", json={"question": "Hello", **spec})
        assert result.status_code == 200 and result.json()["answer"] == "Answer"
    assert [c["model"] for c in calls] == [GEMINI_ID, GROQ_ID, GROQ_ID]
    assert [c["api_key"] for c in calls] == ["offline-google", "offline-groq", "offline-groq"]


def test_unsupported_or_duplicate_selections_do_not_start_runs(client, offline_models):
    calls, _ = offline_models
    for models in ([GROQ_ID], [GROQ_ID, GROQ_ID], [GROQ_ID, "other/model"],
                   [GROQ_ID, GEMINI_ID, GROQ_ID]):
        response = client.post("/api/v1/agent/compare", json={"question": "Hi", "models": models})
        assert response.status_code == 422
    for spec in ({"provider": "groq", "model": GEMINI_ID}, {"model": "unlisted"},
                 {"provider": "gemini"}):
        assert client.post("/api/v1/agent/run", json={"question": "Hi", **spec}).status_code == 422
    assert client.get("/api/v1/executions").json()["total"] == 0
    assert not calls


def test_compare_real_adapter_tools_and_monitoring(client, offline_models, monkeypatch):
    import litellm
    from decimal import Decimal

    calls, complete = offline_models

    def tool_then_answer(**params):
        if params["model"] == GEMINI_ID and len(params["messages"]) == 2:
            calls.append(params)
            return {
                "choices": [{"finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": "", "tool_calls": [{
                        "type": "function", "id": "first",
                        "function": {"name": "calculator", "arguments": '{"expression":"1+2"}'},
                        "provider_specific_fields": {"thought_signature": "test-signature"},
                    }],
                }}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            }
        return complete(**params)

    monkeypatch.setattr(litellm, "completion", tool_then_answer)
    result = client.post("/api/v1/agent/compare", json={
        "question": "Calculate 1+2", "models": [GEMINI_ID, GROQ_ID],
    })
    assert result.status_code == 200
    first, second = result.json()["results"]
    assert [c["model"] for c in calls] == [GEMINI_ID, GEMINI_ID, GROQ_ID]
    assert all(len(c["tools"]) == 3 for c in calls)
    signed = calls[1]["messages"][-2]["tool_calls"][0]
    assert signed["provider_specific_fields"]["thought_signature"] == "test-signature"
    assert calls[1]["messages"][-1]["content"] == "1+2 = 3"
    assert len(calls[2]["messages"]) == 2
    assert first["run_id"] != second["run_id"]
    assert first["provider"] == "Gemini" and second["provider"] == "Groq"
    assert (first["input_tokens"], first["output_tokens"], first["total_tokens"]) == (15, 3, 18)
    assert second["total_tokens"] == 12
    assert Decimal(first["estimated_cost_usd"]) == Decimal("0.000012")
    assert Decimal(second["estimated_cost_usd"]) == Decimal("0.00000242")
    for item in (first, second):
        assert item["status"] == "completed" and item["monitoring_complete"]
        assert item["error"] is None and item["answer"] == "Answer"
        saved = client.get("/api/v1/executions/" + item["run_id"]).json()
        assert item["duration_ms"] == saved["summary"]["duration_ms"] >= 0
    snapshot = client.get("/api/v1/analytics/overview").json()
    assert snapshot["known_total_tokens"] == 30 and snapshot["total_llm_calls"] == 3
    assert snapshot["evaluation_count"] == 0
    assert "test-signature" not in result.text


@pytest.mark.parametrize("failure", ["missing", "exception"])
def test_compare_failure_preserves_both_traces(client, offline_models, monkeypatch, failure):
    import litellm

    calls, complete = offline_models
    if failure == "missing":
        monkeypatch.delenv("GROQ_API_KEY")
    else:
        def fail_first(**params):
            if params["model"] == GROQ_ID:
                raise RuntimeError("private error details")
            return complete(**params)
        monkeypatch.setattr(litellm, "completion", fail_first)
    response = client.post("/api/v1/agent/compare", json={
        "question": "Hello", "models": [GROQ_ID, GEMINI_ID],
    })
    assert response.status_code == 200 and "private" not in response.text
    failed, ok = response.json()["results"]
    assert failed["error"] and failed["answer"] is None and failed["status"] == "failed"
    assert failed["duration_ms"] >= 0 and failed["estimated_cost_usd"] is None
    assert ok["status"] == "completed" and ok["total_tokens"] == 12
    history = client.get("/api/v1/executions").json()
    assert {r["run_id"]: r["status"] for r in history["items"]} == {
        failed["run_id"]: "failed", ok["run_id"]: "completed",
    }
    detail = client.get("/api/v1/executions/" + failed["run_id"])
    assert "private" not in detail.text and "offline-" not in detail.text
    assert detail.json()["events"][1]["status"] == "failure"
    assert len(calls) == 1


def test_compare_missing_usage_and_true_zero(client, offline_models, monkeypatch):
    import litellm

    def reply(**params):
        usage = {"prompt_tokens": 5} if params["model"] == GROQ_ID else {
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        }
        return {"choices": [{"message": {"role": "assistant", "content": "OK"}}], "usage": usage}

    monkeypatch.setattr(litellm, "completion", reply)
    response = client.post("/api/v1/agent/compare", json={
        "question": "Hi", "models": [GROQ_ID, GEMINI_ID],
    })
    partial, zero = response.json()["results"]
    assert partial["input_tokens"] == 5
    assert partial["output_tokens"] is partial["total_tokens"] is partial["estimated_cost_usd"] is None
    assert zero["total_tokens"] == 0 and float(zero["estimated_cost_usd"]) == 0


INGEST = "/api/v1/ingest/events"


@pytest.fixture
def sdk_run(monkeypatch):
    """Generate a genuine SDK payload, intercepting the transport before it leaves the test."""
    import json
    from sdk import agentsentinel

    key = "synthetic-ingestion-key"
    monkeypatch.setenv("AGENTSENTINEL_INGEST_API_KEY", key)
    sent = []
    monkeypatch.setattr(agentsentinel, "_send", lambda endpoint, token, body: sent.append(json.loads(body)))

    @agentsentinel.monitor(project="NEXORA", endpoint="https://example.invalid")
    def research(question):
        agentsentinel.record_llm(provider="Groq", model="openai/gpt-oss-20b", duration_ms=9,
                                 input_tokens=10, output_tokens=2)
        agentsentinel.record_tool("lookup", duration_ms=0, success=False)
        return "private answer"

    research("private input")
    return sent[0], {"X-API-Key": key}


def test_ingestion_auth_size_and_validation(client, sdk_run, monkeypatch):
    from copy import deepcopy

    batch, headers = sdk_run
    assert client.post(INGEST, json=batch).status_code == 401
    assert client.post(INGEST, json=batch, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post(INGEST, headers=headers, content=b"no content type").status_code == 415
    json_headers = {**headers, "Content-Type": "application/json"}
    chunks = iter([b"x" * 32768, b"x" * 32769])
    assert client.post(INGEST, headers=json_headers, content=chunks).status_code == 413
    assert client.post(INGEST, headers=json_headers, content=b"{").status_code == 422
    for update in ({"input_tokens": -1}, {"total_tokens": True}, {"duration_ms": -0.1},
                   {"status": "started"}, {"input": "private prompt"}, {"error": "private error"},
                   {"metadata": {"secret": "private value"}}, {"model": ""}):
        bad = deepcopy(batch)
        bad["events"][1].update(update)
        response = client.post(INGEST, headers=headers, json=bad)
        assert response.status_code == 422 and "private" not in response.text
    for update in ({"project": "Playground"}, {"events": batch["events"][:-1]},
                   {"events": batch["events"] * 17}, {"events": [*batch["events"][:2], *batch["events"][1:]]}):
        assert client.post(INGEST, headers=headers, json={**batch, **update}).status_code == 422
    monkeypatch.delenv("AGENTSENTINEL_INGEST_API_KEY")
    assert client.post(INGEST, json=batch, headers=headers).status_code == 503
    assert client.get("/api/v1/executions").json()["total"] == 0


def test_ingestion_atomic_replay_conflicts_and_redaction(client, sdk_run):
    from copy import deepcopy

    batch, headers = sdk_run
    batch["events"][2]["tool_name"] = headers["X-API-Key"]
    batch["events"][1]["model"] = "sk-" + "x" * 22
    response = client.post(INGEST, json=batch, headers=headers)
    assert response.status_code == 200 and response.json()["accepted"] == 4
    replay = client.post(INGEST, json=batch, headers=headers)
    assert replay.json() == {"run_id": batch["run_id"], "accepted": 0, "duplicates": 4}
    assert client.post(INGEST, json={**batch, "project": "Another"}, headers=headers).status_code == 409
    collision = deepcopy(batch)
    collision["run_id"] = str(uuid4())
    collision["events"][0]["event_id"] = str(uuid4())
    assert client.post(INGEST, json=collision, headers=headers).status_code == 409
    assert client.get("/api/v1/executions/" + collision["run_id"]).status_code == 404
    detail = client.get("/api/v1/executions/" + batch["run_id"])
    assert headers["X-API-Key"] not in detail.text and "x" * 22 not in detail.text
    assert "private" not in detail.text and "[REDACTED]" in detail.text
    events = detail.json()["events"]
    assert len(events) == 4 and all(e["input"] is None and e["output"] is None for e in events)
    assert all(e["metadata"]["project"] == "NEXORA" for e in events)


def test_sdk_project_filter_includes_components_and_scopes_quality(client, sdk_run, db_session):
    batch, headers = sdk_run
    timestamp = datetime.now(timezone.utc)
    internal = uuid4()
    persist_execution(db_session, internal, timestamp)
    assert client.post(INGEST, headers=headers, json={**batch, "run_id": str(internal)}).status_code == 409
    assert client.post(INGEST, headers=headers, json=batch).json()["accepted"] == 4
    external = UUID(batch["run_id"])
    EvaluationResultRepository(db_session).save(make_evaluation(external, timestamp))
    DiagnosticReportRepository(db_session).save(make_report(internal, timestamp))
    for project, run in (("Playground", internal), ("NEXORA", external)):
        page = client.get("/api/v1/executions", params={"project": project}).json()
        assert page["total"] == 1 and page["items"][0]["run_id"] == str(run)
        assert page["items"][0]["project"] == project
        detail = client.get(f"/api/v1/executions/{run}").json()
        assert detail["summary"]["project"] == project
        if run == internal:
            assert all("project" not in e["metadata"] for e in detail["events"])
    params = {"project": "NEXORA", "provider": "groq", "status": "completed"}
    assert client.get("/api/v1/executions", params=params).json()["items"][0]["total_events"] == 4
    data = client.get("/api/v1/analytics/overview?project=NEXORA").json()
    assert data["total_executions"] == data["successful_executions"] == 1
    assert data["total_llm_calls"] == data["failed_tool_calls"] == 1
    assert data["known_total_tokens"] == 12 and data["token_usage_coverage"] == 1
    assert float(data["known_estimated_cost_usd"]) == pytest.approx(0.00000242)
    assert data["recent_executions"][0]["project"] == "NEXORA"
    assert data["evaluation_count"] == 1 and data["diagnostic_counts"]["warning"] == 0
    internal_stats = client.get("/api/v1/analytics/overview?project=Playground").json()
    assert internal_stats["evaluation_count"] == 0 and internal_stats["diagnostic_counts"]["warning"] == 1
    assert internal_stats["total_llm_calls"] == 0
    assert client.get("/api/v1/analytics/overview?project=Unknown").json()["total_executions"] == 0
    assert client.get("/api/v1/analytics/overview").json()["total_executions"] == 2


def test_evaluation_reads_only_boundary_content_and_preserves_history(client, db_session, monkeypatch):
    monkeypatch.setattr(evaluation_service, "LLMJudge", lambda: pytest.fail("Unexpected judge"))
    run = uuid4()
    repo = ExecutionEventRepository(db_session)
    for kind, status, inputs, output in (
        ("run_started", "started", {"question": "red planet"}, None),
        ("llm_call", "success", None, "intermediate"),
        ("tool_call", "success", None, "not the answer"),
        ("run_completed", "success", None, "red sand"),
    ):
        repo.save(ExecutionEvent(run_id=run, agent_name="test", event_type=kind, status=status,
                                 input=inputs, output=output))
    path = f"/api/v1/executions/{run}/evaluations"
    first = client.post(path).json()
    assert first["overall_score"] == 50
    assert first["faithfulness_score"] is None
    assert first["metadata"]["input_sources"] == {"question": "execution", "answer": "execution"}
    second = client.post(path, json={"reference_answer": "red sand", "context": "red planet"}).json()
    assert second["faithfulness_score"] == 0.5 and second["correctness_score"] == 1
    third = client.post(path, json={"answer": "red planet"}).json()
    assert third["overall_score"] == 100
    assert third["metadata"]["input_sources"]["answer"] == "explicit"
    assert client.get(path).json() == [first, second, third]
    assert client.get("/api/v1/evaluations").json()["evaluation_averages"]["faithfulness_score"] == 0.5
    assert "red sand" not in str(second)


def test_external_content_is_required_before_model_or_persistence(client, sdk_run, monkeypatch):
    batch, headers = sdk_run
    assert client.post(INGEST, headers=headers, json=batch).status_code == 200
    monkeypatch.setattr(evaluation_service, "LLMJudge", lambda: pytest.fail("Unexpected judge"))
    path = f"/api/v1/executions/{batch['run_id']}"
    response = client.post(path + "/evaluations", json={"evaluator": "llm_judge"})
    assert response.status_code == 422 and "Insufficient data" in response.text
    assert client.get(path + "/evaluations").json() == []
    assert client.post(path + "/evaluations", json={"question": "red", "answer": "red"}).status_code == 201
    assert client.post(path + "/diagnostics").status_code == 201
    for resource in ("evaluations", "diagnostics"):
        scoped = client.get(f"/api/v1/{resource}?project=NEXORA").json()
        assert scoped["total"] == 1 and scoped["items"][0]["run_id"] == batch["run_id"]
        assert client.get(f"{path}/{resource}?project=NEXORA").json() == scoped["items"]
        assert client.get(f"{path}/{resource}?project=Playground").status_code == 404
        assert client.post(f"{path}/{resource}?project=Playground").status_code == 404
        key = "report_id" if resource == "diagnostics" else "evaluation_id"
        detail = f"/api/v1/{resource}/{scoped['items'][0][key]}"
        assert client.get(detail + "?project=Playground").status_code == 404
        if resource == "diagnostics":
            assert client.post(detail + "/explanation?project=Playground").status_code == 404
        other = client.get(f"/api/v1/{resource}?project=Playground").json()
        assert other["total"] == 0 and other["items"] == []
        assert not other.get("evaluation_count") and not sum(other.get("status_counts", {}).values())


def test_opt_in_explanation_is_sanitized_and_preserves_saved_evidence(client, db_session, monkeypatch):
    from app.diagnostics import explanation

    run = uuid4()
    repo = ExecutionEventRepository(db_session)
    repo.save(ExecutionEvent(
        run_id=run, event_type="run_failed", status="failure", agent_name="private-agent",
        input="private-question", output="private-output",
        error="TimeoutError private-error api_key=private-credential",
    ))
    path = f"/api/v1/executions/{run}/diagnostics"
    requests = []

    class Model:
        def with_structured_output(self, schema, *, method):
            assert method == "json_mode"
            return self

        def invoke(self, messages):
            import json
            requests.append(messages[-1].content)
            cause = json.loads(requests[-1])["findings"][0]["likely_cause"]
            return {
                "what_went_wrong": "Run failed. password=private-password",
                "possible_cause": cause if len(requests) == 1 else "An invented cause",
                "recommended_improvement": "Review timeout settings.",
            }

    monkeypatch.setattr(explanation, "create_unbound_chat_model", lambda: (Model(), "offline", "test"))
    plain = client.post(path).json()
    assert requests == [] and "ai_explanation" not in plain["metadata"]
    assert client.post(path, json={"explain": "true"}).status_code == 422
    assert not requests
    saved = client.post(path, json={"explain": True}).json()
    ai = saved["metadata"]["ai_explanation"]
    assert ai["status"] == "available" and len(requests) == 1
    assert "private-" not in requests[0] and "private-password" not in str(ai)
    assert "private-credential" not in str(saved)
    assert ai["explanation"]["possible_cause"] == saved["findings"][0]["likely_cause"]
    assert "timeout" in ai["explanation"]["possible_cause"]
    assert client.get(path).json() == [plain, saved]
    assert len(requests) == 1
    detail = f"/api/v1/diagnostics/{plain['report_id']}"
    transient = client.post(detail + "/explanation").json()
    assert transient["explanation"]["possible_cause"] is None
    assert client.get(detail).json() == plain
    assert client.post(f"/api/v1/diagnostics/{uuid4()}/explanation").status_code == 404
    assert len(requests) == 2


def test_explanation_failure_or_no_findings_never_loses_report(client, db_session, monkeypatch, caplog):
    from app.diagnostics import explanation

    calls = []

    def unavailable():
        calls.append(True)
        raise RuntimeError("secret-provider-details")

    monkeypatch.setattr(explanation, "create_unbound_chat_model", unavailable)
    for failed in (False, True):
        run = uuid4()
        persist_execution(db_session, run, datetime.now(timezone.utc), failed=failed)
        path = f"/api/v1/executions/{run}/diagnostics"
        response = client.post(path, json={"explain": True})
        assert response.status_code == 201
        report = response.json()
        assert report["metadata"]["ai_explanation"]["status"] == (
            "unavailable" if failed else "no_findings"
        )
        assert bool(report["findings"]) == failed
        assert client.get(path).json() == [report]
        assert "secret-provider-details" not in response.text + caplog.text
    assert len(calls) == 1


def test_diagnostic_litellm_parser_and_malformed_reply_are_offline(client, db_session, monkeypatch):
    import json
    import litellm

    run = uuid4()
    persist_execution(db_session, run, datetime.now(timezone.utc), failed=True)
    monkeypatch.setenv("AGENTSENTINEL_LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_API_KEY", "offline-only")
    replies = iter([{
        "what_went_wrong": "The execution failed.",
        "possible_cause": None,
        "recommended_improvement": "Check the terminal error.",
    }, {"unexpected": "private-response"}])

    def complete(**params):
        assert params["model"] == GROQ_ID
        assert params["response_format"]["type"] == "json_object"
        return litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": json.dumps(next(replies))}}],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )

    monkeypatch.setattr(litellm, "completion", complete)
    path = f"/api/v1/executions/{run}/diagnostics"
    first = client.post(path, json={"explain": True}).json()
    ai = first["metadata"]["ai_explanation"]
    assert ai["status"] == "available" and ai["metadata"]["token_usage"]["total_tokens"] == 15
    assert first["metadata"]["known_total_tokens"] is None
    second = client.post(path, json={"explain": True}).json()
    assert second["metadata"]["ai_explanation"]["status"] == "unavailable"
    assert second["overall_status"] == "critical" and "private-response" not in str(second)
    assert client.get(path).json() == [first, second]


def test_filtered_overview_counts_whole_runs_by_utc_start(client, db_session):
    repo = ExecutionEventRepository(db_session)
    start = datetime(2026, 1, 2, 23, 59, 59, tzinfo=timezone.utc)
    selected, other = uuid4(), uuid4()
    persist_execution(db_session, selected, start)
    persist_execution(db_session, other, start + timedelta(seconds=1), failed=True)
    for run in (selected, other):
        event = make_event(run, start + timedelta(seconds=1), event_type="llm_call", status="success")
        event.metadata = {"token_usage": {"total_tokens": 0}}
        event.model = "sample"
        repo.save(event)
        EvaluationResultRepository(db_session).save(make_evaluation(run, start + timedelta(days=2)))
        DiagnosticReportRepository(db_session).save(make_report(run, start + timedelta(days=2)))
    path = "/api/v1/analytics/overview"
    data = client.get(path, params={"start_date": "2026-01-02", "end_date": "2026-01-02",
                                    "project": "Playground"}).json()
    assert data["total_executions"] == data["successful_executions"] == data["evaluation_count"] == 1
    assert data["diagnostic_counts"]["warning"] == 1
    assert data["recent_executions"][0]["run_id"] == str(selected)
    assert data["daily"] == [{"date": "2026-01-02", "runs": 1, "known_total_tokens": 0,
                              "average_latency_ms": 2000}]
    assert data["total_llm_calls"] == 1 and data["known_total_tokens"] == 0
    assert client.get(path + "?start_date=2026-01-03").json()["failed_executions"] == 1
    assert client.get(path + "?start_date=2026-01-03&end_date=2026-01-02").status_code == 422
    assert client.get("/api/v1/executions/filters").json() == {"projects": ["Playground"], "models": ["sample"]}
    params = {"run_id": str(selected), "status": "completed", "model": "sample"}
    assert client.get("/api/v1/executions", params=params).json()["items"][0]["total_events"] == 4
    params["status"] = "failed"
    assert client.get("/api/v1/executions", params=params).json()["total"] == 0


@pytest.mark.parametrize("shape", ["missing_cause", "json_text", "envelope"])
def test_saved_diagnostic_explanation_real_adapter_offline(client, db_session, monkeypatch, shape):
    import json
    import litellm

    run = uuid4()
    persist_execution(db_session, run, datetime.now(timezone.utc), failed=True)
    monkeypatch.setenv("AGENTSENTINEL_LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_API_KEY", "offline-only")
    calls = []

    def complete(**params):
        calls.append(params["model"])
        assert params["response_format"] == {"type": "json_object"}
        assert '"possible_cause":null' in params["messages"][0]["content"]
        reply = {"what_went_wrong": "The run failed.", "recommended_improvement": "Check the terminal event."}
        if shape == "json_text":
            reply = json.dumps(reply)
        elif shape == "envelope":
            reply = {"explanation": reply}
        return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": json.dumps(reply)}}])

    monkeypatch.setattr(litellm, "completion", complete)
    report = client.post(f"/api/v1/executions/{run}/diagnostics").json()
    assert calls == []
    detail = f"/api/v1/diagnostics/{report['report_id']}"
    response = client.post(detail + "/explanation", json={}).json()
    assert response["status"] == "available" and response["explanation"]["possible_cause"] is None
    assert client.get(detail).json() == report and calls == [GROQ_ID]
