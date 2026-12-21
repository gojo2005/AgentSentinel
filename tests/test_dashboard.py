"""Run the actual Streamlit entry point against isolated FastAPI and SQLite."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
import streamlit as st
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from streamlit.testing.v1 import AppTest

from app.api.main import app
from app.api.routes import agent
from app.dashboard.api_client import APIClientError, AgentSentinelAPIClient
from app.dashboard.ui import NA, duration, money, number, safe, stamp, totals
from app.diagnostics import explanation
from app.evaluation import service
from app.monitoring.event_logger import EventLogger
from app.monitoring.schemas import ExecutionEvent
from app.storage.database import get_db
from app.storage.event_repository import ExecutionEventRepository
from app.storage.models import Base

ENTRY = str(Path(__file__).resolve().parents[1] / "app/dashboard/main.py")
RUNS = "/api/v1/executions"


@pytest.fixture
def backend(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)

    def isolated():
        with Session(engine) as session:
            yield session

    def forbidden(*a, **kw):
        pytest.fail("Unmocked provider call")

    monkeypatch.setattr(agent, "run_agent", forbidden)
    monkeypatch.setattr(agent, "create_production_event_logger", EventLogger)
    monkeypatch.setattr(explanation, "create_unbound_chat_model", forbidden)
    monkeypatch.setattr(service, "LLMJudge", forbidden)
    calls = []
    app.dependency_overrides[get_db] = isolated
    try:
        with TestClient(app) as api:
            def request(self, method, path, *, params=None, json_body=None):
                calls.append((method.__name__, path, params or json_body))
                response = api.request(method.__name__, path, params=params, json=json_body)
                if not response.is_success:
                    raise APIClientError("Request failed", status_code=response.status_code)
                return response.json()

            monkeypatch.setattr(AgentSentinelAPIClient, "_request", request)
            yield engine, calls
    finally:
        app.dependency_overrides.pop(get_db)
        engine.dispose()


def seed(engine, *, project=None, failed=False, days=0, missing=False, run_id=None):
    run_id = run_id or uuid4()
    start = datetime.now(timezone.utc) - timedelta(days=days)
    labels = {"project": project, "source": "sdk"} if project else {}
    usage = {} if missing else {
        "token_usage": {"input_tokens": 3, "output_tokens": 0},
        "estimated_cost": {"available": True, "amount_usd": "0.00000001"},
    }
    events = [
        ("run_started", "started", {"input": None if project else {"question": "Red planet?"}}),
        ("llm_call", "success", {"provider": "Test", "model": "other" if project else "demo",
                                 "duration_ms": 0, "metadata": {**labels, **usage}}),
        ("tool_call", "failure" if failed else "success",
         {"tool_name": "lookup", "error": "TimeoutError token=private-secret" if failed else None}),
        ("run_failed" if failed else "run_completed", "failure" if failed else "success",
         {"duration_ms": 0, "output": None if project or failed else "Red planet"}),
    ]
    with Session(engine) as session:
        for index, (kind, status, fields) in enumerate(events):
            ExecutionEventRepository(session).save(ExecutionEvent(
                run_id=run_id, timestamp=start + timedelta(milliseconds=index), agent_name="Offline agent",
                status=status, event_type=kind, **{"metadata": labels, **fields},
            ))
    return str(run_id)


def dashboard():
    # AppTest reuses a synthetic Streamlit session ID across test cases.
    st.cache_data.clear()
    ui = AppTest.from_file(ENTRY, default_timeout=15).run()
    assert not ui.exception
    return ui


def goto(ui, section):
    ui.button(key=f"nav_{section}").click().run()
    assert not ui.exception and ui.title[0].value == section


def test_four_sections_empty_and_selected_only(backend):
    _, calls = backend
    ui = dashboard()
    assert [button.label for button in ui.sidebar.button if (button.key or "").startswith("nav_")] == [
        "Overview", "Playground", "Monitoring", "Insights",
    ]
    assert [path for _, path, _ in calls] == [RUNS + "/filters", "/api/v1/analytics/overview"]
    assert [item.value for item in ui.metric] == ["0", NA, NA, NA, NA]
    ui.run()
    assert len(calls) == 2
    goto(ui, "Playground")
    assert calls[-1][1] == "/api/v1/models"
    assert any("Connect Your Application" in exp.label for exp in ui.expander)
    goto(ui, "Monitoring")
    assert "No matching" in ui.info[0].value
    goto(ui, "Insights")
    assert "No executions" in ui.info[0].value
    assert all(method == "get" for method, _, _ in calls)


def test_backend_unavailable_never_displays_exception_details(monkeypatch):
    def offline(*args, **kwargs):
        raise APIClientError("The backend is unavailable. Check the API server.")

    monkeypatch.setattr(AgentSentinelAPIClient, "get", offline)
    ui = dashboard()
    for section in ["Overview", "Monitoring", "Insights", "Playground"]:
        goto(ui, section)
        assert "unavailable" in ui.error[0].value


def test_overview_charts_partial_coverage_filters_and_refresh(backend):
    engine, calls = backend
    seed(engine, project="Research", days=20, failed=True)
    seed(engine, missing=True)
    ui = dashboard()
    assert not ui.error
    assert [item.value for item in ui.metric] == ["2", "50.0%", "0 ms", "3", "$0.00000001"]
    assert any("Partial" in caption.value for caption in ui.caption)
    assert len(ui.get("echarts_chart")) == 2 and len(ui.dataframe[0].value) == 2
    ui.selectbox(key="date_range").select("Last 7 days").run()
    assert ui.metric[0].value == "1" and ui.metric[-1].value == NA
    ui.selectbox(key="project_filter").select("Research").run()
    assert ui.metric[0].value == "0"
    ui.selectbox(key="date_range").select("All time").run()
    assert ui.metric[1].value == "0.0%"
    assert calls[-1][-1] == {"project": "Research"}
    goto(ui, "Monitoring")
    assert ui.session_state["project"] == "Research"
    assert calls[-2][-1]["project"] == "Research"
    assert len(ui.dataframe[0].value) == 1
    assert len(ui.expander) == 4 and "Failed" in ui.expander[2].label
    assert "Tool timed out" in ui.expander[2].error[0].value
    assert "private-secret" not in str([x.value for x in ui.code])
    ui.button(key="trace_insights").click().run()
    assert not ui.exception and ui.title[0].value == "Insights"
    assert ui.session_state["project"] == "Research"
    assert ui.selectbox(key="project_filter").value == "Research"
    goto(ui, "Overview")
    seed(engine, project="Research")
    next(button for button in ui.button if button.label == "Refresh data").click().run()
    assert ui.metric[0].value == "2" and ui.metric[1].value == "50.0%"


def test_cross_section_project_and_run_selection(backend):
    engine, _ = backend
    older = seed(engine, project="Research", days=3)
    newer = seed(engine, days=1)
    ui = dashboard()
    goto(ui, "Monitoring")
    ui.text_input(key="run_search").set_value(older).run()
    assert ui.selectbox(key="project_filter").value is None
    ui.button(key="trace_insights").click().run()
    assert ui.selectbox(key="project_filter").value == "Research"
    assert ui.selectbox(key="insight_run").value == older
    ui.selectbox(key="project_filter").set_value(None).run()
    assert not ui.exception and ui.text_input(key="insight_search").value == ""
    assert ui.selectbox(key="insight_run").value == newer
    ui.selectbox(key="insight_run").select(older).run()
    goto(ui, "Monitoring")
    assert ui.text_input(key="run_search").value == older
    assert ui.session_state["selected_run"] == older
    ui.selectbox(key="project_filter").select("Playground").run()
    assert ui.text_input(key="run_search").value == ""
    assert ui.session_state["selected_run"] == newer


def test_history_pagination_search_and_trace(backend):
    engine, calls = backend
    target = seed(engine, project="Research", days=30, failed=True)
    for i in range(10):
        seed(engine, days=i)
    ui = dashboard()
    goto(ui, "Monitoring")
    assert len(ui.dataframe[0].value) == 10
    assert not any(path.startswith(RUNS + "/") and path != RUNS + "/filters" for _, path, _ in calls)
    next(button for button in ui.button if button.label == "Next").click().run()
    assert len(ui.dataframe[0].value) == 1 and ui.session_state["selected_run"] == target
    ui.selectbox(key="model_filter").select("demo").run()
    assert len(ui.dataframe[0].value) == 10 and ui.session_state["page"] == 0
    ui.text_input(key="run_search").set_value(target).run()
    assert ui.info and not ui.dataframe and not ui.expander
    ui.selectbox(key="model_filter").set_value(None).run()
    assert len(ui.expander) == 4
    assert "Run started" in ui.expander[0].label and "Run failed" in ui.expander[-1].label
    ui.selectbox(key="status").select("completed").run()
    assert not ui.dataframe and not ui.expander
    count = len(calls)
    ui.text_input(key="run_search").set_value("bad id").run()
    assert ui.warning and len(calls) == count


def test_playground_navigation_comparison_and_no_replays(backend, monkeypatch):
    engine, calls = backend
    monkeypatch.setenv("GROQ_API_KEY", "private-test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("AGENTSENTINEL_LLM_PROVIDER", "groq")
    runs = []

    def offline(question, logger, model, run_id=None):
        run = run_id or uuid4()
        runs.append(seed(engine, run_id=run, failed=len(runs) == 2))
        if len(runs) == 3:
            raise RuntimeError("sensitive error")
        logger.log_event(run_id=run, agent_name="test", event_type="run_completed",
                         status="success", duration_ms=0)
        return "## Result\n\n- **Bold**\n\n```python\nprint(42)\n```\n\npassword=private-secret"

    def check_markdown():
        answer = next(item for item in ui.markdown if item.value.startswith("## Result"))
        assert "- **Bold**" in answer.value and "```python\nprint(42)\n```" in answer.value
        assert not answer.proto.allow_html and "private-secret" not in answer.value

    monkeypatch.setattr(agent, "run_agent", offline)
    ui = dashboard()
    goto(ui, "Playground")
    ui.button(key="execute").click().run()
    assert ui.warning and not runs
    ui.text_area(key="prompt").set_value("Test")
    ui.button(key="execute").click().run()
    assert not ui.exception and len(runs) == 1
    check_markdown()
    assert "private-secret" not in str([t.value for t in ui.text])
    assert [m.value for m in ui.metric] == ["0 ms", "3", "$0.00000001"]
    ui.run()
    ui.button(key="Monitoring_0").click().run()
    assert ui.title[0].value == "Monitoring" and ui.session_state["selected_run"] == runs[0]
    assert ui.selectbox(key="project_filter").value == "Playground"
    ui.button(key="trace_insights").click().run()
    assert not ui.exception and ui.selectbox(key="insight_run").value == runs[0]
    ui.button(key="insight_trace").click().run()
    assert ui.session_state["selected_run"] == runs[0]
    goto(ui, "Playground")
    ui.segmented_control(key="mode").set_value("Compare Models").run()
    ui.text_area(key="prompt").set_value("Compare")
    ui.button(key="execute").click().run()
    assert not ui.exception and len(runs) == 3
    check_markdown()
    assert ui.error and "sensitive error" not in str(ui.error[0].value)
    ui.run()
    ui.button(key="Insights_1").click().run()
    assert ui.selectbox(key="insight_run").value == runs[-1]
    assert len([c for c in calls if c[0] == "post"]) == 2


def test_insights_evaluation_history_diagnostics_and_opt_in(backend, monkeypatch):
    engine, calls = backend
    run = seed(engine, project="Research", failed=True)
    ui = dashboard()
    goto(ui, "Insights")
    ui.button(key="evaluate").click().run()
    assert "Insufficient" in ui.warning[0].value
    for field, text in (("question", "Red planet"), ("answer", "Red planet"),
                        ("reference_answer", "Red planet"), ("context", "Red planet")):
        ui.text_area(key=f"{field}_{run}").set_value(text)
    ui.button(key="evaluate").click().run()
    assert not ui.exception and ui.metric[0].value == "100.0 / 100"
    assert len(ui.progress) == 6
    ui.button(key="evaluate").click().run()
    assert len(ui.selectbox(key=f"saved_evaluation_{run}").options) == 2
    ui.segmented_control(key="evaluator").set_value("llm_judge").run()
    assert ui.warning
    ui.segmented_control(key="analysis").set_value("Diagnostics").run()
    ui.button(key="diagnose").click().run()
    assert not ui.exception and ui.success
    assert "private-secret" not in str([item.value for item in ui.code])
    assert not any(path.endswith("/explanation") for _, path, _ in calls)
    monkeypatch.setattr(explanation, "create_unbound_chat_model", lambda: None)
    next(button for button in ui.button if button.label.startswith("Explain findings")).click().run()
    assert ui.warning and "unavailable" in ui.warning[0].value
    ui.run()
    assert len([path for _, path, _ in calls if path.endswith("/explanation")]) == 1
    assert len([path for method, path, _ in calls if method == "post"]) == 5


def test_ai_explanation_is_scoped_to_its_report(backend, monkeypatch):
    engine, calls = backend
    run = seed(engine, failed=True)
    monkeypatch.setattr(explanation, "create_unbound_chat_model", lambda: (object(), "offline", "mock"))
    monkeypatch.setattr(explanation, "structured_call", lambda *args: ({
        "what_went_wrong": "A tool failed.",
        "possible_cause": None,
        "recommended_improvement": "Check the recorded tool error.",
    }, {}))
    ui = dashboard()
    goto(ui, "Insights")
    ui.segmented_control(key="analysis").set_value("Diagnostics").run()
    ui.button(key="diagnose").click().run()
    before = len(calls)
    next(b for b in ui.button if b.label.startswith("Explain findings")).click().run()
    ui.run()
    assert not ui.exception and any(t.value == "A tool failed." for t in ui.text)
    assert len(calls) == before + 1 and calls[-1][1].endswith("/explanation")
    ui.button(key="diagnose").click().run()
    assert len(ui.selectbox(key=f"saved_report_{run}").options) == 2
    assert not any(t.value == "A tool failed." for t in ui.text)


def test_judge_failure_requires_explicit_submit_and_keeps_history(backend, monkeypatch):
    engine, calls = backend
    seed(engine)
    attempts = []

    def unavailable():
        attempts.append(1)
        raise RuntimeError("private-test-error")

    monkeypatch.setattr(service, "LLMJudge", unavailable)
    ui = dashboard()
    goto(ui, "Insights")
    ui.button(key="evaluate").click().run()
    previous = ui.metric[0].value
    ui.segmented_control(key="evaluator").set_value("llm_judge").run()
    assert ui.warning and not attempts
    ui.button(key="evaluate").click().run()
    assert ui.error and "private-test-error" not in ui.error[0].value
    ui.run()
    assert not ui.exception and attempts == [1] and ui.metric[0].value == previous
    assert len([c for c in calls if c[0] == "post"]) == 2


@pytest.mark.parametrize("value", [None, float("inf"), -1, True])
def test_missing_duration(value):
    assert duration(value) == NA


@pytest.mark.parametrize("value", [
    "2026-11-09T19:42:35+05:30", "2026-11-09T14:12:35Z", "2026-11-09T14:12:35",
])
def test_timestamps_preserve_utc(value):
    assert stamp(value) == "09 Nov 2026, 14:12:35"


def test_malformed_overview_does_not_render_fake_metrics(backend, monkeypatch):
    get = AgentSentinelAPIClient.get

    def malformed(self, path, **kwargs):
        if path.endswith("/overview"):
            return {"total_executions": "private-invalid-content"}
        return get(self, path, **kwargs)

    monkeypatch.setattr(AgentSentinelAPIClient, "get", malformed)
    ui = dashboard()
    assert not ui.metric and not ui.get("echarts_chart")
    assert "unexpected" in ui.error[0].value and "private" not in ui.error[0].value


def test_zero_missing_and_partial_usage():
    assert duration(0) == "0 ms" and duration(0.001) == "0.001 ms"
    assert money(0) == "$0.00" and money(None) == NA
    assert number(0) == "0" and number(None) == NA
    assert "secret123" not in safe({"accessToken": "secret123", "msg": "password=secret123"})
    events = [ExecutionEvent(run_id=uuid4(), event_type="llm_call", status="success",
                             agent_name="test", metadata=metadata)
              for metadata in ({"token_usage": {"total_tokens": 0}}, {})]
    usage = totals(events)
    assert usage.known_total_tokens == 0 and usage.calls_with_total == 1
    assert usage.known_estimated_cost_usd is None
