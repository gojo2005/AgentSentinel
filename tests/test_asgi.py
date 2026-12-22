"""Start the actual combined ASGI lifespan in an isolated Python process."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


def test_combined_service(monkeypatch):
    # Streamlit owns a process-wide runtime. Keep it separate from AppTest and
    # set the temporary database URL before importing the SQLAlchemy engine.
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(root), os.getenv("PYTHONPATH", "")]))
    subprocess.run([sys.executable, "-B", __file__], cwd=root, check=True, timeout=60)


def check_service(tmp_path):
    os.environ.update(
        PYTHON_DOTENV_DISABLED="1", PORT="18476", AGENTSENTINEL_INGEST_API_KEY="offline-sdk",
        GROQ_API_KEY="offline-groq", GEMINI_API_KEY="offline-gemini",
        GROQ_MODEL="openai/gpt-oss-20b", AGENTSENTINEL_LLM_PROVIDER="groq",
        AGENTSENTINEL_CALLS_PER_HOUR="10", AGENTSENTINEL_CALLS_PER_DAY="11",
        AGENTSENTINEL_MAX_ITERATIONS="3", AGENTSENTINEL_MAX_PROMPT_CHARS="2000",
        AGENTSENTINEL_MAX_OUTPUT_TOKENS="512", AGENTSENTINEL_TIMEOUT_SECONDS="20",
        LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false",
        DATABASE_URL="sqlite:///" + (tmp_path / "db/demo.db").as_posix(),
    )
    os.environ.pop("RENDER", None)
    from app.asgi import app
    from app.core.public import COOKIE
    from app.dashboard.api_client import AgentSentinelAPIClient
    from app.storage.database import engine

    with TestClient(app) as client:
        import streamlit as st

        assert st.get_option("server.disconnectedSessionTTL") == 0
        assert st.get_option("client.showErrorDetails") == "none"
        assert client.get("/health").status_code == 200
        landing = client.get("/")
        assert landing.status_code == 200 and "www-authenticate" not in landing.headers
        assert "HttpOnly" in landing.headers["set-cookie"] and client.cookies[COOKIE]
        assert client.get("/docs").status_code == 200
        assert client.get("/api/v1/executions").json()["total"] == 0
        assert client.get("/api/v1/models").status_code == 200
        assert AgentSentinelAPIClient()._base_url == "http://127.0.0.1:18476"
        assert "langgraph" not in sys.modules and "litellm" not in sys.modules
        foreign = {"Origin": "https://other.invalid"}
        assert client.post("/api/v1/agent/run", headers=foreign).status_code == 403
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/_stcore/stream", headers=foreign):
                pytest.fail("Cross-origin WebSocket connected")
        with client.websocket_connect("/_stcore/stream", subprotocols=["streamlit"]):
            pass
        check_ingestion(client)
        check_render_sessions(app)
        check_public_calls(client, TestClient(app))
    engine.dispose()


def check_render_sessions(app):
    from app.core import public

    address = {"X-Forwarded-For": "192.0.2.23, 192.0.2.10"}
    os.environ["RENDER"] = "true"
    try:
        first, second = (TestClient(app, base_url="https://public.test") for _ in range(2))
        landing = first.get("/", headers=address)
        assert "Secure" in landing.headers["set-cookie"]
        second.get("/", headers=address)
        original = first.cookies[public.COOKIE]
        replacement = second.cookies[public.COOKIE]
        assert original != replacement and "192.0.2" not in original
        assert original.split(".")[1] == replacement.split(".")[1]
        second.cookies.clear()
        altered = original[:-1] + ("a" if original[-1] != "a" else "b")
        stale = second.post("/api/v1/agent/run", headers={"Cookie": f"{public.COOKIE}={altered}"})
        assert stale.status_code == 403 and stale.headers["X-AgentSentinel-Limit"] == "session"
        response = second.get("/", headers={"Cookie": f"{public.COOKIE}={altered}"})
        assert response.cookies[public.COOKIE] not in (original, altered)
    finally:
        os.environ.pop("RENDER")


def check_ingestion(client):
    path = "/api/v1/ingest/events"
    assert client.post(path).status_code == 401
    batch = {"project": "internal", "run_id": str(uuid4()), "agent_name": "sdk", "events": [
        {"event_id": str(uuid4()), "event_type": "run_started", "status": "started",
         "timestamp": "2026-04-01T12:00:00Z"},
        {"event_id": str(uuid4()), "event_type": "run_completed", "status": "success",
         "timestamp": "2026-04-01T12:00:01Z", "duration_ms": 1000},
    ]}
    assert client.post(path, headers={"X-API-Key": "offline-sdk"}, json=batch).status_code == 200
    assert client.get("/api/v1/executions/" + batch["run_id"]).status_code == 404
    assert client.get("/api/v1/executions").json()["total"] == 0


def check_public_calls(client, other):
    import litellm
    from app.core.public import COOKIE

    api = "/api/v1"
    calls = []
    agent = api + "/agent/run"
    prompt = {"question": "Private question"}
    compare = {"models": ["groq/openai/gpt-oss-20b", "gemini/gemini-3.1-flash-lite"], **prompt}

    def complete(**params):
        calls.append(params)
        text = params["messages"][0]["content"]
        if "relevance_score" in text:
            answer = json.dumps(dict(relevance_score=0.1, correctness_score=None,
                                     context_relevance_score=None, faithfulness_score=None,
                                     feedback="Answer the question directly."))
        elif "what_went_wrong" in text:
            answer = json.dumps(dict(what_went_wrong="Low relevance.",
                                     recommended_improvement="Address the question."))
        elif params["messages"][1]["content"] == "loop":
            return {"choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": "", "tool_calls": [{
                    "type": "function", "id": str(uuid4()),
                    "function": {"name": "calculator", "arguments": '{"expression":"1+2"}'},
                }],
            }}]}
        elif params["messages"][1]["content"] == "rate":
            raise litellm.RateLimitError("private-error", llm_provider="groq", model="offline")
        elif params["messages"][1]["content"] == "timeout":
            raise TimeoutError("private-error")
        else:
            answer = "Private answer"
        return litellm.ModelResponse(model=params["model"], choices=[
            {"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}
        ])

    litellm.completion = complete
    for path, data in [(agent, prompt), (api + "/agent/compare", compare)]:
        assert client.post(path, json={**data, "question": "a" * 2001}).status_code == 413
    assert not calls
    response = client.post(agent, json=prompt)
    assert response.status_code == 200, response.text
    run = api + "/executions/" + response.json()["run_id"]
    trace = client.get(run)
    assert "Private question" in trace.text and "Private answer" in trace.text
    assert "agentsentinel_owner" not in trace.text and "offline-groq" not in trace.text
    evaluations, diagnostics = run + "/evaluations", run + "/diagnostics"
    judge = {"evaluator": "llm_judge"}
    assert client.post(evaluations, json={**judge, "context": "a" * 2001}).status_code == 413
    assert client.post(evaluations, json={}).status_code == 201 and len(calls) == 1
    evaluation = client.post(evaluations, json=judge)
    assert evaluation.status_code == 201 and len(calls) == 2, evaluation.text
    report = client.post(diagnostics, json={}).json()
    assert report["findings"]
    report_path = api + "/diagnostics/" + report["report_id"]
    explanation = report_path + "/explanation"
    assert client.post(explanation).json()["status"] == "available" and len(calls) == 3
    assert client.get(api + "/analytics/overview").json()["evaluation_count"] == 2
    assert client.get(api + "/executions/filters").json()["projects"] == ["Playground"]

    other.get("/")
    assert other.cookies[COOKIE] != client.cookies[COOKIE]
    for path in (run, run + "/events", evaluations, diagnostics, report_path,
                 api + "/evaluations/" + evaluation.json()["evaluation_id"]):
        assert other.get(path).status_code == 404
    for path in (evaluations, diagnostics, explanation):
        assert other.post(path, json=judge if path == evaluations else {}).status_code == 404
    for path in ("/executions", "/evaluations", "/diagnostics"):
        assert other.get(api + path).json()["total"] == 0
    overview = other.get(api + "/analytics/overview?project=Playground").json()
    assert overview["total_executions"] == overview["evaluation_count"] == 0
    assert not any(overview["diagnostic_counts"].values())
    assert other.get(api + "/executions/filters").json() == {"projects": [], "models": []}
    assert len(calls) == 3

    pair = client.post(api + "/agent/compare", json=compare)
    assert [r["status"] for r in pair.json()["results"]] == ["completed"] * 2
    assert [c["model"] for c in calls[-2:]] == compare["models"]
    assert client.post(agent, json={"question": "loop"}).status_code == 409
    assert len(calls) == 8
    for question, status in [("rate", 429), ("timeout", 504)]:
        response = client.post(agent, json={"question": question})
        assert response.status_code == status and "private-error" not in response.text
    for path, data in [(agent, prompt), (evaluations, judge), (explanation, {})]:
        response = client.post(path, json=data)
        assert response.status_code == 429 and int(response.headers["Retry-After"]) > 0
    assert client.post(diagnostics, json={"explain": True}).json()["metadata"]["ai_explanation"]["status"] == "unavailable"
    assert len(calls) == 10
    assert other.post(agent, json=prompt).status_code == 200
    assert other.post(agent, json=prompt).headers["X-AgentSentinel-Limit"] == "day"
    assert len(calls) == 11
    assert all(c["timeout"] == 20 and c["max_tokens"] == 512
               and c["max_retries"] == c["num_retries"] == 0 for c in calls)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check_service(Path(directory))
