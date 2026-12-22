"""Start the actual combined ASGI lifespan in an isolated Python process."""

import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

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
        PYTHON_DOTENV_DISABLED="1", PORT="18476", AGENTSENTINEL_INGEST_API_KEY="",
        DATABASE_URL="sqlite:///" + (tmp_path / "db/demo.db").as_posix(),
    )
    from app.asgi import app
    from app.dashboard.api_client import AgentSentinelAPIClient
    from app.storage.database import engine

    os.environ.pop("AGENTSENTINEL_ADMIN_PASSWORD", None)
    with pytest.raises(RuntimeError, match="AGENTSENTINEL_ADMIN_PASSWORD"):
        with TestClient(app):
            pytest.fail("Missing password should prevent startup")

    password = secrets.token_urlsafe(32)
    os.environ["AGENTSENTINEL_ADMIN_PASSWORD"] = password
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/api/v1/ingest/events").status_code == 503
        for path in ("/", "/docs", "/api/v1/executions", "/api/v1/analytics/overview"):
            assert client.get(path).status_code == 401
        for path in ("agent/run", "agent/compare", "executions/id/evaluations",
                     "executions/id/diagnostics", "diagnostics/id/explanation"):
            assert client.post("/api/v1/" + path).status_code == 401
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/_stcore/stream"):
                pytest.fail("Unauthenticated WebSocket connected")

        client.auth = ("admin", password)
        assert client.get("/").status_code == 200
        assert client.get("/api/v1/executions").json()["total"] == 0
        assert client.get("/api/v1/models").status_code == 200
        assert AgentSentinelAPIClient()._base_url == "http://127.0.0.1:18476"
        assert "langgraph" not in sys.modules and "litellm" not in sys.modules
        foreign = {"Origin": "https://other.invalid"}
        assert client.post("/api/v1/agent/run", headers=foreign).status_code == 403
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/_stcore/stream", headers=foreign):
                pytest.fail("Cross-origin WebSocket connected")
    engine.dispose()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check_service(Path(directory))
