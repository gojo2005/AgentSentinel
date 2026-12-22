"""Single-worker Render entry point. The separate development servers stay independent."""

import base64
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

# Set native thread limits before Streamlit imports the numeric libraries.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
os.environ.setdefault("STREAMLIT_SERVER_HEADLESS", "true")
os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

import streamlit as st
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse

from app.api.main import app as api
from app.storage.database import engine
from core.config import PROJECT_ROOT

PORT = int(os.environ.get("PORT", "8000"))
os.environ["AGENTSENTINEL_API_URL"] = f"http://127.0.0.1:{PORT}"
dashboard = st.App(PROJECT_ROOT / "app/dashboard/main.py")


class PrivateWorkspace:
    """HTTP Basic over Render HTTPS, including the Streamlit WebSocket handshake."""

    def __init__(self, app):
        self.app = app
        password = os.environ.get("AGENTSENTINEL_ADMIN_PASSWORD", "")
        if len(password.strip()) < 16 or not password.isascii() or not password.isprintable():
            raise RuntimeError("Set AGENTSENTINEL_ADMIN_PASSWORD to a long random ASCII password (16+ characters).")
        self.authorization = b"Basic " + base64.b64encode(f"admin:{password}".encode())

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        # Ingestion enforces its own X-API-Key before reading the request body.
        if (scope.get("method"), scope["path"]) in {
            ("GET", "/health"), ("POST", "/api/v1/ingest/events"),
        }:
            return await self.app(scope, receive, send)

        headers = Headers(scope=scope)
        authorized = secrets.compare_digest(
            headers.get("authorization", "").encode("latin-1"), self.authorization
        )
        # Browser credentials are ambient. Reject cross-site writes and sockets.
        origin = headers.get("origin")
        host = headers.get("host")
        cross_site = origin is not None and origin not in (f"https://{host}", f"http://{host}")
        if kind == "websocket" and (not authorized or cross_site):
            return await send({"type": "websocket.close", "code": 1008})
        if not authorized:
            response = PlainTextResponse("Authentication required", 401, headers={
                "WWW-Authenticate": 'Basic realm="AgentSentinel"', "Cache-Control": "no-store",
            })
            return await response(scope, receive, send)
        if cross_site and scope.get("method") not in ("GET", "HEAD"):
            return await PlainTextResponse("Forbidden", 403)(scope, receive, send)
        # Keep the credential out of Streamlit session headers.
        scope = dict(scope, headers=[h for h in scope["headers"] if h[0] != b"authorization"])
        await self.app(scope, receive, send)


@asynccontextmanager
async def lifespan(app):
    if engine.dialect.name == "sqlite" and engine.url.database:
        Path(engine.url.database).parent.mkdir(parents=True, exist_ok=True)
    config = Config()
    config.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    command.upgrade(config, "head")
    async with dashboard.lifespan()(app):
        yield


app = FastAPI(title=api.title, version=api.version, lifespan=lifespan)
app.add_middleware(PrivateWorkspace)
app.include_router(api.router)
# Register the catch-all UI after all API routes, including /health.
app.mount("/", dashboard)


if __name__ == "__main__":
    import uvicorn

    host = "0.0.0.0" if os.getenv("RENDER") == "true" else "127.0.0.1"
    uvicorn.run(app, host=host, port=PORT, workers=1, lifespan="on")
