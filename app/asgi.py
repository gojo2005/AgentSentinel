"""Single-worker Render entry point. The separate development servers stay independent."""

import hmac
import os
import secrets
from contextlib import asynccontextmanager
from ipaddress import ip_address
from pathlib import Path

# Set native thread limits before Streamlit imports the numeric libraries.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

import streamlit as st
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from starlette.datastructures import MutableHeaders
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse, PlainTextResponse, Response
from streamlit.web.bootstrap import load_config_options

from app.api.main import app as api
from app.core import public
from app.storage.database import engine
from core.config import PROJECT_ROOT

PORT = int(os.environ.get("PORT", "8000"))
os.environ["AGENTSENTINEL_API_URL"] = f"http://127.0.0.1:{PORT}"
dashboard = st.App(PROJECT_ROOT / "app/dashboard/main.py")
# Mounted Streamlit skips the CLI parser for STREAMLIT_* environment variables.
load_config_options({
    "server.fileWatcherType": "none",
    "browser.gatherUsageStats": False,
    "server.headless": True,
    "client.showErrorDetails": "none",
    "server.disconnectedSessionTTL": 0,  # Discard cached state on WebSocket disconnect.
})
public.budget = public.CallBudget(public.Limits.from_env())
_SIGNING_KEY = secrets.token_bytes(32)


def _signature(value: str) -> str:
    return hmac.digest(_SIGNING_KEY, value.encode(), "sha256").hex()


def _session(request: HTTPConnection):
    """Bind quota to the original visitor even on dashboard loopback requests."""
    value = request.cookies.get(public.COOKIE, "")
    payload, _, signature = value.rpartition(".")
    nonce, _, bucket = payload.partition(".")
    if (len(nonce) == 48 and len(bucket) == 64 and value.isascii()
            and secrets.compare_digest(signature, _signature(payload))):
        return public.Visitor(_signature("owner:" + nonce), bucket), None

    nonce = secrets.token_hex(24)
    bucket = _signature("session:" + nonce)
    # The Render edge supplies the browser address. A fresh cookie from the
    # same address shares the hourly budget, never the owner's history.
    if os.getenv("RENDER") == "true":
        address = (request.headers.get("cf-connecting-ip")
                   or request.headers.get("x-forwarded-for", "").split(",")[0])
        try:
            bucket = _signature("address:" + str(ip_address(address.strip())))
        except ValueError:
            pass  # No usable proxy address. Keep the signed session budget.
    payload = f"{nonce}.{bucket}"
    return public.Visitor(_signature("owner:" + nonce), bucket), f"{payload}.{_signature(payload)}"


class AnonymousWorkspace:
    """Issue a browser session and scope every API read to its opaque owner."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind not in ("http", "websocket"):
            return await self.app(scope, receive, send)

        request = HTTPConnection(scope)
        origin = request.headers.get("origin")
        host = request.headers.get("host")
        if origin and origin not in (f"https://{host}", f"http://{host}"):
            if kind == "websocket":
                return await send({"type": "websocket.close", "code": 1008})
            if scope["method"] not in ("GET", "HEAD"):
                return await PlainTextResponse("Forbidden", 403)(scope, receive, send)

        # Streamlit passes the browser cookie to the loopback API. SDK writes
        # use their own key and must never acquire a visitor's ownership tag.
        path = scope["path"]
        if kind == "websocket" or path in ("/health", "/api/v1/ingest/events"):
            return await self.app(scope, receive, send)

        visitor, new_cookie = _session(request)

        async def send_session(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                if new_cookie:
                    response = Response()
                    response.set_cookie(
                        public.COOKIE, new_cookie, httponly=True, samesite="lax",
                        secure=os.getenv("RENDER") == "true" or request.url.scheme == "https",
                    )
                    headers.append("set-cookie", response.headers["set-cookie"])
                if new_cookie or path.startswith("/api/") or path == "/":
                    headers["cache-control"] = "private, no-store"
            await send(message)

        # A reconnected Streamlit WebSocket can still carry a pre-restart
        # cookie. Do not charge a run that its browser could never retrieve.
        if new_cookie and public.COOKIE in request.cookies and path.startswith("/api/"):
            response = await public_limit(request, public.PublicLimit("session", 403))
            return await response(scope, receive, send_session)

        token = public.visitor.set(visitor)
        try:
            await self.app(scope, receive, send_session)
        finally:
            public.visitor.reset(token)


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
app.add_middleware(AnonymousWorkspace)


@app.exception_handler(public.PublicLimit)
async def public_limit(request, exc):
    headers = {"X-AgentSentinel-Limit": exc.code}
    if exc.retry_after:
        headers["Retry-After"] = str(exc.retry_after)
    return JSONResponse({"detail": str(exc)}, status_code=exc.status, headers=headers)


app.include_router(api.router)
# Register the catch-all UI after all API routes, including /health.
app.mount("/", dashboard)


if __name__ == "__main__":
    import uvicorn

    host = "0.0.0.0" if os.getenv("RENDER") == "true" else "127.0.0.1"
    uvicorn.run(app, host=host, port=PORT, workers=1, lifespan="on")
