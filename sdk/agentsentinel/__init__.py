"""Best-effort, metadata-only tracing for ordinary and async Python functions."""

import asyncio
import json
import logging
import math
import os
import re
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from functools import wraps
from http.client import HTTPConnection, HTTPSConnection
from inspect import iscoroutinefunction
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

__all__ = ["monitor", "record_llm", "record_tool", "current_run_id"]
_log = logging.getLogger(__name__)
_active = ContextVar("agentsentinel_run", default=None)
_MAX_EVENTS = 64


def current_run_id() -> str | None:
    """Return the innermost monitored run ID, including across awaits."""
    run = _active.get()
    return run["run_id"] if run and not run["closed"] else None


def _event(run, kind, status, **fields):
    elapsed = perf_counter() - run["start"]
    at = run["timestamp"] + timedelta(seconds=elapsed)
    if kind in ("run_completed", "run_failed"):
        fields["duration_ms"] = elapsed * 1000
    run["events"].append({
        "event_id": str(uuid4()), "timestamp": at.isoformat(),
        "event_type": kind, "status": status,
        **{key: value for key, value in fields.items() if value is not None},
    })


def _record(kind, success, duration_ms, **fields):
    """A bad optional measurement must not discard the surrounding run."""
    run = _active.get()
    if not run or run["closed"]:
        return False
    try:
        if len(run["events"]) >= _MAX_EVENTS - 1:
            run["dropped"] += 1
            return False
        if type(success) is not bool:
            return False
        if duration_ms is not None and (
            type(duration_ms) not in (float, int) or not math.isfinite(duration_ms)
            or not 0 <= duration_ms <= 1e12
        ):
            return False
        for key, value in fields.items():
            if key.endswith("_tokens"):
                if value is not None and (type(value) is not int or not 0 <= value <= 10**12):
                    return False
            elif not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_./:+-]{1,128}", value):
                return False
        if len(fields.get("provider", "")) > 100:
            return False
        cached, inputs = fields.get("cached_tokens"), fields.get("input_tokens")
        if cached is not None and inputs is not None and cached > inputs:
            return False
        _event(run, kind, "success" if success else "failure", duration_ms=duration_ms, **fields)
        return True
    except Exception:
        return False


def record_llm(*, provider: str, model: str, duration_ms=None, input_tokens=None,
               output_tokens=None, total_tokens=None, cached_tokens=None, success=True) -> bool:
    """Report one model invocation. Omit unknown counts, including cached tokens."""
    return _record("llm_call", success, duration_ms, provider=provider, model=model,
                   input_tokens=input_tokens, output_tokens=output_tokens,
                   total_tokens=total_tokens, cached_tokens=cached_tokens)


def record_tool(name: str, *, duration_ms=None, success=True) -> bool:
    """Report one tool invocation without arguments or results."""
    return _record("tool_call", success, duration_ms, tool_name=name)


def _send(endpoint, key, body):
    """Never redirect the secret to another origin. Only allow local plain HTTP."""
    url = urlsplit(endpoint)
    if not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("Invalid endpoint")
    if url.scheme == "https":
        connection = HTTPSConnection
    elif url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}:
        connection = HTTPConnection
    else:
        raise ValueError("HTTPS required")
    client = connection(url.hostname, url.port, timeout=1.0)
    try:
        client.request("POST", url.path.rstrip("/") + "/api/v1/ingest/events", body,
                       {"Content-Type": "application/json", "X-API-Key": key})
        if not 200 <= client.getresponse().status < 300:
            raise RuntimeError("Ingestion rejected")
    finally:
        client.close()


def _start():
    try:
        run = {"run_id": str(uuid4()), "timestamp": datetime.now(timezone.utc),
               "start": perf_counter(), "closed": False, "events": [], "dropped": 0}
        _event(run, "run_started", "started")
    except Exception:
        run = None
    return _active.set(run)


def _finish(token, project, name, error):
    run = _active.get()
    _active.reset(token)
    if not run:
        return None
    run["closed"] = True
    if error is None:
        _event(run, "run_completed", "success")
    else:
        # Never send exception text, stack frames or arbitrary user-defined class names.
        category = next((cls.__name__ for cls in (
            asyncio.CancelledError, TimeoutError, ConnectionError, ValueError, TypeError,
            PermissionError, LookupError, RuntimeError,
        ) if isinstance(error, cls)), "Exception")
        _event(run, "run_failed", "failure", error_type=category)
    return {"project": project, "agent_name": name, "run_id": run["run_id"],
            "events": run["events"], "dropped_events": run["dropped"]}


def _deliver(payload, endpoint, api_key):
    endpoint = endpoint or os.getenv("AGENTSENTINEL_ENDPOINT", "")
    key = (api_key or os.getenv("AGENTSENTINEL_INGEST_API_KEY", "")).strip()
    if not payload or not endpoint or not key:
        return
    body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    if len(body) <= 65536:
        _send(endpoint, key, body)


def monitor(*, project: str, endpoint: str | None = None, api_key: str | None = None):
    """Record one bounded batch after the function exits. Arguments and results stay local."""
    def decorate(function):
        @wraps(function)
        async def async_call(*args, **kwargs):
            token = _start()
            error = None
            try:
                return await function(*args, **kwargs)
            except BaseException as exc:
                error = exc
                raise
            finally:
                try:
                    payload = _finish(token, project, function.__name__, error)
                    await asyncio.to_thread(_deliver, payload, endpoint, api_key)
                except Exception:
                    _log.warning("AgentSentinel could not deliver a trace.")

        @wraps(function)
        def sync_call(*args, **kwargs):
            token = _start()
            error = None
            try:
                return function(*args, **kwargs)
            except BaseException as exc:
                error = exc
                raise
            finally:
                try:
                    _deliver(_finish(token, project, function.__name__, error), endpoint, api_key)
                except Exception:
                    _log.warning("AgentSentinel could not deliver a trace.")

        return async_call if iscoroutinefunction(function) else sync_call
    return decorate
