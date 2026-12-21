"""Offline tests for the dependency-free external Python client."""

import asyncio
import json
from uuid import UUID

import pytest

from sdk import agentsentinel as sdk


@pytest.fixture
def batches(monkeypatch):
    sent = []
    monkeypatch.setenv("AGENTSENTINEL_ENDPOINT", "https://example.invalid")
    monkeypatch.setenv("AGENTSENTINEL_INGEST_API_KEY", "offline-only")
    monkeypatch.setattr(sdk, "_send", lambda url, key, body: sent.append(json.loads(body)))
    return sent


def test_sync_result_privacy_and_nested_context(batches):
    value = object()

    @sdk.monitor(project="Nested")
    def child():
        return sdk.current_run_id()

    @sdk.monitor(project="NEXORA")
    def research_agent(question):
        outer = sdk.current_run_id()
        assert outer != child() and outer == sdk.current_run_id()
        assert sdk.record_llm(provider="Groq", model="demo", input_tokens=0, duration_ms=0)
        assert sdk.record_tool("lookup", duration_ms=0, success=False)
        return value

    assert research_agent("private input") is value
    assert not sdk.record_tool("outside")
    assert sdk.current_run_id() is None
    nested, run = batches
    assert nested["project"] == "Nested" and run["project"] == "NEXORA"
    assert run["agent_name"] == research_agent.__name__ == "research_agent"
    assert "private input" not in str(batches) and "offline-only" not in str(batches)
    events = run["events"]
    assert [e["event_type"] for e in events] == ["run_started", "llm_call", "tool_call", "run_completed"]
    assert len({UUID(e["event_id"]) for e in events}) == 4
    assert events[1]["input_tokens"] == 0 and "output_tokens" not in events[1]
    assert events[2]["status"] == "failure"
    assert events[-1]["duration_ms"] >= 0 and events[-1]["status"] == "success"


def test_async_concurrent_runs_keep_events_and_exception_identity(batches):
    original = TimeoutError("private details")

    @sdk.monitor(project="Chatbot")
    async def process(index):
        run_id = sdk.current_run_id()
        await asyncio.sleep(0)
        assert sdk.current_run_id() == run_id
        sdk.record_tool(f"tool{index}")
        if index:
            raise original
        return run_id

    async def drive():
        return await asyncio.gather(process(0), process(1), return_exceptions=True)

    ok, failure = asyncio.run(drive())
    assert failure is original
    runs = {run["events"][1]["tool_name"]: run for run in batches}
    assert runs["tool0"]["run_id"] == ok != runs["tool1"]["run_id"]
    failed = runs["tool1"]["events"][-1]
    assert failed["event_type"] == "run_failed" and failed["error_type"] == "TimeoutError"
    assert "private details" not in str(batches)


def test_export_failure_does_not_change_sync_or_async_behavior(monkeypatch, batches, caplog):
    def broken(*args):
        raise OSError("private network error")

    monkeypatch.setattr(sdk, "_send", broken)
    original = ValueError("private application error")

    @sdk.monitor(project="Demo")
    def sync(fail):
        if fail:
            raise original
        return 17

    @sdk.monitor(project="Demo")
    async def async_fn(fail):
        if fail:
            raise original
        return 42

    assert sync(False) == 17 and asyncio.run(async_fn(False)) == 42
    with pytest.raises(ValueError) as thrown:
        sync(True)
    assert thrown.value is original
    with pytest.raises(ValueError) as thrown:
        asyncio.run(async_fn(True))
    assert thrown.value is original
    assert "private" not in caplog.text and "offline-only" not in caplog.text
    assert sdk.current_run_id() is None


def test_bounded_components_and_bad_measurements(batches):
    @sdk.monitor(project="Demo")
    def collect():
        assert not sdk.record_tool("bad", duration_ms=float("nan"))
        assert not sdk.record_llm(provider="X", model="m", input_tokens=True)
        assert not sdk.record_llm(provider="X", model="m", input_tokens=1, cached_tokens=2)
        assert not sdk.record_tool("invalid", success="false")
        for _ in range(70):
            sdk.record_tool("lookup")

    collect()
    assert len(batches[0]["events"]) == 64
    assert batches[0]["dropped_events"] == 8
    assert batches[0]["events"][-1]["event_type"] == "run_completed"


def test_sdk_refuses_remote_plain_http_before_opening_connection(monkeypatch):
    monkeypatch.setattr(sdk, "HTTPConnection", lambda *a, **kw: pytest.fail("Unexpected connection"))
    with pytest.raises(ValueError):
        sdk._send("http://example.invalid", "offline", b"{}")
