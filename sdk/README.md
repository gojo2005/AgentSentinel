# AgentSentinel Python SDK

Install from the repository root into the external application's Python 3.11+ environment.

```powershell
python -m pip install .\sdk
```

Set `AGENTSENTINEL_INGEST_API_KEY` to the same private, random value on FastAPI and in the external application. Leave it empty on FastAPI to disable ingestion. Use a separate secret from your model provider keys.

Set `AGENTSENTINEL_ENDPOINT` in the external process to the base URL, such as `http://127.0.0.1:8000` locally or an HTTPS URL for remote use. The SDK reads process environment variables directly. It does not load dotenv files. Run `python examples/external_app.py` to send two simulated traces.

```python
from agentsentinel import monitor, record_llm, record_tool

@monitor(project="NEXORA")
def research_agent(question):
    return agent.invoke(question)
```

The same decorator works with `async def`. Call `current_run_id()` from inside the decorated function to correlate local logs with AgentSentinel. Instrument individual calls inside that function or its helpers when you have actual measurements.

```python
record_tool("lookup", duration_ms=lookup_ms, success=True)
record_llm(provider="Groq", model="openai/gpt-oss-20b", duration_ms=elapsed_ms,
           input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens)
```

Use static, non-sensitive labels. Omit unknown counts. Each reporter returns whether it added the event to the local batch. Arguments, return values, raw exception messages and stack traces stay local.

## Delivery and filtering

- The SDK sends one JSON request to `POST /api/v1/ingest/events` with the `X-API-Key` header when the function exits. The batch contains `project`, `agent_name`, `run_id`, `events` and `dropped_events`. Replaying an identical batch adds no events.
- One batch holds a start, up to 62 component events and one terminal event within 64 KiB. Excess events are counted on the start event. Metrics cover recorded calls only.
- Delivery is best effort with a one-second socket timeout and no durable queue. The caller waits for delivery. Async functions offload HTTP to a thread. Delivery failures do not change return values or application exceptions.
- Filter by exact project in Monitoring, Insights or Overview, or pass `?project=NEXORA` to `GET /api/v1/executions` or `GET /api/v1/analytics/overview`. Use 1–64 letters, digits, spaces, underscores, dots or hyphens starting with an ASCII letter or digit. `Playground` is reserved for built-in runs.
- The shared key controls ingestion only. Project filters organize data and provide no access control. Keep dashboard and read APIs in a trusted environment.
