# AgentSentinel

### AI Agent Observability, Evaluation & Diagnostics Platform

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C)
![LiteLLM](https://img.shields.io/badge/LLM-LiteLLM_SDK-6E56CF)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![SQLite](https://img.shields.io/badge/Storage-SQLite-003B57)

AgentSentinel is a lightweight, provider-independent platform for monitoring AI agents, evaluating LLM responses, tracking inference costs and diagnosing execution failures.

It supports multi-model comparison through LiteLLM and external application monitoring through a standalone Python SDK.

An agent can complete successfully even when an underlying tool fails. AgentSentinel makes these failures visible through execution traces, evaluation metrics and actionable diagnostics.

[Dashboard](#dashboard) · [Architecture](#architecture) · [Quick start](#quick-start) · [SDK](#connect-an-application) · [Metrics](#reading-the-metrics) · [Limitations](#limitations)

## Dashboard

| Section | What you can do |
| --- | --- |
| **Overview** | Filter by project and date to examine success rates, latency, tokens, estimated cost, and model distribution. |
| **Playground** | Send a prompt to one model, or compare two side by side with separate traces. |
| **Monitoring** | Search by run ID, filter history, and inspect model and tool calls in order. |
| **Insights** | Evaluate a saved response, diagnose failures, and request an AI explanation. |

**Try a failure case:** in Playground, ask the agent to use the calculator to divide 100 by zero. If the agent invokes the tool and handles the error, Monitoring can show a failed calculator call inside a completed run. Then open **Insights → Diagnostics → Generate report**.

## Architecture

```mermaid
flowchart TD
    subgraph Clients
        UI[Streamlit dashboard]
        External[External Python app] --> SDK[AgentSentinel SDK]
    end
    subgraph Backend[FastAPI backend]
        API[API routes]
        Ingest[Authenticated ingestion]
        Agent[LangGraph assistant]
        Eval[Evaluation and diagnostics]
        Logger[Event logger]
        Store[SQLAlchemy repositories]
    end
    UI --> API
    SDK --> Ingest
    API --> Agent
    API --> Eval
    Agent --> Tools[Calculator, local search, mock weather]
    Agent --> LLM[LiteLLM Python SDK]
    Eval -. Optional model calls .-> LLM
    LLM --> Providers[Groq, Gemini, OpenAI, Anthropic]
    Agent --> Logger
    Logger --> Store
    Ingest --> Store
    API <--> Store
    Eval <--> Store
    Store <--> DB[(SQLite)]
```

### A tool-assisted run

Monitoring happens during the run. Evaluation and diagnostics run only when requested.

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant API as FastAPI
    participant Agent as LangGraph
    participant Model as LiteLLM
    participant Tool as Calculator
    participant DB as Storage
    User->>UI: Submit a question
    UI->>API: POST /api/v1/agent/run
    API->>Agent: Start run
    Agent->>DB: Record run start
    Agent->>Model: Request next action
    Model-->>Agent: Request calculation
    Agent->>DB: Record model call
    Agent->>Tool: Evaluate expression
    Tool-->>Agent: Return result
    Agent->>DB: Record tool call
    Agent->>Model: Supply tool result
    Model-->>Agent: Final answer
    Agent->>DB: Record model call and completion
    Agent-->>API: Return answer
    API-->>UI: Answer and run ID
    opt User requests analysis
        User->>UI: Evaluate or diagnose
        UI->>API: Request analysis for run ID
        API->>DB: Load run and save results
        API-->>UI: Scores or findings
    end
```

## Technology stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Interface | Streamlit | Dashboard |
| API | FastAPI | Agent runs and event ingestion |
| Agent | LangGraph | Model and tool workflow |
| Model access | LiteLLM Python SDK | Calls to model providers |
| Validation | Pydantic | Event and result schemas |
| Persistence | SQLAlchemy, SQLite | Run and event storage |
| Migrations | Alembic | Schema changes |
| Testing | pytest | Test runner |

## Quick start

Use Python 3.11 and PowerShell. Clone this repository using its GitHub **Code** menu, then open a terminal in the repository root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force data | Out-Null
```

Configure a provider in your local `.env`, and keep credentials out of version control. The ingestion key is needed only for the SDK.

```dotenv
AGENTSENTINEL_LLM_PROVIDER=groq
GROQ_MODEL=openai/gpt-oss-20b
GROQ_API_KEY=replace_with_your_key
DATABASE_URL=sqlite:///./data/agentsentinel.db
AGENTSENTINEL_INGEST_API_KEY=replace_with_a_private_value
```

**Terminal 1:** apply migrations and start the API.

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --reload
```

**Terminal 2:** start the dashboard from the same directory.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/dashboard/main.py
```

Open the [dashboard](http://localhost:8501), [API docs](http://127.0.0.1:8000/docs), [health check](http://127.0.0.1:8000/health), or [model discovery](http://127.0.0.1:8000/api/v1/models). Comparing models makes two independent runs and may incur provider charges.

## Password-free Render service

Use a single Python web service with build command `python -m pip install -r requirements.txt`,
start command `python -m app.asgi` and health path `/health`. This starts one Uvicorn worker,
runs Alembic, and mounts Streamlit and FastAPI on Render's assigned port. Keep the
two development servers above private. They use the original shared workspace.

Set these values in Render's environment settings. Keep provider keys in secret values.

```dotenv
PYTHON_VERSION=3.11.16
AGENTSENTINEL_LLM_PROVIDER=groq
GROQ_MODEL=openai/gpt-oss-20b
GROQ_API_KEY=<Groq secret>
GEMINI_API_KEY=<Gemini secret>
```

Set a separate `AGENTSENTINEL_INGEST_API_KEY` only to enable SDK ingestion.
SDK and pre-existing traces remain hidden from public sessions. Visitors can see runs,
evaluations and diagnostics created with their signed browser cookie. API clients
should open `/` first and retain the cookie. Treat it as private. Clearing it loses
access to that history. Prompts and answers are stored in SQLite and inference
inputs go to the selected provider. Avoid submitting sensitive information.

The optional settings in [.env.example](.env.example) default to 10 model attempts
per rolling hour and 100 across the service per UTC day. The session carries a
quota identifier derived from the Render proxy's visitor address when available.
Browsers sharing an address may share the hourly allowance. Without an address,
the limit applies to the anonymous session. These are best-effort restrictions
on anonymous visitors. Use provider-side spending limits where available.

Each comparison leg, tool follow-up, LLM judge and AI explanation counts separately,
including failed provider attempts. Rules use no model calls. Defaults allow 2,000
characters per prompt or across explicit evaluation fields, 512 output tokens and
a 20-second timeout per call, and three model turns per agent run.

**Restarts reset both counters and invalidate signed sessions.** Keep one worker
and one instance. [Render Free storage is ephemeral](https://render.com/docs/free),
so spin-down, restarts and redeploys can also erase the SQLite database.

## Connect an application

With the external application's Python environment active, install the SDK from the AgentSentinel repository root.

```powershell
python -m pip install ./sdk
```

Generate a private ingestion API key locally.

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

Configure the same key as `AGENTSENTINEL_INGEST_API_KEY` in AgentSentinel and the external application. Restart the backend after changing it.

In the external application, set these before the SDK is imported. The key must match the backend's value.

```powershell
$env:AGENTSENTINEL_ENDPOINT = "http://127.0.0.1:8000"
$env:AGENTSENTINEL_INGEST_API_KEY = "replace_with_a_private_value"
```

```python
from agentsentinel import monitor

@monitor(project="ResearchDemo")
def research_agent(question: str) -> str:
    if not question.strip():
        raise ValueError("A question is required")
    return "Simulated research result"

print(research_agent("How does retrieval work?"))
```

Filter **Monitoring** by **ResearchDemo** to see the run.

| Captured by the decorator | Requires explicit instrumentation |
| --- | --- |
| Sync and async runs, duration, status, safe error details | Model calls and token counts via `record_llm()`, tool operations via `record_tool()` |

The [external application example](examples/external_app.py) shows successful and failed runs. The SDK sends events to `POST /api/v1/ingest/events`.

## Reading the metrics

| Metric | Definition |
| --- | --- |
| Success rate | `completed / (completed + failed)`. Incomplete runs are counted separately. |
| Latency | Average and P95 of known end-to-end durations. P95 uses nearest rank and needs at least 20 samples. |
| Tokens | Sum of available usage across model calls. Coverage shows how many calls reported complete usage. |
| Estimated cost | Available input and output tokens priced at model rates. Failed calls count in the coverage denominator. |

Unknown values remain unavailable, so check coverage before comparing totals.

### Response quality

**Rule-based evaluation** compares text locally. **LLM-as-a-Judge** sends evaluation inputs to the configured model on request.

| Question | Signal |
| --- | --- |
| Does the answer address the question? | Answer relevance |
| Does it match an expected answer? | Correctness (needs a reference) |
| Does the context support the answer? | Faithfulness and hallucination risk |
| Does the context help answer the question? | Context relevance |

Overall quality excludes unavailable metrics. If an external run has no captured text, supply the question and answer in Insights. Rule-based diagnostics can investigate operational failures without an evaluation. AI explanations are optional and may incur charges.

## Performance benchmark

Measured during a local synthetic benchmark of the analytics endpoint.

| Metric | Result |
| --- | ---: |
| Executions | 1,000 |
| Execution events | 5,000 |
| Analytics API requests per snapshot | 1 |
| SQL queries per snapshot | 3 |
| Median endpoint latency | 211.81 ms |

Results reflect an early local benchmark and may vary with hardware, workload and application configuration.

## Core API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Service health |
| GET | `/api/v1/models` | Model discovery |
| POST | `/api/v1/agent/run` | Execute an agent |
| POST | `/api/v1/agent/compare` | Compare two models |
| GET | `/api/v1/executions` | Retrieve execution history |
| POST | `/api/v1/ingest/events` | Ingest external application events |

Interactive API documentation is available at `/docs`.

## Limitations

- Rule-based checks can miss paraphrases, and model judgments can be wrong.
- Costs are estimates and can differ from provider billing.
- SDK delivery is best effort, so an unavailable backend can leave gaps in a trace.
- Project filters organize records but do not enforce per-project access control.

## Tests

With pytest installed in the project environment, run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
## Author

**Prithvi Raj Mukhiya**  
Electronics and Communication Engineering, IIIT Kota  
Interests include Generative AI, LLM systems, Retrieval-Augmented Generation, Agentic AI, Machine Learning, and AI Engineering.

