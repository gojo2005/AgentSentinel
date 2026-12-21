"""Session-scoped reads, navigation, and shared presentation helpers."""

import json
import math
from datetime import datetime, timezone
from decimal import Decimal
from uuid import UUID

import streamlit as st
from pydantic import TypeAdapter

from app.api.schemas.execution import ExecutionDetailResponse, ExecutionFilters, ExecutionListResponse
from app.core.sanitization import redact_configured_secrets
from app.dashboard.api_client import APIClientError, AgentSentinelAPIClient, fetch_overview
from app.monitoring.usage import UsageTotals, extract_token_usage, recorded_cost

API = "/api/v1"
RUNS = f"{API}/executions"
NA = "N/A"
STATUS = {"completed": "Completed", "failed": "Failed", "running": "Incomplete"}


@st.cache_data(scope="session", ttl=20, max_entries=24, show_spinner=False)
def read(path, schema, **params):
    """Cache validated GETs for this session only. Failed requests are never cached."""
    query = {key: value for key, value in params.items() if value is not None}
    with st.spinner("Loading data…"):
        payload = AgentSentinelAPIClient().get(path, params=query or None)
    return TypeAdapter(schema).validate_python(payload)


@st.cache_data(scope="session", ttl=30, max_entries=8, show_spinner="Loading overview…")
def snapshot(project, start, end):
    return fetch_overview(AgentSentinelAPIClient(), project, start, end)


def refresh():
    read.clear()
    snapshot.clear()


def post(path, payload, schema, message):
    """Called only from a submit or button event. Never cache or retry writes."""
    try:
        with st.spinner(message):
            result = AgentSentinelAPIClient().post(path, json=payload)
    finally:
        if path.startswith(f"{API}/agent/"):
            # Even a failed request can leave a trace in Monitoring.
            refresh()
    return TypeAdapter(schema).validate_python(result)


def focus_history(run_id=None):
    """Synchronize persisted filters before Monitoring widgets render."""
    s = st.session_state
    s.page = 0
    s.status = None
    s.model_filter = None
    s.run_search = str(run_id) if run_id else ""


def navigate(section, run_id=None, project=None):
    state = st.session_state
    state.section = section
    if run_id:
        state.selected_run = str(run_id)
        state.project = project
        state.project_filter = project
        state.insight_search = str(run_id) if section == "Insights" else ""
        state.pop("insight_run", None)
        focus_history(run_id)


def reset_runs():
    s = st.session_state
    s.selected_run = None
    s.page = 0
    s.pop("insight_run", None)


def _change_project():
    s = st.session_state
    s.project = s.project_filter
    focus_history()
    s.insight_search = ""
    reset_runs()


def header(title, description, *, projects=False, dates=False):
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.title(title)
            st.caption(description)
        if projects:
            filters = read(f"{RUNS}/filters", ExecutionFilters)
            options = list(filters.projects)
            current = st.session_state.project
            if current and current not in options:
                options.append(current)
            st.session_state.setdefault("project_filter", current)
            st.selectbox(
                "Project", options, index=None, format_func=safe,
                placeholder="All projects", icon=":material/folder_open:", width=230,
                key="project_filter", label_visibility="collapsed", accept_new_options=True,
                on_change=_change_project,
            )
            if dates:
                st.selectbox("Date range", ["All time", "Last 7 days", "Last 30 days", "Custom dates"],
                             width=175, icon=":material/date_range:", label_visibility="collapsed",
                             key="date_range", persist_state="session")
            return filters


def card(name, **kwargs):
    return st.container(key=f"card_{name}", border=False, **kwargs)


def duration(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return NA
    return f"{value / 1000:,.2f} s" if value >= 1000 else f"{value:.4g} ms"


def number(value):
    return f"{value:,}" if type(value) is int and value >= 0 else NA


def money(value):
    if value is None:
        return NA
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        return NA
    if amount == 0:
        return "$0.00"
    if amount < Decimal("0.00000001"):
        return f"${amount:.3E}"
    if amount >= 1:
        return f"${amount:,.2f}"
    return "$" + f"{amount:.8f}".rstrip("0")


def stamp(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        # Older SQLite timestamps were stored as naive UTC.
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%d %b %Y, %H:%M:%S")


def safe(value):
    """Render API-controlled payloads only as plain, redacted text."""
    value = redact_configured_secrets(value)
    return value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False, default=str)


def detail(run_id):
    trace = read(f"{RUNS}/{run_id}", ExecutionDetailResponse)
    if str(trace.summary.run_id) != str(run_id) or any(e.run_id != trace.summary.run_id for e in trace.events):
        raise APIClientError("The backend returned events for a different run.")
    return trace


def totals(events):
    usage = UsageTotals()
    for event in events:
        if event.event_type == "llm_call":
            usage.add(extract_token_usage(event.metadata.get("token_usage")),
                      recorded_cost(event.metadata.get("estimated_cost")), event.status == "failure")
    return usage


def coverage(count, calls):
    if not calls:
        return "No model calls"
    if not count:
        return "Unavailable"
    if count < calls:
        return f"Partial · {count}/{calls} calls"
    return "1 recorded call" if calls == 1 else f"All {calls:,} calls"


def history(search, limit, offset=0, **filters):
    run_id = None
    if search.strip():
        try:
            run_id = str(UUID(search.strip()))
        except ValueError:
            st.warning("Enter a full run UUID or clear the search field.")
            return None
    return read(RUNS, ExecutionListResponse, project=st.session_state.project,
                run_id=run_id, limit=limit, offset=offset, **filters)


def _open_row(key, rows, recent):
    click = st.session_state[key]
    if click is None or not 0 <= click.row < len(rows):
        return
    run_id, project = rows[click.row]
    if recent:
        navigate("Monitoring", run_id, project)
    else:
        st.session_state.selected_run = run_id


def run_table(items, *, recent=False):
    """Actions reference the displayed snapshot even if a new run arrives."""
    key = "recent_details" if recent else "inspect"
    refs = [(str(item.run_id), item.project) for item in items]
    rows = [{
        "Run ID": f"{str(item.run_id)[:8]}…{str(item.run_id)[-4:]}", "Agent": safe(item.agent_name),
        "Project": safe(item.project), "Status": [STATUS[item.status]],
        "Latency": duration(item.duration_ms), "Started (UTC)": stamp(item.started_at),
        "Action": "View details" if recent else "Inspect",
    } for item in items]
    st.dataframe(
        rows, key=f"{key}_table", hide_index=True, row_height=43, height="content",
        column_config={
            "Run ID": st.column_config.TextColumn(width=128),
            "Status": st.column_config.MultiselectColumn(
                options=list(STATUS.values()), color=["green", "red", "orange"], width=122,
            ),
            "Started (UTC)": st.column_config.TextColumn(width=183),
            "Action": st.column_config.ButtonColumn(
                "Trace", width=110, key=key, on_click=_open_row, args=(key, refs, recent),
            ),
        },
        alt="Recent runs" if recent else "Filtered execution history",
    )
