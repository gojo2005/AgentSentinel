"""Bounded execution history and a single chronological trace."""

import streamlit as st

from app.dashboard.ui import (
    STATUS, card, coverage, detail, duration, header, history, money, navigate,
    number, reset_runs, run_table, safe, stamp, totals,
)
from app.monitoring.tool_errors import ISSUES, recorded_issue
from app.monitoring.usage import extract_token_usage, recorded_cost

EVENTS = {
    "run_started": ("Run started", "play_circle"),
    "llm_call": ("Model call", "psychology"),
    "tool_call": ("Tool call", "build"),
    "run_completed": ("Run completed", "check_circle"),
    "run_failed": ("Run failed", "error"),
}


def _event(event, index):
    title, icon = EVENTS[event.event_type]
    failed = event.status == "failure" or event.event_type == "run_failed"
    at = stamp(event.timestamp)
    label = f"{index:02d}  ·  {title}  ·  {at}  ·  {duration(event.duration_ms)}"
    if failed:
        label = f":red[Failed]  ·  {label}"
    elif event.status == "success":
        label += "  ·  :green[Success]"
    with st.expander(label, icon=f":material/{icon}:", expanded=failed):
        if event.event_type == "llm_call":
            st.text(safe(" / ".join(filter(None, (event.provider, event.model))) or "Unknown model"))
            usage = extract_token_usage(event.metadata.get("token_usage"))
            cost = recorded_cost(event.metadata.get("estimated_cost"))
            with st.grid(4, min_column_width=125):
                for key in ("input", "output", "total"):
                    st.metric(f"{key.title()} tokens", number(usage[f"{key}_tokens"]))
                st.metric("Est. cost", money(cost))
        elif event.event_type == "tool_call":
            st.text(safe(event.tool_name or "Unknown tool"))
            scope = event.metadata.get("duration_scope")
            if scope != "individual" and event.duration_ms is not None:
                st.caption("Shared tool batch duration" if scope == "tool_batch" else "Tool timing scope unknown")
        issue = ISSUES.get(recorded_issue(event)) if failed and event.event_type == "tool_call" else None
        if failed:
            st.error(issue.title if issue else "Operation failed")
        if issue:
            st.caption(issue.action)
        elif event.error:
            st.code(safe(event.error), language=None, wrap_lines=True)
        for field, value in (("Input", event.input), ("Output", event.output)):
            if value is not None:
                st.caption(field)
                text = safe(value)
                st.code(text[:6000] + ("… [truncated]" if len(text) > 6000 else ""),
                        language=None, wrap_lines=True)
        if event.input is None and event.output is None:
            st.caption("No content captured for this event.")


def _trace(run_id):
    trace = detail(run_id)
    run = trace.summary
    usage = totals(trace.events)
    with card("trace"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Execution details")
            st.badge(STATUS[run.status], color={"completed": "green", "failed": "red", "running": "orange"}[run.status])
            st.button("Open Insights", key="trace_insights", icon=":material/lightbulb:",
                      on_click=navigate, args=("Insights", run_id, run.project))
        st.text(safe(f"{run.project}  /  {run.agent_name}"))
        st.caption(f"Run ID · {run_id}   ·   Started {stamp(run.started_at)} UTC")
        with st.grid(4, min_column_width=140):
            st.metric("Latency", duration(run.duration_ms))
            st.metric("Model calls", number(usage.total_llm_calls))
            st.metric("Total tokens", number(usage.known_total_tokens))
            st.metric("Estimated cost", money(usage.known_estimated_cost_usd))
        st.caption(f"Tokens · {coverage(usage.calls_with_total, usage.total_llm_calls)}   |   "
                   f"Cost · {coverage(usage.calls_with_cost, usage.total_llm_calls)}")
        if any(e.metadata.get("dropped_events") for e in trace.events):
            st.warning("The SDK dropped some events. Totals cover recorded calls only.")
        st.divider()
        st.subheader("Execution timeline")
        failures = sum(e.status == "failure" for e in trace.events)
        if failures:
            st.badge(f"{failures} failed event{'s' if failures != 1 else ''}", color="red", icon=":material/error:")
        for index, event in enumerate(sorted(trace.events, key=lambda e: e.timestamp), 1):
            _event(event, index)


def _move(delta):
    s = st.session_state
    s.page = max(0, s.page + delta)
    s.selected_run = None


def render():
    filters = header("Monitoring", "Search recorded executions and inspect individual operations", projects=True)
    s = st.session_state
    with card("history"):
        search, status, model, size = st.columns([2, 1, 1.5, 0.7])
        query = search.text_input("Run ID", placeholder="Search by UUID", icon=":material/search:",
                                  key="run_search", on_change=reset_runs, persist_state="session")
        choice = status.selectbox("Status", list(STATUS), format_func=STATUS.get,
                                  index=None, placeholder="All statuses", key="status",
                                  on_change=reset_runs, persist_state="session")
        selected = model.selectbox("Model", filters.models, index=None, placeholder="All models",
                                   key="model_filter", format_func=safe, accept_new_options=True, on_change=reset_runs,
                                   persist_state="session")
        limit = size.selectbox("Rows", [10, 20, 50], key="page_size", on_change=reset_runs,
                               persist_state="session", required=True)
        page = history(query, limit, s.page * limit, model=selected, status=choice)
        if page is None:
            return
        if page.items:
            run_table(page.items)
        else:
            st.info("No matching executions. Clear a filter or run a prompt in Playground.")
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="right"):
            pages = max(1, (page.total + limit - 1) // limit)
            st.caption(f"{page.total:,} matching run{'s' if page.total != 1 else ''}  ·  Page {s.page + 1} of {pages}")
            st.button("Previous", icon=":material/chevron_left:", on_click=_move, args=(-1,), disabled=s.page == 0)
            st.button("Next", icon=":material/chevron_right:", icon_position="right", on_click=_move,
                      args=(1,), disabled=page.offset + len(page.items) >= page.total)
    if not page.items:
        return
    ids = [str(item.run_id) for item in page.items]
    if s.selected_run not in ids:
        s.selected_run = ids[0] if query.strip() or len(ids) == 1 else None
    if s.selected_run:
        _trace(s.selected_run)
    else:
        st.caption("Choose Inspect on a run to open its timeline.")
