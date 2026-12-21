"""One server-side snapshot for every Overview panel."""

from datetime import datetime, timedelta, timezone

import streamlit as st

from app.api.schemas.execution import ExecutionSummary
from app.dashboard.ui import NA, card, coverage, duration, header, money, navigate, number, run_table, safe, snapshot

INDIGO = "#5254DB"


def _metrics(data):
    runs = data["total_executions"]
    terminal = runs - data["incomplete_executions"]
    rate = data["success_rate"]
    calls = data["total_llm_calls"]
    timed = data["latency_sample_count"]
    values = [
        ("Total runs", "layers", number(runs), f"{data['incomplete_executions']:,} incomplete"),
        ("Success rate", "check_circle", NA if rate is None else f"{rate:.1%}",
         f"{terminal:,} finished run{'s' if terminal != 1 else ''}" if terminal else "No finished runs"),
        ("Average latency", "timer", duration(data["average_latency_ms"]),
         f"{timed:,}/{terminal:,} timed" if terminal else "No finished runs"),
        ("Total tokens", "token", number(data["known_total_tokens"]),
         coverage(data["calls_with_total"], calls)),
        ("Estimated cost", "payments", money(data["known_estimated_cost_usd"]),
         coverage(data["calls_with_cost"], calls)),
    ]
    with st.grid(5, min_column_width=159, gap="small"):
        for label, icon, value, caption in values:
            with card(icon, gap="xsmall", height="stretch"):
                st.metric(label, value, icon=f":material/{icon}:")
                st.caption(caption)


def _trends(data):
    daily = [d for d in data["daily"] if d["runs"] is not None]
    st.subheader("Execution trends")
    st.caption("Runs by start date · Up to 90 most recent active days")
    if not daily:
        st.info("Daily run counts are unavailable.")
        return
    st.echarts_chart({
        "dataset": {"source": [{"Date": row["date"], "Runs": row["runs"]} for row in daily]},
        "grid": {"left": 8, "right": 14, "top": 22, "bottom": 6, "containLabel": True},
        "tooltip": {"trigger": "axis", "renderMode": "richText"},
        "xAxis": {"type": "category", "axisTick": {"show": False},
                  "axisLabel": {"hideOverlap": True, "margin": 14}},
        "yAxis": {"type": "value", "minInterval": 1, "splitNumber": 4,
                  "splitLine": {"lineStyle": {"type": "dashed", "color": "#E5EAF4"}}},
        "series": [{"type": "bar", "name": "Runs", "barMaxWidth": 46,
                    "encode": {"x": "Date", "y": "Runs"},
                    "itemStyle": {"color": INDIGO, "borderRadius": [5, 5, 0, 0]}}],
    }, height=220, key="trends", alt="Execution counts per active UTC date")


def _outcomes(data):
    st.subheader("Run outcomes")
    counts = {"Completed": data["successful_executions"], "Failed": data["failed_executions"],
              "Incomplete": data["incomplete_executions"]}
    st.echarts_chart({
        "dataset": {"source": [{"Outcome": label, "Runs": count} for label, count in counts.items()]},
        "color": ["#0A9D76", "#E2505D", "#E6A233"],
        "title": {"text": number(data["total_executions"]), "subtext": "Total runs",
                  "left": "center", "top": "29%", "itemGap": 4,
                  "textStyle": {"fontSize": 23, "color": "#19243B"}},
        "tooltip": {"trigger": "item", "formatter": "{b}  {c} ({d}%)", "renderMode": "richText"},
        "series": [{"type": "pie", "radius": ["55%", "76%"], "center": ["50%", "42%"],
                    "encode": {"itemName": "Outcome", "value": "Runs"},
                    "label": {"show": False}, "itemStyle": {"borderWidth": 2, "borderColor": "#fff"}}],
    }, height=190, key="outcomes", alt="Completed, failed and incomplete runs")
    with st.container(horizontal=True, horizontal_alignment="center", gap="xsmall"):
        for (label, count), color in zip(counts.items(), ("green", "red", "orange")):
            st.badge(f"{label}  {count:,}", color=color)


def _models(data):
    with card("models"):
        st.subheader("Model usage")
        total = data["total_llm_calls"]
        if not total:
            st.caption("No model calls recorded for this selection.")
            return
        rows = sorted(data["model_breakdown"], key=lambda r: -r["total_llm_calls"])
        st.caption(f"Share of {total:,} recorded model call{'s' if total != 1 else ''}")
        values = [(safe(row["model"] or "Unknown model"), safe(row["provider"] or "Unknown provider"),
                   row["total_llm_calls"]) for row in rows[:5]]
        if len(rows) > 5:
            values.append(("Other models", "", sum(r["total_llm_calls"] for r in rows[5:])))
        with st.grid(3, min_column_width=220):
            for model, provider, count in values:
                with st.container(gap="xsmall"):
                    st.text(model)
                    st.progress(count / total)
                    st.caption(f"{provider}  ·  {count:,} call{'s' if count != 1 else ''}  ·  {count / total:.1%}")


def render():
    header("Overview", "Execution volume, reliability and spend", projects=True, dates=True)
    s = st.session_state
    today = datetime.now(timezone.utc).date()
    start = end = None
    if s.date_range == "Custom dates":
        dates = st.date_input("Run start dates (UTC)", (today - timedelta(days=6), today),
                              key="custom_dates", persist_state="session")
        if len(dates) != 2:
            st.info("Choose both dates to load this period.")
            return
        start, end = dates
    elif s.date_range != "All time":
        start, end = today - timedelta(days=6 if s.date_range == "Last 7 days" else 29), today
    data = snapshot(s.project, start and start.isoformat(), end and end.isoformat())
    _metrics(data)
    if not data["total_executions"]:
        with card("empty"):
            st.subheader("No executions in this view")
            st.caption("Try another project or date range, or run a prompt in the Playground.")
            st.button("Open Playground", on_click=navigate, args=("Playground",), type="primary")
        return
    left, right = st.columns([1.8, 1])
    with left, card("trends", height="stretch"):
        _trends(data)
    with right, card("outcomes", height="stretch"):
        _outcomes(data)
    _models(data)
    with card("recent"):
        st.subheader("Recent executions")
        run_table([ExecutionSummary.model_validate(row) for row in data["recent_executions"]], recent=True)
