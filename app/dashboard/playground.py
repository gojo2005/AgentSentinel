"""Explicit single and paired agent submissions."""

import streamlit as st
from pydantic import ValidationError

from app.api.schemas.agent import AgentRunResponse, CompareResponse, ModelList, ModelResult
from app.core import public
from app.dashboard.api_client import APIClientError
from app.dashboard.ui import API, card, detail, duration, header, money, navigate, number, post, read, safe, totals
from app.monitoring.schemas import PLAYGROUND_PROJECT


def _picker(models, slot, previous=None):
    preferred = next((m for m in models if m.configured and m.id != previous), models[0])
    providers = list(dict.fromkeys(m.provider for m in models))
    left, right = st.columns([1, 2])
    provider = left.selectbox("Provider", providers, index=providers.index(preferred.provider),
                              key=f"provider_{slot}", format_func=safe, required=True)
    choices = {m.id: m for m in models if m.provider == provider}
    ids = list(choices)
    index = ids.index(preferred.id) if preferred.id in ids else 0
    chosen = right.selectbox("Model", ids, index=index, key=f"model_{slot}_{provider}", required=True,
                             format_func=lambda key: safe(choices[key].model))
    selection = choices[chosen]
    if not selection.configured:
        st.warning("This model needs provider credentials on the backend.")
    return selection


def _single(prompt, model):
    result = post(f"{API}/agent/run", {"question": prompt, "model": model.id, "provider": model.provider},
                  AgentRunResponse, "Running the agent…")
    # Single-run responses have no accounting. Fetch the trace once, retaining
    # the answer even if the monitoring endpoint is temporarily unavailable.
    stats = {"duration_ms": None, "input_tokens": None, "output_tokens": None,
             "total_tokens": None, "estimated_cost_usd": None}
    complete = result.monitoring_complete is not False
    try:
        trace = detail(result.run_id)
        stats["duration_ms"] = trace.summary.duration_ms
        usage = totals(trace.events)
        calls = usage.total_llm_calls
        for field in ("input", "output", "total"):
            if calls and getattr(usage, f"calls_with_{field}") == calls:
                stats[f"{field}_tokens"] = getattr(usage, f"known_{field}_tokens")
        if calls and usage.calls_with_cost == calls:
            stats["estimated_cost_usd"] = usage.known_estimated_cost_usd
    except (APIClientError, ValidationError):
        complete = False
    return ModelResult(run_id=result.run_id, status=result.status, answer=result.answer,
                       error=None, provider=model.provider, model=model.model,
                       monitoring_complete=complete, **stats)


def _response(result, index):
    with card(f"response_{index}", height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(safe(result.provider))
            failed = result.status == "failed"
            st.badge(result.status.title(), color="red" if failed else "green")
        st.text(safe(result.model))
        if failed:
            st.error(result.error if result.error in public.MESSAGES.values() else
                     "Agent execution failed. Inspect the trace for available error details.")
        elif result.answer:
            st.markdown(safe(result.answer), unsafe_allow_html=False)
        else:
            st.caption("No answer returned.")
        if not result.monitoring_complete:
            st.warning("Trace incomplete. Some measurements or events may be unavailable.")
        st.space("stretch")
        with st.grid(3, min_column_width=105):
            st.metric("Latency", duration(result.duration_ms))
            st.metric("Tokens", number(result.total_tokens))
            st.metric("Est. cost", money(result.estimated_cost_usd))
        st.caption(f"Run ID · {result.run_id}")
        with st.container(horizontal=True):
            for section, icon in (("Monitoring", "monitor_heart"), ("Insights", "lightbulb")):
                st.button(f"Open {section}", icon=f":material/{icon}:", key=f"{section}_{index}",
                          on_click=navigate, args=(section, result.run_id, PLAYGROUND_PROJECT))


def _sdk():
    with st.expander("Connect Your Application", icon=":material/code:"):
        st.markdown("**1. Install the Python SDK** from the repository root in your app’s environment.")
        st.code("python -m pip install ./sdk", language="bash")
        st.markdown("**2. Configure the application.** Set the same dedicated ingestion secret on the "
                    "API server and in your app. Use HTTPS outside localhost. Keep provider keys separate.")
        st.code('AGENTSENTINEL_ENDPOINT=http://127.0.0.1:8000\n'
                'AGENTSENTINEL_INGEST_API_KEY=<private-ingestion-key>', language="bash")
        st.markdown("**3. Decorate your entry point.** Replace `agent` with your application’s agent.")
        st.code('from agentsentinel import monitor\n\n'
                '@monitor(project="Research")\n'
                'def answer(question):\n'
                '    return agent.invoke(question)', language="python")
        st.caption("The decorator sends run boundaries without prompts or responses. Use record_llm "
                   "and record_tool for measured operations.")
        if public.budget:
            st.caption("SDK traces are private and do not appear in public browser sessions.")


def render():
    header("Playground", "Run a prompt or compare two models on the same task")
    try:
        models = read(f"{API}/models", ModelList).models
    except APIClientError:
        _sdk()
        raise
    if not models:
        st.info("No models found. Check the model configuration on the server.")
        _sdk()
        return
    models = sorted(models, key=lambda m: (not m.configured, not m.is_default))
    with card("composer"):
        mode = st.segmented_control("Mode", ["Single Model", "Compare Models"],
                                    default="Single Model", required=True, key="mode",
                                    label_visibility="collapsed", persist_state="session")
        compare = mode == "Compare Models"
        if compare:
            first, second = st.columns(2)
            with first:
                st.caption("MODEL A")
                left = _picker(models, "a")
            with second:
                st.caption("MODEL B")
                right = _picker(models, "b", left.id)
            selected = [left, right]
        else:
            selected = [_picker(models, "single")]
        duplicate = compare and selected[0].id == selected[1].id
        if duplicate:
            st.warning("Choose two different models to compare.")
        with st.form("prompt_form", border=False, enter_to_submit=False):
            maximum = public.budget.limits.prompt_chars if public.budget else 4000
            prompt = st.text_area("Prompt", height=150, max_chars=maximum, key="prompt",
                                  placeholder="Ask the agent a question or give it a task…")
            with st.container(horizontal=True, vertical_alignment="center"):
                submitted = st.form_submit_button(
                    "Compare models" if compare else "Run prompt", icon=":material/play_arrow:",
                    type="primary", key="execute", disabled=duplicate or not all(m.configured for m in selected),
                )
                st.caption("Two independent runs" if compare else "One agent run")
    if submitted:
        if not prompt.strip():
            st.warning("Enter a prompt to run the agent.")
        elif not duplicate and all(m.configured for m in selected):
            try:
                if compare:
                    response = post(f"{API}/agent/compare", {
                        "question": prompt.strip(), "models": [m.id for m in selected],
                    }, CompareResponse, "Running both models…")
                    results = response.results
                else:
                    results = [_single(prompt.strip(), selected[0])]
                st.session_state[mode] = (safe(prompt.strip()), results)
            except (APIClientError, ValidationError) as exc:
                st.error(str(exc) if isinstance(exc, APIClientError) else "Unexpected agent response.")
                st.caption("No new result was saved here. Check Monitoring before retrying.")
    if mode in st.session_state:
        question, results = st.session_state[mode]
        st.subheader("Last comparison" if compare else "Last response")
        st.text(question)
        if compare:
            for index, column in enumerate(st.columns(2)):
                with column:
                    _response(results[index], index)
        else:
            _response(results[0], 0)
    _sdk()
