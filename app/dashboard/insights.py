"""On-demand quality checks and saved findings for a single execution."""

import streamlit as st
from pydantic import ValidationError

from app.core import public
from app.dashboard.api_client import APIClientError
from app.dashboard.ui import (
    API, RUNS, card, focus_history, header, history, navigate, post, read, reset_runs, safe, snapshot, stamp,
)
from app.diagnostics.schemas import DiagnosticReport
from app.evaluation.schemas import EvaluationResult

METHODS = {"rule_based": "Rule-based heuristic", "llm_judge": "LLM judge"}
SEVERITY = {"critical": "red", "high": "red", "medium": "orange", "low": "blue"}


def _picker():
    s = st.session_state
    left, right = st.columns([1, 2])
    search = left.text_input("Run ID", key="insight_search", placeholder="Search by UUID",
                             icon=":material/search:", on_change=reset_runs)
    page = history(search, 25)
    if not page:
        return None
    options = {str(item.run_id): item for item in page.items}
    if not options:
        st.info("No executions found. Check the project and run ID or start in Playground.")
        return None
    ids = list(options)
    if not search and s.selected_run and s.selected_run not in options:
        # A run opened on an older Monitoring page may not be in the recent list.
        selected = history(s.selected_run, 1)
        if selected and selected.items:
            options[s.selected_run] = selected.items[0]
            ids.insert(0, s.selected_run)

    def label(key):
        run = options[key]
        return safe(f"{run.agent_name}  ·  {stamp(run.started_at)}  ·  {key[:8]}")

    selected_id = right.selectbox("Execution", ids, key="insight_run", required=True,
                                  index=ids.index(s.selected_run) if s.selected_run in ids else 0,
                                  format_func=label, help="Latest 25 runs. Search by full run ID for older executions.")
    if selected_id != s.selected_run:
        focus_history(selected_id)
        s.selected_run = selected_id
    run = options[selected_id]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"Run ID · {selected_id}")
        st.button("Open Monitoring", key="insight_trace", icon=":material/monitor_heart:",
                  on_click=navigate, args=("Monitoring", selected_id, run.project))
    return run


def _submit(path, payload, schema, message):
    try:
        return post(path, payload, schema, message)
    except APIClientError as error:
        if error.status_code == 422:
            st.warning("Insufficient data. Enter a question and final answer for this run.")
        elif error.status_code in (502, 503):
            st.error("The configured service is unavailable. Try the rule-based option or check FastAPI.")
        else:
            st.error(str(error))
    except ValidationError:
        st.error("Unexpected response. Refresh the saved history before retrying.")
    return None


def _assessment(result):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(METHODS.get(result.evaluator, "Other evaluator"), color="blue")
        if result.passed is None:
            st.badge("Unscored", color="gray")
        elif result.passed:
            st.badge("Passed", color="green")
        else:
            st.badge("Below threshold", color="orange")
    score = result.overall_score
    st.metric("Overall quality", "N/A" if score is None else f"{score:.1f} / 100")
    if score is not None:
        st.progress(score / 100)
    with st.grid(2, min_column_width=165):
        for label, value in (
            ("Answer relevance", result.relevance_score), ("Correctness", result.correctness_score),
            ("Faithfulness", result.faithfulness_score), ("Context relevance", result.context_relevance_score),
            ("Hallucination risk ↓", result.hallucination_score),
        ):
            with st.container(gap="xsmall"):
                st.text(f"{label}   ·   " + ("N/A" if value is None else f"{value:.0%}"))
                if value is not None:
                    st.progress(value)
    st.caption("Lower risk is better. Missing scores are excluded from the average.")
    if result.feedback:
        st.markdown("**Feedback**")
        st.text(safe(result.feedback))
    suggestions = result.metadata.get("suggestions")
    if isinstance(suggestions, list) and suggestions:
        st.markdown("**Suggested improvements**")
        for item in suggestions:
            st.text("•  " + safe(item))


def _saved(path, schema, run, created):
    run_id = run.run_id
    evaluation = schema is EvaluationResult
    field = "evaluation_id" if evaluation else "report_id"
    kind = "evaluation" if evaluation else "report"
    if created:
        if created.run_id != run_id:
            raise APIClientError("The backend returned a result for another execution.")
        snapshot.clear()
        read.clear(path, list[schema], project=run.project)
    try:
        items = read(path, list[schema], project=run.project)
    except (APIClientError, ValidationError):
        if not created:
            raise
        st.warning("Previous results could not be loaded. Refresh data to retry.")
        items = []
    if any(item.run_id != run_id for item in items):
        raise APIClientError("The backend returned history for another execution.")
    saved = {str(getattr(item, field)): item for item in reversed(items)}
    key = f"saved_{kind}_{run_id}"
    if created:
        identifier = str(getattr(created, field))
        saved[identifier] = created
        st.session_state[key] = identifier
        st.success(f"Saved new {kind}.")
    if not saved:
        st.info(f"No saved {kind} for this execution yet.")
        return None

    def label(identifier):
        item = saved[identifier]
        method = METHODS.get(item.evaluator, "Other evaluator") if evaluation else item.overall_status.title()
        return f"{stamp(item.timestamp)}  ·  {method}  ·  {identifier[:8]}"

    chosen = st.selectbox(f"Saved {kind} ({len(saved)})", list(saved), format_func=label, key=key, required=True)
    return saved[chosen]


def _evaluation(run):
    path = f"{RUNS}/{run.run_id}/evaluations"
    left, right = st.columns([1, 1.15])
    result = None
    with left, card("evaluate"):
        st.subheader("Evaluate a response")
        method = st.segmented_control("Evaluator", list(METHODS), format_func=METHODS.get,
                                      key="evaluator", required=True, default="rule_based")
        judge = method == "llm_judge"
        if judge:
            st.warning("This sends the evaluation inputs to the configured model and may incur charges.")
        else:
            st.caption("Local keyword and reference checks can miss paraphrases and contradictions.")
        with st.form(f"evaluate_{run.run_id}", border=False, enter_to_submit=False):
            if public.budget:
                st.caption(f"Blank fields use captured text. Up to {public.budget.limits.prompt_chars:,} "
                           "characters across the fields you enter.")
            else:
                st.caption("Blank fields use captured text. Supply both fields for SDK runs without content.")
            payload = {"evaluator": method}
            for field, name in (("question", "Question"), ("answer", "Final answer"),
                                ("reference_answer", "Reference answer (optional)"),
                                ("context", "Supporting context (optional)")):
                text = st.text_area(name, height=80, key=f"{field}_{run.run_id}").strip()
                if text:
                    payload[field] = text
            if st.form_submit_button("Run LLM judge" if judge else "Run evaluation", type="primary",
                                     icon=":material/fact_check:", key="evaluate"):
                result = _submit(path, payload, EvaluationResult, "Evaluating response…")
    with right, card("scores"):
        st.subheader("Quality scores")
        saved = _saved(path, EvaluationResult, run, result)
        if saved:
            _assessment(saved)


def _explain(report):
    key = str(report.report_id)
    ai = report.metadata.get("ai_explanation")
    if st.button("Explain findings with AI", key=f"explain_{key}", icon=":material/auto_awesome:"):
        response = _submit(f"{API}/diagnostics/{key}/explanation", {}, dict, "Explaining findings…")
        if response is not None:
            st.session_state.explanation = (key, response)
    st.caption("Sends sanitized findings to the configured model. Provider charges may apply.")
    cached = st.session_state.get("explanation")
    if cached and cached[0] == key:
        ai = cached[1]
    if isinstance(ai, dict):
        explanation = ai.get("explanation")
        if not isinstance(explanation, dict):
            st.warning("The AI explanation is unavailable. The rule-based report is unchanged.")
            stage = ai.get("metadata", {}).get("stage")
            if stage == "configuration":
                st.caption("Check the default model and provider configuration on the API server.")
            elif stage == "response":
                st.caption("The model response did not match the required explanation format.")
            elif stage == "model":
                st.caption("The model call or JSON parsing failed. Check the API server logs.")
            return
        st.badge("AI-generated explanation", color="violet")
        for field, title in (("what_went_wrong", "What went wrong"), ("possible_cause", "Possible cause"),
                             ("recommended_improvement", "Recommended improvement")):
            st.markdown(f"**{title}**")
            st.text(safe(explanation.get(field) or "Unknown from the available evidence."))


def _diagnostics(run):
    path = f"{RUNS}/{run.run_id}/diagnostics"
    with card("reports"):
        st.subheader("Rule-based diagnostics")
        st.caption("Checks recorded operations and the latest saved evaluation. No model call is needed.")
        created = None
        if st.button("Generate report", icon=":material/troubleshoot:", type="primary", key="diagnose"):
            created = _submit(path, {}, DiagnosticReport, "Checking execution…")
        report = _saved(path, DiagnosticReport, run, created)
        if not report:
            return
        st.badge(report.overall_status.title(),
                 color={"healthy": "green", "warning": "orange", "critical": "red"}[report.overall_status])
        st.text(safe(report.summary))
        if report.findings:
            _explain(report)
    for severity, color in SEVERITY.items():
        group = [finding for finding in report.findings if finding.severity == severity]
        if not group:
            continue
        st.badge(f"{severity.title()}  ·  {len(group)}", color=color)
        for finding in group:
            with card(str(finding.finding_id), gap="xsmall"):
                st.text(safe(finding.category.replace("_", " ").title()))
                st.text(safe(finding.title))
                st.text(safe(finding.description))
                if finding.evidence:
                    st.caption("Evidence")
                    st.code(safe("\n".join(finding.evidence)), language=None, wrap_lines=True)
                if finding.likely_cause:
                    st.caption("Likely cause")
                    st.text(safe(finding.likely_cause))
                st.markdown("**Recommended action**")
                st.text(safe(finding.recommendation))


def render():
    header("Insights", "Assess answer quality and investigate failures", projects=True)
    with card("selection"):
        run = _picker()
    if not run:
        return
    view = st.segmented_control("Analysis", ["Evaluation", "Diagnostics"], required=True,
                                default="Evaluation", key="analysis", label_visibility="collapsed")
    if view == "Evaluation":
        _evaluation(run)
    else:
        _diagnostics(run)
