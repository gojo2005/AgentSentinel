"""Deterministic diagnostics over recorded events and the latest evaluation."""

import re
from uuid import UUID

from app.core.sanitization import redact_configured_secrets
from app.core.thresholds import Thresholds
from app.detection.failure_detector import FailureDetector
from app.diagnostics.schemas import DiagnosticFinding, DiagnosticReport
from app.evaluation.schemas import EvaluationResult
from app.monitoring.schemas import ExecutionEvent
from app.monitoring.tool_errors import ISSUES, recorded_issue
from app.monitoring.usage import UsageTotals, extract_token_usage


# Only infer a possible cause from a recorded error type or explicit error signal.
_CAUSES = (
    (r"\b(?:API)?TimeoutError\b|\btimed out\b", "The operation may have exceeded its timeout."),
    (r"\bRateLimitError\b|\brate limit exceeded\b", "A rate limit may have blocked the request."),
    (r"\bAuthenticationError\b|\binvalid api key\b", "The service may have rejected the credentials."),
    (r"\bZeroDivisionError\b", "A calculation may have used a zero divisor."),
)

_QUALITY_FIELDS = (
    "relevance_score", "correctness_score", "context_relevance_score",
    "faithfulness_score", "hallucination_score", "overall_score",
)


def _failure_finding(events: list[ExecutionEvent], category: str, title: str,
                     recommendation: str, code: str | None = None) -> DiagnosticFinding:
    """Group repeated failures and keep terminal evidence separate from components."""
    issue = ISSUES.get(code)
    evidence = []
    for event in events:
        fields = [f"event_type={event.event_type}"]
        for name in ("tool_name", "provider", "model", "error"):
            value = getattr(event, name)
            if name == "error" and issue:
                value = issue.title
            if value:
                fields.append(f"{name}={value}")
        evidence.append(", ".join(fields))
    evidence = list(dict.fromkeys(redact_configured_secrets(evidence)))
    errors = redact_configured_secrets([event.error for event in events if event.error])
    causes = [cause for pattern, cause in _CAUSES
              if any(re.search(pattern, error, re.IGNORECASE) for error in errors)]
    return DiagnosticFinding(
        category=category, severity="critical" if category == "run_failure" else "high",
        title=issue.title if issue else title,
        description=f"{len(events)} failed event(s) recorded for this operation.",
        evidence=evidence, likely_cause=issue.cause if issue else (causes[0] if len(causes) == 1 else None),
        recommendation=issue.action if issue else recommendation,
        metadata={"failed_events": len(events), **({"error_category": code} if code else {})},
    )


def _quality_findings(result: EvaluationResult, limits: Thresholds) -> list[DiagnosticFinding]:
    """Evaluate only known dimensions, preserving the method behind each signal."""
    findings = []
    method = {"rule_based": "Lexical heuristic", "llm_judge": "LLM judge"}.get(
        result.evaluator, "Recorded evaluation"
    )
    rules = (
        ("relevance_score", limits.min_relevance, "low_relevance", "Low response relevance",
         "Check whether the answer directly addresses the question, allowing for paraphrases."),
        ("correctness_score", limits.min_correctness, "low_correctness", "Low correctness",
         "Compare the response against the reference and check for equivalent wording."),
        ("hallucination_score", limits.max_hallucination_risk, "high_hallucination",
         "High hallucination risk", "Check unsupported claims against the supplied context."),
        ("overall_score", limits.min_quality, "low_overall_score", "Low overall evaluation score",
         "Review the available component scores and feedback before revising the answer."),
    )
    for field, limit, category, title, recommendation in rules:
        score = getattr(result, field)
        risk = field == "hallucination_score"
        if score is None or not (score >= limit if risk else score < limit):
            continue
        evidence = f"{field}={score:g} {'>=' if risk else '<'} {limit:g}"
        overall = field == "overall_score"
        # A one-dimensional average is the same signal as its sole component.
        dimensions = result.metadata.get("scored_dimensions")
        if overall and len(findings) == 1 and isinstance(dimensions, list) and len(dimensions) == 1:
            findings[0].evidence.append(evidence)
            findings[0].metadata[field] = score
            continue
        findings.append(DiagnosticFinding(
            category=category,
            severity="medium" if overall and score >= limits.high_severity_below else "high",
            title=title, description=f"{method} flagged this score for review.",
            evidence=[evidence], recommendation=recommendation,
            metadata={field: score, "threshold": limit},
        ))
    return findings


class RuleBasedDiagnosticEngine:
    """Report observed issues. Missing information is tracked separately."""

    def __init__(self, thresholds: Thresholds | None = None) -> None:
        self._failure_detector = FailureDetector()
        self._thresholds = thresholds

    def diagnose(
        self, run_id: UUID, events: list[ExecutionEvent],
        evaluation: EvaluationResult | None = None,
    ) -> DiagnosticReport:
        if any(event.run_id != run_id for event in events):
            raise ValueError("All events must match the supplied run_id.")
        if evaluation is not None and evaluation.run_id != run_id:
            raise ValueError("The evaluation run_id must match the supplied run_id.")

        limits = self._thresholds or Thresholds.configured()
        analysis = self._failure_detector.analyze_run(events)
        findings: list[DiagnosticFinding] = []
        if not events and evaluation is None:
            findings.append(DiagnosticFinding(
                category="insufficient_data", severity="medium", title="Insufficient execution data",
                description="Neither execution events nor evaluation results were available.",
                evidence=["No events or evaluation supplied."],
                recommendation="Check event collection and the selected run ID.",
            ))
        if events and analysis["overall_status"] == "unknown":
            findings.append(DiagnosticFinding(
                category="incomplete_execution", severity="medium",
                title="Execution has no confirmed outcome",
                description="The execution may still be running or its trace may be incomplete.",
                evidence=["No valid terminal status was recorded."],
                recommendation="Check whether the run is active and verify event delivery.",
            ))

        failures = [event for event in events if event.status == "failure"]
        for types, category, title, action in (
            (("run_failed", "run_completed"), "run_failure", "Agent run failed",
             "Inspect the terminal error and the preceding failed operations before retrying."),
            (("llm_call",), "llm_failure", "LLM call failed",
             "Check the model error, provider configuration, availability and request limits."),
            (("tool_call",), "tool_failure", "Tool execution failed",
             "Validate the tool arguments and check its dependencies before retrying."),
        ):
            groups = {}
            for event in failures:
                if event.event_type in types:
                    code = recorded_issue(event) if category == "tool_failure" else None
                    groups.setdefault(code, []).append(event)
            for code, matching in groups.items():
                findings.append(_failure_finding(matching, category, title, action, code))

        duration = analysis["total_duration_ms"]
        if duration is not None and duration > limits.max_latency_ms:
            findings.append(DiagnosticFinding(
                category="high_execution_duration", severity="medium", title="High execution duration",
                description="Recorded end-to-end latency exceeded the configured limit.",
                evidence=[f"duration_ms={duration:g} > {limits.max_latency_ms:g}"],
                recommendation="Compare model and tool durations to identify the slowest step.",
                metadata={"terminal_durations_ms": [duration], "threshold": limits.max_latency_ms},
            ))

        usage = UsageTotals()
        for event in events:
            if event.event_type == "llm_call":
                usage.add(extract_token_usage(event.metadata), None)
        tokens = usage.known_total_tokens
        if tokens is not None and tokens > limits.max_tokens:
            findings.append(DiagnosticFinding(
                category="high_token_usage", severity="medium", title="High token consumption",
                description="Recorded model calls alone exceeded the run token budget.",
                evidence=[f"known_total_tokens={tokens} > {limits.max_tokens}",
                          f"Totals available for {usage.calls_with_total}/{usage.total_llm_calls} calls."],
                recommendation="Inspect the largest prompts and outputs for repeated context or retries.",
                metadata={"known_total_tokens": tokens, "threshold": limits.max_tokens},
            ))

        missing = [name for name in _QUALITY_FIELDS
                   if evaluation is None or getattr(evaluation, name) is None]
        if evaluation is not None:
            findings.extend(_quality_findings(evaluation, limits))
        status = "warning" if findings else "healthy"
        if any(finding.severity == "critical" for finding in findings):
            status = "critical"
        summary = (". ".join(f.title for f in findings) + "." if findings
                   else "No issues detected in the available evidence.")
        if len(missing) == len(_QUALITY_FIELDS):
            summary += " Response quality was not assessed."
        elif missing:
            summary += " Some quality metrics were unavailable."
        return DiagnosticReport(
            run_id=run_id, overall_status=status, findings=findings, summary=summary,
            metadata={
                "total_events": len(events), "total_duration_ms": duration,
                "known_total_tokens": tokens, "calls_with_total": usage.calls_with_total,
                "total_llm_calls": usage.total_llm_calls,
                "evaluation_id": str(evaluation.evaluation_id) if evaluation else None,
                "evaluator": evaluation.evaluator if evaluation else None,
                "quality_coverage": ("unassessed" if len(missing) == len(_QUALITY_FIELDS)
                                     else "partial" if missing else "complete"),
                "unavailable_metrics": missing,
            },
        )
