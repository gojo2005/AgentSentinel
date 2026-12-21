"""One quality formula for lexical and model-based assessments."""

from uuid import UUID

from app.core.thresholds import Thresholds
from app.evaluation.schemas import EvaluationResult


def score_response(
    run_id: UUID, evaluator: str, *, relevance: float | None, correctness: float | None,
    context_relevance: float | None, faithfulness: float | None, feedback: str,
    metadata: dict | None = None,
) -> EvaluationResult:
    """Use each available dimension once. Risk is the inverse of grounding."""
    scores = {
        "relevance": relevance, "correctness": correctness,
        "context_relevance": context_relevance, "faithfulness": faithfulness,
    }
    available = {name: score for name, score in scores.items() if score is not None}
    overall = round(100 * sum(available.values()) / len(available), 12) if available else None
    limits = Thresholds.configured()
    suggestions = []
    if not available:
        suggestions.append("Provide a specific question and a substantive answer to evaluate.")
    if relevance is not None and relevance < limits.min_relevance:
        suggestions.append("Address the main question directly in the first sentence.")
    if correctness is not None and correctness < limits.min_correctness:
        suggestions.append("Compare the answer with the reference and check any differences.")
    if faithfulness is not None and faithfulness < 1:
        suggestions.append("Verify unsupported terms or claims against the supplied context.")
    if context_relevance is not None and context_relevance < limits.min_relevance:
        suggestions.append("Provide passages that address the question more directly.")
    if correctness is None:
        suggestions.append("Supply a reference answer to check correctness.")
    if faithfulness is None:
        suggestions.append("Supply relevant context to assess grounding.")
    if not suggestions:
        suggestions.append("Check the answer against an independent example before relying on it.")
    return EvaluationResult(
        run_id=run_id, evaluator=evaluator, relevance_score=relevance,
        correctness_score=correctness, context_relevance_score=context_relevance,
        faithfulness_score=faithfulness,
        hallucination_score=round(1 - faithfulness, 12) if faithfulness is not None else None,
        overall_score=overall, passed=overall >= limits.min_quality if overall is not None else None,
        feedback=feedback, metadata={
            **(metadata or {}), "scoring_version": 2, "scored_dimensions": list(available),
            "suggestions": suggestions[:3], "pass_threshold": limits.min_quality,
        },
    )
