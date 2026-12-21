"""Provider-independent aggregation of AgentSentinel evaluation results."""

from collections import Counter

from app.evaluation.schemas import EvaluationResult, EvaluationSummary


class EvaluationAggregator:
    """Calculate aggregate metrics for a collection of evaluation results."""

    def aggregate(
        self,
        results: list[EvaluationResult],
    ) -> EvaluationSummary:
        """Return averages, pass rate, and evaluator counts for the results."""
        def average(field: str) -> float | None:
            values = [score for result in results if (score := getattr(result, field)) is not None]
            return sum(values) / len(values) if values else None

        pass_results = [
            result.passed
            for result in results
            if result.passed is not None
        ]

        return EvaluationSummary(
            total_evaluations=len(results),
            average_correctness_score=average("correctness_score"),
            average_relevance_score=average("relevance_score"),
            average_context_relevance_score=average("context_relevance_score"),
            average_faithfulness_score=average("faithfulness_score"),
            average_hallucination_score=average("hallucination_score"),
            average_overall_score=average("overall_score"),
            pass_rate=(
                sum(passed is True for passed in pass_results) / len(pass_results)
                if pass_results
                else None
            ),
            evaluator_breakdown=dict(Counter(result.evaluator for result in results)),
        )
