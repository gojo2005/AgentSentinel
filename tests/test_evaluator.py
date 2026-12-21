"""Unit tests for the deterministic rule-based evaluator."""

from uuid import uuid4

import pytest

from app.evaluation.evaluator import RuleBasedEvaluator


@pytest.fixture
def evaluator() -> RuleBasedEvaluator:
    """Provide a fresh evaluator for each test."""
    return RuleBasedEvaluator()


def test_exact_reference_answer_match_scores_one(
    evaluator: RuleBasedEvaluator,
) -> None:
    result = evaluator.evaluate(
        question="What is the capital of France?",
        answer="Paris is the capital of France.",
        run_id=uuid4(),
        reference_answer=" paris is the capital of france! ",
    )

    assert result.correctness_score == 1.0


def test_different_reference_answer_scores_zero(
    evaluator: RuleBasedEvaluator,
) -> None:
    result = evaluator.evaluate(
        question="What is the capital of France?",
        answer="Paris",
        run_id=uuid4(),
        reference_answer="Lyon",
    )

    assert result.correctness_score == 0.0


def test_missing_reference_answer_has_no_correctness_score(
    evaluator: RuleBasedEvaluator,
) -> None:
    result = evaluator.evaluate(
        question="Name a planet.",
        answer="Mars",
        run_id=uuid4(),
    )

    assert result.correctness_score is None


def test_context_scores_are_within_zero_and_one(
    evaluator: RuleBasedEvaluator,
) -> None:
    result = evaluator.evaluate(
        question="What color is the sky?",
        answer="The sky is usually blue.",
        run_id=uuid4(),
        context="The sky often appears blue during the day.",
    )

    assert result.context_relevance_score is not None
    assert 0.0 <= result.context_relevance_score <= 1.0
    assert result.hallucination_score is not None
    assert 0.0 <= result.hallucination_score <= 1.0


def test_missing_context_has_no_context_scores(
    evaluator: RuleBasedEvaluator,
) -> None:
    result = evaluator.evaluate(
        question="What color is the sky?",
        answer="The sky is blue.",
        run_id=uuid4(),
    )

    assert result.context_relevance_score is None
    assert result.hallucination_score is None


def test_empty_question_raises_value_error(
    evaluator: RuleBasedEvaluator,
) -> None:
    with pytest.raises(ValueError, match="question"):
        evaluator.evaluate("", "An answer.", uuid4())


def test_empty_answer_raises_value_error(
    evaluator: RuleBasedEvaluator,
) -> None:
    with pytest.raises(ValueError, match="answer"):
        evaluator.evaluate("A question?", "  \n", uuid4())


def test_whitespace_only_reference_answer_raises_value_error(
    evaluator: RuleBasedEvaluator,
) -> None:
    with pytest.raises(
        ValueError,
        match="reference_answer must not be empty when provided",
    ):
        evaluator.evaluate(
            "A question?",
            "An answer.",
            uuid4(),
            reference_answer=" \t ",
        )


def test_overall_score_stays_within_zero_and_one_hundred(
    evaluator: RuleBasedEvaluator,
) -> None:
    result = evaluator.evaluate(
        question="What color is the sky?",
        answer="Blue",
        run_id=uuid4(),
        reference_answer="Blue",
        context="The sky is blue.",
    )

    assert result.overall_score is not None
    assert 0.0 <= result.overall_score <= 100.0


def test_evaluator_name_is_rule_based(
    evaluator: RuleBasedEvaluator,
) -> None:
    result = evaluator.evaluate(
        question="Name a planet.",
        answer="Mars",
        run_id=uuid4(),
    )

    assert result.evaluator == "rule_based"


def test_context_relevance_is_independent_of_answer_and_risk_is_not_counted_twice(evaluator):
    result = evaluator.evaluate("red planet", "red sand", uuid4(), context="red planet")
    assert result.context_relevance_score == 1
    assert result.relevance_score == result.faithfulness_score == result.hallucination_score == 0.5
    assert result.overall_score == pytest.approx(200 / 3)
    assert result.metadata["scored_dimensions"] == ["relevance", "context_relevance", "faithfulness"]
    assert result.metadata["suggestions"]


def test_no_usable_words_produce_no_pass_or_grounding(evaluator):
    result = evaluator.evaluate("What is it?", "It is.", uuid4(), context="The planet Mars")
    assert result.overall_score is result.passed is None
    assert result.faithfulness_score is result.hallucination_score is None
    assert result.metadata["scored_dimensions"] == []


def test_configured_quality_threshold_controls_pass(evaluator, monkeypatch):
    monkeypatch.setenv("AGENTSENTINEL_MIN_QUALITY", "50")
    assert evaluator.evaluate("red planet", "red", uuid4()).passed is True
    monkeypatch.setenv("AGENTSENTINEL_MIN_QUALITY", "51")
    assert evaluator.evaluate("red planet", "red", uuid4()).passed is False


@pytest.mark.parametrize("amount", ["$25 million", "USD 25,000,000", "$25.00M", "25 million dollars"])
def test_short_reference_within_grounded_sentence(evaluator, amount):
    result = evaluator.evaluate(
        "How much funding did NovaMind raise?",
        f"According to the context provided, NovaMind raised **{amount}** in Series A funding.",
        uuid4(), "$25 million", "NovaMind raised $25 million in Series A funding.",
    )
    assert result.correctness_score == result.faithfulness_score == 1
    assert result.relevance_score == result.context_relevance_score == 1
    assert result.hallucination_score == 0 and result.passed
    assert result.timestamp.utcoffset().total_seconds() == 0


@pytest.mark.parametrize("claim", [
    "raised $50 million", "raised $125 million", "raised $25 billion", "raised €25 million",
    "didn't raise $25 million", "never raised $25 million", "raised $25 million or $50 million",
])
def test_conflicting_claim_defeats_keyword_overlap(evaluator, claim):
    result = evaluator.evaluate(
        "How much funding did NovaMind raise?", f"NovaMind {claim} in Series A funding.",
        uuid4(), "$25 million", "NovaMind raised $25 million in Series A funding.",
    )
    assert result.correctness_score == result.faithfulness_score == 0
    assert result.hallucination_score == 1 and result.passed is False


@pytest.mark.parametrize(("reference", "answer"), [
    ("₹1.5 crore", "The cost was INR 15,000,000."),
    ("INR 1.5 crore", "The cost was Rs. 1,50,00,000."),
    ("€2,500", "Based on the supplied information, the price was 2.5 thousand euros."),
    ("12.5%", "The margin is 12.50 percent."),
    ("Paris", "The capital of France is Paris."),
])
def test_normalized_reference_variants(evaluator, reference, answer):
    result = evaluator.evaluate("What is the answer?", answer, uuid4(), reference)
    assert result.correctness_score == 1 and result.faithfulness_score is None


def test_negative_reference_and_partial_support(evaluator):
    result = evaluator.evaluate("Is the gate open?", "The gate is not open. The lock costs $40.",
                                uuid4(), "The gate is not open", "The gate is not open. The lock costs $30.")
    assert result.correctness_score == 1
    assert 0 < result.faithfulness_score < 1
    assert evaluator.evaluate("Is it open?", "The gate is not open.", uuid4(), "open").correctness_score == 0


def test_unrelated_passage_does_not_ground_an_incorrect_amount(evaluator):
    result = evaluator.evaluate(
        "How much did Cedar raise?", "Cedar raised $8M.", uuid4(), "$3 million",
        "Cedar raised $3 million. Maple raised $8 million.",
    )
    assert result.correctness_score == result.faithfulness_score == 0
