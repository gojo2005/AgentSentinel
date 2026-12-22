"""Application workflow for evaluating and persisting an execution."""

from collections.abc import Callable
from typing import Literal, Protocol
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.public import PublicLimit
from app.core.workflow_errors import (
    EvaluationConfigurationError,
    EvaluationFailedError,
    EvaluationPersistenceError,
    ExecutionNotFoundError,
    log_workflow_failure,
)
from app.evaluation.evaluator import RuleBasedEvaluator
from app.evaluation.inputs import recorded_inputs, usable_text
from app.evaluation.llm_judge import LLMJudge
from app.evaluation.schemas import EvaluationResult
from app.storage.event_repository import ExecutionEventRepository
from app.storage.evaluation_repository import EvaluationResultRepository

EvaluationMethod = Literal["rule_based", "llm_judge"]


class InsufficientEvaluationData(ValueError):
    """Neither the request nor stored events contain an evaluable pair."""


class EvaluationRunner(Protocol):
    """Common evaluation interface used by both available evaluators."""

    def evaluate(
        self,
        question: str,
        answer: str,
        run_id: UUID,
        reference_answer: str | None = None,
        context: str | None = None,
    ) -> EvaluationResult:
        """Return a result for the supplied execution content."""


class EvaluationService:
    """Coordinate execution lookup, evaluation, and result persistence."""

    def __init__(
        self,
        session: Session,
        *,
        rule_evaluator: EvaluationRunner | None = None,
        llm_judge_factory: Callable[[], EvaluationRunner] | None = None,
    ) -> None:
        """Create a workflow with injectable evaluators for deterministic tests."""
        self._events = ExecutionEventRepository(session)
        self._results = EvaluationResultRepository(session)
        self._rule_evaluator = (
            RuleBasedEvaluator() if rule_evaluator is None else rule_evaluator
        )
        self._llm_judge_factory = (
            LLMJudge if llm_judge_factory is None else llm_judge_factory
        )

    def evaluate_run(
        self,
        run_id: UUID,
        *,
        question: str | None = None,
        answer: str | None = None,
        reference_answer: str | None = None,
        context: str | None = None,
        evaluator: EvaluationMethod = "rule_based",
        project: str | None = None,
    ) -> EvaluationResult:
        """Evaluate a known run and save a new historical result."""
        for field, value in (("question", question), ("answer", answer),
                             ("reference_answer", reference_answer), ("context", context)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field} must not be empty when provided.")
        supplied = {"question": question is not None, "answer": answer is not None}
        if evaluator not in {"rule_based", "llm_judge"}:
            raise ValueError("evaluator must be 'rule_based' or 'llm_judge'.")
        try:
            exists = self._events.run_exists(run_id, project)
            if exists and (question is None or answer is None):
                stored_question, stored_answer = recorded_inputs(self._events.run_boundaries(run_id))
                question = question or stored_question
                answer = answer or stored_answer
        except Exception as error:
            correlation_id = log_workflow_failure("evaluation_lookup", error)
            raise EvaluationFailedError(
                "Evaluation could not be completed.",
                correlation_id,
            ) from error
        if not exists:
            raise ExecutionNotFoundError("Execution not found.")

        question, answer = usable_text(question), usable_text(answer)
        if not question or not answer:
            raise InsufficientEvaluationData("Supply a question and final answer for this run.")

        runner = self._rule_evaluator
        if evaluator == "llm_judge":
            try:
                runner = self._llm_judge_factory()
            except Exception as error:
                correlation_id = log_workflow_failure("llm_judge_configuration", error)
                raise EvaluationConfigurationError(
                    "The configured LLM judge is unavailable.", correlation_id,
                ) from error
        try:
            result = runner.evaluate(
                question=question, answer=answer, run_id=run_id,
                reference_answer=usable_text(reference_answer), context=usable_text(context),
            )
        except PublicLimit:
            raise
        except Exception as error:
            correlation_id = log_workflow_failure(f"{evaluator}_evaluation", error)
            raise EvaluationFailedError("Evaluation could not be completed.", correlation_id) from error
        if result.run_id != run_id:
            error = ValueError("Evaluator returned a result for another run.")
            correlation_id = log_workflow_failure("evaluation_association", error)
            raise EvaluationFailedError(
                "Evaluation could not be completed.",
                correlation_id,
            ) from error
        result.metadata["input_sources"] = {
            field: "explicit" if explicit else "execution" for field, explicit in supplied.items()
        }
        try:
            return self._results.save(result)
        except Exception as error:
            correlation_id = log_workflow_failure("evaluation_persistence", error)
            raise EvaluationPersistenceError(
                "Evaluation result could not be saved.",
                correlation_id,
            ) from error
