"""Persistence operations for evaluation results."""

from uuid import UUID

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.evaluation.schemas import EvaluationResult
from app.storage.execution_queries import project_run_ids, visible
from app.storage.models import EvaluationResultORM

# Keep internal fields separate from arbitrary metadata supplied by older clients.
_FAITHFULNESS = "_agentsentinel_faithfulness"


class EvaluationResultRepository:
    """Read and write evaluation results using an injected SQLAlchemy session."""

    def __init__(self, session: Session) -> None:
        """Store the session supplied by the caller."""
        self._session = session

    def save(self, result: EvaluationResult) -> EvaluationResult:
        """Persist a result and return its validated Pydantic representation."""
        record = EvaluationResultORM(
            evaluation_id=result.evaluation_id,
            run_id=result.run_id,
            timestamp=result.timestamp,
            correctness_score=result.correctness_score,
            relevance_score=result.relevance_score,
            context_relevance_score=result.context_relevance_score,
            hallucination_score=result.hallucination_score,
            overall_score=result.overall_score,
            passed=result.passed,
            feedback=result.feedback,
            evaluator=result.evaluator,
            metadata_json={
                **result.metadata,
                **({_FAITHFULNESS: result.faithfulness_score}
                   if result.faithfulness_score is not None else {}),
            },
        )
        try:
            self._session.add(record)
            self._session.commit()
            self._session.refresh(record)
        except Exception:
            self._session.rollback()
            raise
        return self._to_schema(record)

    def get_by_id(self, evaluation_id: UUID) -> EvaluationResult | None:
        """Return the result with the given ID, or None if it does not exist."""
        statement = select(EvaluationResultORM).where(
            EvaluationResultORM.evaluation_id == evaluation_id
        )
        record = self._session.scalars(visible(statement, EvaluationResultORM)).first()
        if record is None:
            return None
        return self._to_schema(record)

    def get_by_run_id(self, run_id: UUID) -> list[EvaluationResult]:
        """Return results for one run ordered by timestamp ascending."""
        statement = (
            select(EvaluationResultORM)
            .where(EvaluationResultORM.run_id == run_id)
            .order_by(EvaluationResultORM.timestamp.asc())
        )
        records = self._session.scalars(visible(statement, EvaluationResultORM)).all()
        return [self._to_schema(record) for record in records]

    def latest_for_run(self, run_id: UUID) -> EvaluationResult | None:
        """Use the indexed run and timestamp, with a deterministic tie breaker."""
        model = EvaluationResultORM
        row = self._session.scalar(
            visible(select(model), model).where(model.run_id == run_id)
            .order_by(model.timestamp.desc(), model.evaluation_id.desc()).limit(1)
        )
        return self._to_schema(row) if row else None

    def statistics(self, project: str | None = None, *, run_ids=None) -> dict:
        """Return score averages and pass rate, excluding missing values."""
        model = EvaluationResultORM
        fields = ("overall_score", "correctness_score", "relevance_score",
                  "context_relevance_score", "hallucination_score")
        path = f"$.{_FAITHFULNESS}"
        faith = func.json_extract(model.metadata_json, path)
        numeric = func.json_type(model.metadata_json, path).in_(("integer", "real"))
        query = select(
            func.count(), func.avg(model.passed),
            *(func.avg(getattr(model, field)) for field in fields),
            func.avg(case((numeric & faith.between(0, 1), faith))),
        )
        query = visible(query, EvaluationResultORM)
        if run_ids is not None:
            query = query.where(model.run_id.in_(run_ids))
        elif project:
            query = query.where(model.run_id.in_(project_run_ids(project)))
        row = self._session.execute(query).one()
        return {"evaluation_count": row[0], "pass_rate": row[1],
                "evaluation_averages": dict(zip((*fields, "faithfulness_score"), row[2:]))}

    def page(self, limit: int, offset: int, status: str | None, evaluator: str | None,
             project: str | None = None):
        """Apply filters before fetching the requested results."""
        model = EvaluationResultORM
        query = select(model)
        if project:
            query = query.where(model.run_id.in_(project_run_ids(project)))
        query = visible(query, model)
        if status:
            query = query.where(model.passed.is_({"passed": True, "failed": False, "unknown": None}[status]))
        if evaluator:
            query = query.where(model.evaluator == evaluator)
        count = self._session.scalar(query.with_only_columns(func.count(), maintain_column_froms=True))
        query = query.order_by(model.timestamp.desc(), model.evaluation_id.desc())
        rows = self._session.scalars(query.limit(limit).offset(offset))
        return [self._to_schema(row) for row in rows], count

    def get_all(self) -> list[EvaluationResult]:
        """Return all evaluation results ordered by timestamp ascending."""
        statement = select(EvaluationResultORM).order_by(
            EvaluationResultORM.timestamp.asc()
        )
        records = self._session.scalars(visible(statement, EvaluationResultORM)).all()
        return [self._to_schema(record) for record in records]

    @staticmethod
    def _to_schema(record: EvaluationResultORM) -> EvaluationResult:
        """Convert an ORM result to the public Pydantic schema."""
        metadata = dict(record.metadata_json or {})
        faith = metadata.pop(_FAITHFULNESS, None)
        if type(faith) not in (float, int) or not 0 <= faith <= 1:
            faith = None
        return EvaluationResult(
            faithfulness_score=faith,
            evaluation_id=record.evaluation_id,
            run_id=record.run_id,
            timestamp=record.timestamp,
            correctness_score=record.correctness_score,
            relevance_score=record.relevance_score,
            context_relevance_score=record.context_relevance_score,
            hallucination_score=record.hallucination_score,
            overall_score=record.overall_score,
            passed=record.passed,
            feedback=record.feedback,
            evaluator=record.evaluator,
            metadata=metadata,
        )
