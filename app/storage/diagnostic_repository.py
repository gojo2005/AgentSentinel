"""Persistence operations for diagnostic reports and their findings."""

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.diagnostics.schemas import DiagnosticFinding, DiagnosticReport
from app.storage.execution_queries import project_run_ids, visible
from app.storage.models import DiagnosticFindingORM, DiagnosticReportORM

_LIKELY_CAUSE = "_agentsentinel_likely_cause"


class DiagnosticReportRepository:
    """Read and write diagnostic reports using an injected SQLAlchemy session."""

    def __init__(self, session: Session) -> None:
        """Store the session supplied by the caller."""
        self._session = session

    def save(self, report: DiagnosticReport) -> DiagnosticReport:
        """Persist a report with all findings in one transaction."""
        record = DiagnosticReportORM(
            report_id=report.report_id,
            run_id=report.run_id,
            timestamp=report.timestamp,
            overall_status=report.overall_status,
            summary=report.summary,
            metadata_json=report.metadata,
            findings=[
                DiagnosticFindingORM(
                    finding_id=finding.finding_id,
                    category=finding.category,
                    severity=finding.severity,
                    title=finding.title,
                    description=finding.description,
                    evidence=finding.evidence,
                    recommendation=finding.recommendation,
                    metadata_json={
                        **finding.metadata,
                        **({_LIKELY_CAUSE: finding.likely_cause} if finding.likely_cause else {}),
                    },
                )
                for finding in report.findings
            ],
        )
        try:
            self._session.add(record)
            self._session.commit()
            self._session.refresh(record)
        except Exception:
            self._session.rollback()
            raise
        return self._to_schema(record)

    def get_by_id(self, report_id: UUID) -> DiagnosticReport | None:
        """Return a report and its findings by ID, or None if absent."""
        statement = (
            select(DiagnosticReportORM)
            .options(selectinload(DiagnosticReportORM.findings))
            .where(DiagnosticReportORM.report_id == report_id)
        )
        record = self._session.scalars(visible(statement, DiagnosticReportORM)).first()
        if record is None:
            return None
        return self._to_schema(record)

    def get_by_run_id(self, run_id: UUID) -> list[DiagnosticReport]:
        """Return reports for a run ordered by timestamp ascending."""
        statement = (
            select(DiagnosticReportORM)
            .options(selectinload(DiagnosticReportORM.findings))
            .where(DiagnosticReportORM.run_id == run_id)
            .order_by(DiagnosticReportORM.timestamp.asc())
        )
        records = self._session.scalars(visible(statement, DiagnosticReportORM)).all()
        return [self._to_schema(record) for record in records]

    def status_counts(self, project: str | None = None, *, run_ids=None) -> dict[str, int]:
        """Count reports independently of how many findings they have."""
        state = DiagnosticReportORM.overall_status
        query = select(state, func.count()).group_by(state)
        query = visible(query, DiagnosticReportORM)
        if run_ids is not None:
            query = query.where(DiagnosticReportORM.run_id.in_(run_ids))
        elif project:
            query = query.where(DiagnosticReportORM.run_id.in_(project_run_ids(project)))
        counts = dict(self._session.execute(query).all())
        return {key: counts.get(key, 0) for key in ("healthy", "warning", "critical")}

    def page(self, limit: int, offset: int, status: str | None,
             project: str | None = None) -> list[DiagnosticReport]:
        """Load findings only for reports on the selected page."""
        model = DiagnosticReportORM
        query = select(model).options(selectinload(model.findings))
        if project:
            query = query.where(model.run_id.in_(project_run_ids(project)))
        query = visible(query, model)
        if status:
            query = query.where(model.overall_status == status)
        query = query.order_by(model.timestamp.desc(), model.report_id.desc())
        rows = self._session.scalars(query.limit(limit).offset(offset))
        return [self._to_schema(row) for row in rows]

    def get_all(self) -> list[DiagnosticReport]:
        """Return all reports ordered by timestamp ascending."""
        statement = (
            select(DiagnosticReportORM)
            .options(selectinload(DiagnosticReportORM.findings))
            .order_by(DiagnosticReportORM.timestamp.asc())
        )
        records = self._session.scalars(visible(statement, DiagnosticReportORM)).all()
        return [self._to_schema(record) for record in records]

    @staticmethod
    def _to_schema(record: DiagnosticReportORM) -> DiagnosticReport:
        """Convert an ORM report and its findings to Pydantic schemas."""
        findings = [
            DiagnosticFinding(
                finding_id=finding.finding_id,
                category=finding.category,
                severity=finding.severity,
                title=finding.title,
                description=finding.description,
                evidence=finding.evidence,
                recommendation=finding.recommendation,
                likely_cause=finding.metadata_json.get(_LIKELY_CAUSE),
                metadata={k: v for k, v in finding.metadata_json.items() if k != _LIKELY_CAUSE},
            )
            for finding in record.findings
        ]
        return DiagnosticReport(
            report_id=record.report_id,
            run_id=record.run_id,
            timestamp=record.timestamp,
            overall_status=record.overall_status,
            findings=findings,
            summary=record.summary,
            metadata=record.metadata_json,
        )
