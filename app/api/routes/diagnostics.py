"""Generate, retrieve and optionally explain diagnostic reports."""

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.schemas.diagnostic import DiagnosticReportListResponse, DiagnosticRequest
from app.api.schemas.execution import ProjectFilter
from app.core.workflow_errors import DiagnosticFailedError, ExecutionNotFoundError
from app.diagnostics.explanation import ExplanationResult, explain_report
from app.diagnostics.schemas import DiagnosticReport
from app.diagnostics.service import DiagnosticService
from app.storage.database import get_db
from app.storage.diagnostic_repository import DiagnosticReportRepository
from app.storage.event_repository import ExecutionEventRepository

router = APIRouter(tags=["diagnostics"])
DatabaseSession = Annotated[Session, Depends(get_db)]


@router.post(
    "/executions/{run_id}/diagnostics",
    response_model=DiagnosticReport,
    status_code=201,
)
def create_execution_diagnostic_report(
    run_id: UUID,
    session: DatabaseSession,
    request: DiagnosticRequest = DiagnosticRequest(),
    project: ProjectFilter = None,
) -> DiagnosticReport:
    """Diagnose one persisted execution and save a new report."""
    try:
        return DiagnosticService(session).diagnose_run(run_id, explain=request.explain, project=project)
    except ExecutionNotFoundError:
        raise HTTPException(status_code=404, detail="Execution not found.") from None
    except DiagnosticFailedError as error:
        raise HTTPException(
            status_code=500,
            detail=(
                "Diagnostics could not be completed. "
                f"Correlation ID: {error.correlation_id}"
            ),
        ) from None


@router.get("/diagnostics", response_model=DiagnosticReportListResponse)
def list_diagnostic_reports(
    session: DatabaseSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: Literal["healthy", "warning", "critical"] | None = None,
    project: ProjectFilter = None,
) -> DiagnosticReportListResponse:
    """Page matching reports and include counts for the selected project."""
    repository = DiagnosticReportRepository(session)
    counts = repository.status_counts(project)
    return DiagnosticReportListResponse(
        items=repository.page(limit, offset, status, project),
        total=counts[status] if status else sum(counts.values()),
        status_counts=counts,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/diagnostics/{report_id}",
    response_model=DiagnosticReport,
)
def get_diagnostic_report(
    report_id: UUID,
    session: DatabaseSession,
    project: ProjectFilter = None,
) -> DiagnosticReport:
    """Return one report with all findings or raise 404 if absent."""
    report = DiagnosticReportRepository(session).get_by_id(report_id)
    if report is None or (project and not ExecutionEventRepository(session).run_exists(report.run_id, project)):
        raise HTTPException(status_code=404, detail="Diagnostic report not found.")
    return report


@router.post("/diagnostics/{report_id}/explanation", response_model=ExplanationResult)
def explain_diagnostic_report(
    report_id: UUID, session: DatabaseSession,
    project: ProjectFilter = None,
) -> ExplanationResult:
    """Request an AI explanation without changing the saved report."""
    return explain_report(get_diagnostic_report(report_id, session, project))


@router.get(
    "/executions/{run_id}/diagnostics",
    response_model=list[DiagnosticReport],
)
def list_execution_diagnostic_reports(
    run_id: UUID,
    session: DatabaseSession,
    project: ProjectFilter = None,
) -> list[DiagnosticReport]:
    """Return reports for an existing execution, oldest first."""
    if not ExecutionEventRepository(session).run_exists(run_id, project):
        raise HTTPException(status_code=404, detail="Execution not found.")
    return DiagnosticReportRepository(session).get_by_run_id(run_id)
