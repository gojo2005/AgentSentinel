"""Response schemas for persisted diagnostic reports."""

from pydantic import BaseModel, StrictBool

from app.diagnostics.schemas import DiagnosticReport


class DiagnosticRequest(BaseModel):
    """Request a model explanation only with an explicit JSON true."""

    explain: StrictBool = False


class DiagnosticReportListResponse(BaseModel):
    """Paginated diagnostic reports."""

    items: list[DiagnosticReport]
    total: int
    limit: int
    offset: int
    status_counts: dict[str, int]
