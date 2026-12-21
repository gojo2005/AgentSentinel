"""Response schemas for persisted execution history."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, StringConstraints

from app.monitoring.schemas import ExecutionEvent, PLAYGROUND_PROJECT

ProjectFilter = Annotated[str, StringConstraints(min_length=1, max_length=64)] | None


class ExecutionFilters(BaseModel):
    projects: list[str]
    models: list[str]


class ExecutionSummary(BaseModel):
    """Aggregated status and timing information for one execution."""

    run_id: UUID
    agent_name: str
    project: str = PLAYGROUND_PROJECT
    started_at: datetime
    completed_at: datetime | None
    status: Literal["completed", "failed", "running"]
    total_events: int
    duration_ms: float | None


class ExecutionListResponse(BaseModel):
    """Paginated execution summaries."""

    items: list[ExecutionSummary]
    total: int
    limit: int
    offset: int


class ExecutionDetailResponse(BaseModel):
    """An execution summary together with its recorded events."""

    summary: ExecutionSummary
    events: list[ExecutionEvent]


class ExecutionEventsResponse(BaseModel):
    """Chronologically ordered events for one execution."""

    run_id: UUID
    events: list[ExecutionEvent]
