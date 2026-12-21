"""Read-only agent execution analytics."""

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.schemas.analytics import AnalyticsOverview
from app.storage.analytics import overview
from app.storage.database import get_db

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/overview", response_model=AnalyticsOverview)
def analytics_overview(
    session: Annotated[Session, Depends(get_db)],
    project: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> AnalyticsOverview:
    """Outcome rates use terminal runs. Latency uses known terminal durations.

    Coverage uses all agent LLM events, including failures. Complete usage means
    known input, output and total counts. Judge invocations are separate.
    Daily trends cover the latest 90 active UTC dates. Rankings show up to 10.
    """
    if start_date and end_date and start_date > end_date:
        raise HTTPException(422, "Start date must be on or before end date.")
    return AnalyticsOverview.model_validate(overview(session, project, start_date, end_date))
