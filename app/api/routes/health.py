"""Health check endpoint for the AgentSentinel API."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import inspect
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.storage.database import get_db
from app.storage.models import Base

router = APIRouter(prefix="/health", tags=["health"])


@router.get("")
def get_health(session: Session = Depends(get_db)) -> dict[str, str]:
    """Report readiness only when the application tables are accessible."""
    try:
        tables = inspect(session.connection()).get_table_names()
    except SQLAlchemyError:
        raise HTTPException(503, "Database unavailable") from None
    if not Base.metadata.tables.keys() <= set(tables):
        raise HTTPException(503, "Database not initialized")
    return {"status": "healthy", "application": "AgentSentinel"}
