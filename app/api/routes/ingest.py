"""Key-authenticated ingestion with bounded request parsing and safe errors."""

import logging
import os
from secrets import compare_digest
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from sqlalchemy.orm import Session

from app.api.schemas.ingest import IngestBatch
from app.monitoring.schemas import ExecutionEvent
from app.storage.database import get_db
from app.storage.event_repository import EventConflict, ExecutionEventRepository

router = APIRouter(prefix="/ingest", tags=["ingestion"])
_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_MAX_BYTES = 64 * 1024
_log = logging.getLogger("agentsentinel.ingestion")


async def _read_events(
    request: Request, key: Annotated[str | None, Security(_key_header)],
) -> list[ExecutionEvent]:
    """Authenticate before reading, including requests without Content-Length."""
    expected = os.getenv("AGENTSENTINEL_INGEST_API_KEY", "").strip()
    if not expected:
        raise HTTPException(503, "Ingestion is disabled.")
    if not key or not compare_digest(expected.encode(), key.encode()):
        raise HTTPException(401, "Invalid ingestion credentials.")
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "Expected application/json.")
    try:
        length = int(request.headers.get("content-length", "0"))
    except ValueError:
        raise HTTPException(400, "Invalid content length.") from None
    if length > _MAX_BYTES:
        raise HTTPException(413, "Event batch exceeds 64 KiB.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_BYTES:
            raise HTTPException(413, "Event batch exceeds 64 KiB.")
        body.extend(chunk)
    try:
        return IngestBatch.model_validate_json(body).normalized_events(expected)
    except (ValueError, OverflowError):
        # Do not echo untrusted request fields in FastAPI validation responses.
        raise HTTPException(422, "Invalid event batch.") from None


@router.post("/events")
def ingest_events(
    events: Annotated[list[ExecutionEvent], Depends(_read_events)],
    session: Annotated[Session, Depends(get_db)],
):
    """Store one SDK run from a JSON IngestBatch. Replaying it inserts zero events."""
    try:
        created = ExecutionEventRepository(session).save_external_run(events)
    except EventConflict:
        raise HTTPException(409, "Run or event ID conflict.") from None
    except Exception as exc:
        _log.error("Ingestion failed exception_type=%s", type(exc).__name__)
        raise HTTPException(503, "Event storage unavailable.") from None
    return {"run_id": events[0].run_id, "accepted": len(events) if created else 0,
            "duplicates": 0 if created else len(events)}
