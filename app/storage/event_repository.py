"""Persistence operations for normalized execution events."""

import math
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.public import visitor
from app.monitoring.schemas import ExecutionEvent
from app.storage.execution_queries import OWNER_KEY, project_run_ids, visible
from app.storage.models import ExecutionEventORM


class EventConflict(ValueError):
    """An external batch attempted to reuse an event ID or an existing run."""


class ExecutionEventRepository:
    """Read and write execution events using an injected SQLAlchemy session."""

    def __init__(self, session: Session) -> None:
        """Store the session supplied by the caller."""
        self._session = session

    @staticmethod
    def _to_record(event: ExecutionEvent) -> ExecutionEventORM:
        return ExecutionEventORM(
            event_id=event.event_id,
            run_id=event.run_id,
            event_type=event.event_type,
            timestamp=event.timestamp,
            agent_name=event.agent_name,
            provider=event.provider,
            model=event.model,
            tool_name=event.tool_name,
            status=event.status,
            input=event.input,
            output=event.output,
            duration_ms=event.duration_ms,
            error=event.error,
            metadata_json=event.metadata,
        )

    def save(self, event: ExecutionEvent) -> ExecutionEvent:
        """Persist an event and return its validated Pydantic representation."""
        record = self._to_record(event)
        current = visitor.get()
        if event.event_type == "run_started" and current:
            record.metadata_json = {**event.metadata, OWNER_KEY: current.owner}
        try:
            self._session.add(record)
            self._session.commit()
            self._session.refresh(record)
        except Exception:
            self._session.rollback()
            raise
        return self._to_schema(record)

    def save_external_run(self, events: list[ExecutionEvent]) -> bool:
        """Insert one complete run atomically. Exact replay is a successful no-op."""
        run_id = events[0].run_id
        model = ExecutionEventORM
        try:
            self._session.add_all(self._to_record(event) for event in events)
            self._session.flush()
            # SQLite serializes writers. Check after flush, under the write lock,
            # so even concurrent submissions cannot append to an unrelated run.
            count = self._session.scalar(select(func.count()).select_from(model).where(model.run_id == run_id))
            if count != len(events):
                raise EventConflict()
            self._session.commit()
        except IntegrityError:
            self._session.rollback()
            query = select(model).where(model.run_id == run_id).limit(len(events) + 1)
            saved = {row.event_id: self._to_schema(row) for row in self._session.scalars(query)}
            if saved == {event.event_id: event for event in events}:
                return False
            raise EventConflict() from None
        except Exception:
            self._session.rollback()
            raise
        return True

    def get_by_id(self, event_id: UUID) -> ExecutionEvent | None:
        """Return the event with the given ID, or None if it does not exist."""
        statement = select(ExecutionEventORM).where(
            ExecutionEventORM.event_id == event_id
        )
        record = self._session.scalars(visible(statement)).first()
        if record is None:
            return None
        return self._to_schema(record)

    def run_exists(self, run_id: UUID, project: str | None = None) -> bool:
        """Check run existence without fetching its trace payloads."""
        query = project_run_ids(project) if project else select(ExecutionEventORM.run_id)
        query = query.where(ExecutionEventORM.run_id == run_id)
        return self._session.scalar(visible(query).limit(1)) is not None

    def run_boundaries(self, run_id: UUID):
        """Project the content needed for evaluation without loading intermediate calls."""
        event = ExecutionEventORM
        query = (
            select(event.event_type, event.status, event.input, event.output)
            .where(event.run_id == run_id, event.event_type.in_(("run_started", "run_completed")))
            .order_by(event.timestamp, event.event_id)
        )
        return self._session.execute(visible(query)).mappings()

    def get_by_run_id(self, run_id: UUID) -> list[ExecutionEvent]:
        """Return events for one run ordered by timestamp ascending."""
        statement = (
            select(ExecutionEventORM)
            .where(ExecutionEventORM.run_id == run_id)
            .order_by(ExecutionEventORM.timestamp.asc(), ExecutionEventORM.event_id.asc())
        )
        records = self._session.scalars(visible(statement)).all()
        return [self._to_schema(record) for record in records]

    def get_all(self) -> list[ExecutionEvent]:
        """Return all events ordered by timestamp ascending."""
        statement = select(ExecutionEventORM).order_by(
            ExecutionEventORM.timestamp.asc()
        )
        records = self._session.scalars(visible(statement)).all()
        return [self._to_schema(record) for record in records]

    @staticmethod
    def _to_schema(record: ExecutionEventORM) -> ExecutionEvent:
        """Convert an ORM event to the public Pydantic schema."""
        duration = record.duration_ms
        if type(duration) not in (int, float) or duration < 0 or not math.isfinite(duration):
            duration = None
        return ExecutionEvent(
            event_id=record.event_id,
            run_id=record.run_id,
            event_type=record.event_type,
            timestamp=record.timestamp,
            agent_name=record.agent_name,
            provider=record.provider,
            model=record.model,
            tool_name=record.tool_name,
            status=record.status,
            input=record.input,
            output=record.output,
            duration_ms=duration,
            error=record.error,
            metadata={k: v for k, v in record.metadata_json.items() if k != OWNER_KEY}
            if isinstance(record.metadata_json, dict) else {},
        )
