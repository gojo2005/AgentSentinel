"""Payload-free SQLite execution summaries shared by history and analytics."""

import sys
from uuid import UUID

from sqlalchemy import and_, case, func, select
from sqlalchemy.orm import Session

from app.core import public
from app.monitoring.schemas import PLAYGROUND_PROJECT
from app.storage.models import ExecutionEventORM as Event


OWNER_KEY = "_agentsentinel_owner"


def visible(query, model=Event):
    """Scope traces, derived reports and aggregates before counting or paging."""
    current = public.visitor.get()
    if current is None:
        return query.where(False) if public.budget else query
    metadata = Event.metadata_json
    stored_owner = case((func.json_valid(metadata), func.json_extract(metadata, "$." + OWNER_KEY)))
    owned = select(Event.run_id).where(Event.event_type == "run_started", stored_owner == current.owner)
    return query.where(model.run_id.in_(owned))


def _project():
    """Extract the SDK label inside SQLite without fetching metadata documents."""
    metadata = Event.metadata_json
    label = case(
        (func.json_valid(metadata), case(
            (func.json_extract(metadata, "$.source") == "sdk", func.json_extract(metadata, "$.project"))
        ))
    )
    return func.coalesce(func.nullif(label, ""), PLAYGROUND_PROJECT)


def project_run_ids(project: str):
    """All events of an ingested run share the same server-assigned project."""
    query = select(Event.run_id)
    if project != PLAYGROUND_PROJECT:
        # SDK batches always have a start. Historical internal runs may lack one.
        query = query.where(Event.event_type == "run_started")
    return query.where(_project() == project)


def execution_filters(session: Session) -> dict:
    """Offer bounded suggestions, including labels from external applications."""
    project = _project().label("project")
    projects = select(project).distinct().order_by(project).limit(100)
    models = (select(Event.model)
              .where(Event.event_type == "llm_call", Event.model.is_not(None), Event.model != "")
              .distinct().order_by(Event.model).limit(100))
    return {"projects": session.scalars(visible(projects)).all(), "models": session.scalars(visible(models)).all()}


def execution_summaries(
    provider: str | None = None, model: str | None = None, project: str | None = None,
    run_id: UUID | None = None,
):
    """Group complete runs. Match provider and model on the same model call."""
    started = Event.event_type == "run_started"
    terminal = Event.event_type.in_(("run_completed", "run_failed"))
    failure = Event.status == "failure"
    tool = Event.event_type == "tool_call"
    valid_duration = and_(
        terminal,
        func.typeof(Event.duration_ms).in_(("integer", "real")),
        Event.duration_ms.between(0, sys.float_info.max),
    )
    # Select the earliest start (or first event) and the last *known*
    # terminal duration, exactly as in FailureDetector.analyze_run.
    first_agent = func.first_value(Event.agent_name).over(
        partition_by=Event.run_id,
        order_by=(started.desc(), Event.timestamp, Event.event_id),
    )
    last_duration = func.first_value(case((valid_duration, Event.duration_ms))).over(
        partition_by=Event.run_id,
        order_by=(case((valid_duration, 0), else_=1), Event.timestamp.desc(), Event.event_id.desc()),
    )
    rows = select(
        Event.run_id, Event.timestamp, started.label("started"),
        case((started, _project())).label("project"),
        terminal.label("terminal"), (terminal & failure).label("failed"),
        ((Event.event_type == "run_completed") & (Event.status == "success")).label("completed"),
        tool.label("tool"), (tool & failure).label("failed_tool"),
        first_agent.label("agent"), last_duration.label("duration"),
    )
    rows = visible(rows)
    if run_id:
        rows = rows.where(Event.run_id == run_id)
    if project:
        rows = rows.where(Event.run_id.in_(project_run_ids(project)))
    if provider or model:
        matching = select(Event.run_id).where(Event.event_type == "llm_call")
        if provider:
            matching = matching.where(func.lower(Event.provider) == provider.strip().lower())
        if model:
            matching = matching.where(Event.model == model.strip())
        rows = rows.where(Event.run_id.in_(matching))

    e = rows.subquery().c
    status = case(
        (func.max(e.failed), "failed"),
        (func.max(e.completed), "completed"),
        else_="running",
    )
    return select(
        e.run_id, func.min(e.agent).label("agent_name"),
        func.coalesce(func.max(e.project), PLAYGROUND_PROJECT).label("project"),
        func.coalesce(func.min(case((e.started, e.timestamp))), func.min(e.timestamp)).label("started_at"),
        func.max(case((e.terminal, e.timestamp))).label("completed_at"),
        status.label("status"),
        func.count().label("total_events"),
        func.max(e.duration).label("duration_ms"),
        func.count().filter(e.tool).label("tool_calls"),
        func.count().filter(e.failed_tool).label("failed_tools"),
    ).group_by(e.run_id).subquery("runs")


def execution_page(
    session: Session, limit: int, offset: int, status: str | None,
    provider: str | None, model: str | None, project: str | None = None,
    run_id: UUID | None = None,
):
    """Count matching executions before paging, even for out-of-range offsets."""
    runs = execution_summaries(provider, model, project, run_id)
    query = select(runs)
    if status:
        query = query.where(runs.c.status == ("running" if status == "incomplete" else status))
    total = session.scalar(select(func.count()).select_from(query.subquery()))
    page = query.order_by(runs.c.started_at.desc(), runs.c.run_id.desc()).limit(limit).offset(offset)
    return session.execute(page).mappings().all(), total
