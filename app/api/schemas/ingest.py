"""Strict wire format for one metadata-only external execution."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.core.sanitization import redact_sensitive_data
from app.monitoring.pricing import estimate_model_cost
from app.monitoring.schemas import ExecutionEvent, PLAYGROUND_PROJECT
from app.monitoring.usage import extract_token_usage

Label = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_./:+-]{1,128}$")]
Count = Annotated[int, Field(ge=0, le=10**12)]
ErrorType = Literal[
    "TimeoutError", "ConnectionError", "CancelledError", "PermissionError", "LookupError",
    "ValueError", "TypeError", "RuntimeError", "Exception",
]


class IncomingEvent(BaseModel):
    """Only telemetry fields can cross the ingestion boundary."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    event_id: UUID
    timestamp: AwareDatetime
    event_type: Literal["run_started", "llm_call", "tool_call", "run_completed", "run_failed"]
    status: Literal["started", "success", "failure"]
    duration_ms: float | None = Field(default=None, ge=0, le=1e12)
    provider: Label | None = Field(default=None, max_length=100)
    model: Label | None = None
    tool_name: Label | None = None
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    total_tokens: Count | None = None
    cached_tokens: Count | None = None
    error_type: ErrorType | None = None

    @model_validator(mode="after")
    def check_fields(self):
        kind = self.event_type
        allowed = {
            "run_started": ("started",), "run_completed": ("success",), "run_failed": ("failure",),
            "llm_call": ("success", "failure"), "tool_call": ("success", "failure"),
        }
        if self.status not in allowed[kind]:
            raise ValueError("Invalid event status")
        if kind in ("run_completed", "run_failed") and self.duration_ms is None:
            raise ValueError("Missing execution duration")
        if kind == "run_started" and self.duration_ms is not None:
            raise ValueError("Unexpected start duration")
        if self.error_type and self.status != "failure":
            raise ValueError("Unexpected error")
        if (kind == "tool_call") != bool(self.tool_name):
            raise ValueError("Invalid tool fields")
        if kind == "llm_call":
            if not self.provider or not self.model:
                raise ValueError("Missing model identity")
            if (self.cached_tokens is not None and self.input_tokens is not None
                    and self.cached_tokens > self.input_tokens):
                raise ValueError("Invalid cached count")
        elif any(value is not None for value in (
            self.provider, self.model, self.input_tokens, self.output_tokens, self.total_tokens, self.cached_tokens,
        )):
            raise ValueError("Unexpected model fields")
        return self


class IngestBatch(BaseModel):
    """The SDK sends a single start, optional components and a terminal event."""

    model_config = ConfigDict(extra="forbid", strict=True)

    project: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_. -]{0,63}$")
    agent_name: Label
    run_id: UUID
    events: list[IncomingEvent] = Field(min_length=2, max_length=64)
    dropped_events: Count = 0

    @model_validator(mode="after")
    def check_run(self):
        if self.project.strip() != self.project or self.project.casefold() == PLAYGROUND_PROJECT.casefold():
            raise ValueError("Invalid project")
        if self.events[0].event_type != "run_started" or self.events[-1].event_type not in ("run_completed", "run_failed"):
            raise ValueError("Expected one complete run")
        if any(e.event_type not in ("llm_call", "tool_call") for e in self.events[1:-1]):
            raise ValueError("Unexpected run boundary")
        if len({e.event_id for e in self.events}) != len(self.events):
            raise ValueError("Repeated event ID")
        if any(a.timestamp > b.timestamp for a, b in zip(self.events, self.events[1:])):
            raise ValueError("Invalid event order")
        return self

    def normalized_events(self, key: str) -> list[ExecutionEvent]:
        """Redact labels and derive usage and pricing on the server only."""
        def clean(label):
            return redact_sensitive_data(label, secrets={key})

        result = []
        agent_name = clean(self.agent_name)
        project = clean(self.project)
        for event in self.events:
            metadata = {"source": "sdk", "project": project}
            provider, model = clean(event.provider), clean(event.model)
            if event.event_type == "llm_call":
                usage = extract_token_usage(event)
                metadata["token_usage"] = usage
                metadata["estimated_cost"] = estimate_model_cost(provider, model, usage)
            elif event.event_type == "tool_call":
                metadata["duration_scope"] = "individual"
            elif event.event_type == "run_started" and self.dropped_events:
                metadata["dropped_events"] = self.dropped_events
            error = None
            if event.status == "failure":
                operation = {"run_failed": "function", "tool_call": "tool", "llm_call": "model call"}
                error = f"External {operation[event.event_type]} failed ({event.error_type or 'Exception'})."
            result.append(ExecutionEvent(
                event_id=event.event_id, run_id=self.run_id, agent_name=agent_name,
                event_type=event.event_type, status=event.status, timestamp=event.timestamp,
                duration_ms=event.duration_ms, provider=provider, model=model,
                tool_name=clean(event.tool_name), error=error, metadata=metadata,
            ))
        return result
