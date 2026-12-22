"""Agent execution endpoints."""

from uuid import uuid4

from fastapi import APIRouter, HTTPException

from app.agent.model_factory import (
    ModelConfigurationError, ModelSpec, default_model, resolve_model, supported_models,
)
from app.api.schemas.agent import (
    AgentRunRequest, AgentRunResponse, CompareRequest, CompareResponse, ModelInfo,
    ModelList, ModelResult,
)
from app.core import public
from app.core.composition import create_production_event_logger
from app.core.sanitization import redact_configured_secrets
from app.detection.failure_detector import FailureDetector
from app.monitoring.usage import UsageTotals, extract_token_usage, recorded_cost

router = APIRouter(tags=["agent"])


def run_agent(*args, **kwargs):
    """Defer graph compilation until a run is explicitly requested."""
    from app.agent.graph import run_agent as execute

    return execute(*args, **kwargs)


@router.get("/models")
def list_models() -> ModelList:
    """Report local configuration without making provider requests."""
    try:
        default = default_model()
    except ModelConfigurationError:
        default = None
    return ModelList(models=[
        ModelInfo(id=spec.id, provider=spec.provider, model=spec.model,
                  configured=spec.configured(), is_default=spec == default)
        for spec in supported_models()
    ])


def _selection(model: str, provider: str | None = None) -> ModelSpec:
    try:
        return resolve_model(model, provider)
    except ValueError:
        raise HTTPException(422, "Unsupported provider or model. See /api/v1/models.") from None


@router.post("/agent/run", response_model=AgentRunResponse, response_model_exclude_none=True)
def run_agent_endpoint(request: AgentRunRequest) -> AgentRunResponse:
    """Run the agent and return its answer with the recorded run identifier."""
    if request.provider and not request.model:
        raise HTTPException(422, "Select a model when specifying a provider.")
    spec = _selection(request.model, request.provider) if request.model else None
    public.check_prompt(request.question)
    if public.budget:
        public.budget.check()
    try:
        logger = create_production_event_logger()
        if spec:
            answer = run_agent(request.question, logger=logger, model=spec)
        else:
            answer = run_agent(request.question, logger=logger)
        events = logger.get_events()
    except public.PublicLimit:
        raise
    except ModelConfigurationError:
        raise HTTPException(503, "The selected model is not configured on this server.") from None
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Agent execution failed.",
        ) from None

    run_ids = {event.run_id for event in events}
    if len(run_ids) != 1:
        raise HTTPException(
            status_code=500,
            detail="Agent execution did not produce a valid run identifier.",
        )

    return AgentRunResponse(
        run_id=run_ids.pop(),
        question=request.question,
        answer=redact_configured_secrets(answer) if public.budget else answer,
        status="completed",
        monitoring_complete=False if logger.persistence_failures else None,
    )


def _compare_one(question: str, spec: ModelSpec) -> ModelResult:
    """Each independent run has its own logger, trace and failure boundary."""
    run_id = uuid4()
    logger = create_production_event_logger()
    answer = error = None
    try:
        answer = run_agent(question, logger=logger, model=spec, run_id=run_id)
        if public.budget:
            answer = redact_configured_secrets(answer)
    except public.PublicLimit as exc:
        error = str(exc)
    except ModelConfigurationError:
        error = "Provider credentials are missing on the server."
    except Exception:
        error = "Agent execution failed."

    events = logger.get_events(run_id)
    analysis = FailureDetector().analyze_run(events)
    usage = UsageTotals()
    for event in events:
        if event.event_type == "llm_call":
            usage.add(
                extract_token_usage(event.metadata.get("token_usage")),
                recorded_cost(event.metadata.get("estimated_cost")),
            )
    calls = usage.total_llm_calls
    return ModelResult(
        provider=spec.provider, model=spec.model, run_id=run_id,
        status="failed" if error else "completed", answer=answer, error=error,
        duration_ms=analysis["total_duration_ms"],
        input_tokens=usage.known_input_tokens if usage.calls_with_input == calls else None,
        output_tokens=usage.known_output_tokens if usage.calls_with_output == calls else None,
        total_tokens=usage.known_total_tokens if usage.calls_with_total == calls else None,
        estimated_cost_usd=usage.known_estimated_cost_usd if usage.calls_with_cost == calls else None,
        monitoring_complete=not logger.persistence_failures and analysis["overall_status"] != "unknown",
    )


@router.post("/agent/compare")
def compare_models(request: CompareRequest) -> CompareResponse:
    """Validate both IDs before spending any credits. Run sequentially in request order."""
    first, second = (_selection(name) for name in request.models)
    if first == second:
        raise HTTPException(422, "Select two different models.")
    public.check_prompt(request.question)
    if public.budget:
        public.budget.check(minimum=2)
    return CompareResponse(
        question=request.question,
        results=(_compare_one(request.question, first), _compare_one(request.question, second)),
    )
