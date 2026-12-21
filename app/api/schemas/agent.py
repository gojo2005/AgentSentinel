"""Request and response schemas for agent execution."""

from decimal import Decimal
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, StringConstraints


Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]


class ModelInfo(BaseModel):
    """Locally configured means a key is present, not that the provider was queried."""

    id: str
    provider: str
    model: str
    configured: bool
    is_default: bool


class ModelList(BaseModel):
    models: list[ModelInfo]


class AgentRunRequest(BaseModel):
    question: Question
    provider: Identifier | None = None
    model: Identifier | None = None


class CompareRequest(BaseModel):
    question: Question
    models: tuple[Identifier, Identifier]


class ModelResult(BaseModel):
    """Totals are null when even one model call lacks the corresponding field."""

    provider: str
    model: str
    run_id: UUID
    status: Literal["completed", "failed"]
    answer: str | None
    error: str | None
    duration_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    estimated_cost_usd: Decimal | None
    monitoring_complete: bool


class CompareResponse(BaseModel):
    question: str
    results: tuple[ModelResult, ModelResult]


class AgentRunResponse(BaseModel):
    """Successful result of an agent execution."""

    run_id: UUID
    question: str
    answer: str
    status: Literal["completed"]
    monitoring_complete: bool | None = None
