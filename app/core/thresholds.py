"""Quality and execution limits shared by scoring and deterministic diagnostics."""

import os

from pydantic import BaseModel, ConfigDict, Field


class Thresholds(BaseModel):
    """Override any default with AGENTSENTINEL_<UPPERCASE_FIELD_NAME>."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    max_latency_ms: float = Field(10_000, ge=0)
    max_tokens: int = Field(8_000, ge=0)
    min_relevance: float = Field(0.4, ge=0, le=1)
    min_correctness: float = Field(0.7, ge=0, le=1)
    max_hallucination_risk: float = Field(0.7, ge=0, le=1)
    min_quality: float = Field(70, ge=0, le=100)
    high_severity_below: float = Field(50, ge=0, le=100)

    @classmethod
    def configured(cls):
        return cls(**{
            name: value for name in cls.model_fields
            if (value := os.getenv("AGENTSENTINEL_" + name.upper()))
        })
