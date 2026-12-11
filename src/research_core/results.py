"""
Typed, schema-versioned result schemas for per-example and aggregate research outputs.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .specs import SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS, EnvironmentMetadata, RunStatus


class FailureCategory(str, Enum):
    """Explicit failure classification for individual examples or runs."""

    NONE = "none"
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    MODEL_ERROR = "model_error"
    MALFORMED_OUTPUT = "malformed_output"
    VALIDATION_ERROR = "validation_error"
    SANDBOX_VIOLATION = "sandbox_violation"
    INCORRECT_OUTPUT = "incorrect_output"
    REFUSAL_ERROR = "refusal_error"
    UNKNOWN = "unknown"


class ExampleResult(BaseModel):
    """Single evaluated example record with inputs, expected vs observed output, and resource timings."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(..., min_length=1, max_length=256)
    seed: int = Field(default=42, ge=0)
    category: str = Field(default="general", min_length=1, max_length=128)
    prompt: str | None = None
    expected_output: Any = None
    observed_output: Any = None
    score: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    failure_category: FailureCategory = FailureCategory.NONE
    error_message: str | None = Field(default=None, max_length=2000)
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    metrics: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetricSummary(BaseModel):
    """Aggregate statistic for a single metric, never bare without sample size & uncertainty."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=128)
    value: float
    n: int = Field(..., ge=0)
    ci_lower: float | None = None
    ci_upper: float | None = None
    std: float | None = Field(default=None, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExperimentResult(BaseModel):
    """Complete immutable output bundle produced by an ExperimentRunner execution."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION)
    run_id: str = Field(default_factory=lambda: f"run-{uuid4().hex[:12]}")
    experiment_id: str = Field(..., min_length=1, max_length=128)
    spec_sha256: str = Field(..., min_length=64, max_length=64)
    status: RunStatus = RunStatus.COMPLETED
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = Field(default_factory=lambda: datetime.now(timezone.utc))
    duration_ms: float = Field(default=0.0, ge=0.0)
    example_results: list[ExampleResult] = Field(default_factory=list)
    metric_summaries: dict[str, MetricSummary] = Field(default_factory=dict)
    category_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
    failure_counts: dict[str, int] = Field(default_factory=dict)
    environment: EnvironmentMetadata | None = None
    reproducibility: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    error_summary: str | None = None

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported schema_version '{value}'. Supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
            )
        return value

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the experiment result bundle to JSON."""
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, raw: str) -> ExperimentResult:
        """Validate and reload an ExperimentResult from JSON."""
        return cls.model_validate_json(raw)
