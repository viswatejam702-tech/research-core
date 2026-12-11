"""
Typed, schema-versioned experiment specifications for reproducible ML research.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0.0"
SUPPORTED_SCHEMA_VERSIONS = frozenset({"1.0.0"})


class RunStatus(str, Enum):
    """Explicit lifecycle state for any experiment run."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ModelSpec(BaseModel):
    """Identifies the target model and tokenizer revisions."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(..., min_length=1, max_length=256)
    revision: str = Field(default="main", min_length=1, max_length=128)
    tokenizer_id: str | None = Field(default=None, max_length=256)
    tokenizer_revision: str | None = Field(default=None, max_length=128)
    provider: str = Field(default="local", min_length=1, max_length=64)
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _default_tokenizer(self) -> ModelSpec:
        if self.tokenizer_id is None:
            self.tokenizer_id = self.model_id
        if self.tokenizer_revision is None:
            self.tokenizer_revision = self.revision
        return self


class DatasetProvenance(BaseModel):
    """Identifies an evaluation dataset, split, version, and hash provenance."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1, max_length=256)
    version: str = Field(default="1.0.0", min_length=1, max_length=64)
    split: Literal["train", "validation", "test", "held_out", "custom"] = "test"
    source_uri: str | None = Field(default=None, max_length=512)
    content_sha256: str | None = Field(default=None, max_length=64)
    license: str = Field(default="unspecified", min_length=1, max_length=128)
    item_count: int | None = Field(default=None, ge=0)

    @field_validator("content_sha256")
    @classmethod
    def _validate_sha(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if len(cleaned) != 64 or any(ch not in "0123456789abcdef" for ch in cleaned):
            raise ValueError("content_sha256 must be a 64-character lowercase hex digest")
        return cleaned


class PromptConfig(BaseModel):
    """Versioned prompt formatting and system instructions."""

    model_config = ConfigDict(extra="forbid")

    template_id: str = Field(default="default", min_length=1, max_length=128)
    template_version: str = Field(default="1.0.0", min_length=1, max_length=64)
    system_prompt: str | None = Field(default=None, max_length=16000)
    prompt_template: str = Field(default="{prompt}", min_length=1, max_length=32000)
    template_sha256: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _populate_template_hash(self) -> PromptConfig:
        if self.template_sha256 is None:
            payload = json.dumps(
                {
                    "template_id": self.template_id,
                    "template_version": self.template_version,
                    "system_prompt": self.system_prompt,
                    "prompt_template": self.prompt_template,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            self.template_sha256 = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self


class DecodingConfig(BaseModel):
    """Sampling and generation hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)
    max_new_tokens: int = Field(default=128, ge=1, le=32768)
    stop_sequences: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class MetricDefinition(BaseModel):
    """Declares an evaluation metric and its aggregation semantics."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=128)
    kind: Literal["classification", "ranking", "calibration", "scalar", "custom"] = "scalar"
    higher_is_better: bool = True
    aggregation: Literal["mean", "median", "sum", "custom"] = "mean"
    threshold: float | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class EnvironmentMetadata(BaseModel):
    """Execution host and dependency provenance."""

    model_config = ConfigDict(extra="allow")

    python_version: str
    platform: str
    processor: str = "unknown"
    cpu_count: int = Field(default=1, ge=1)
    gpu_available: bool = False
    gpu_name: str | None = None
    torch_version: str | None = None
    git_commit: str | None = None
    lockfile_sha256: str | None = None
    dependency_versions: dict[str, str] = Field(default_factory=dict)


class ExperimentSpec(BaseModel):
    """Canonical typed specification for a research experiment."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION)
    experiment_id: str = Field(default_factory=lambda: f"exp-{uuid4().hex[:12]}")
    name: str = Field(..., min_length=2, max_length=200)
    research_question: str = Field(..., min_length=5, max_length=2000)
    hypothesis: str = Field(..., min_length=5, max_length=2000)
    model: ModelSpec
    dataset: DatasetProvenance
    prompt: PromptConfig = Field(default_factory=PromptConfig)
    decoding: DecodingConfig = Field(default_factory=DecodingConfig)
    seeds: list[int] = Field(default_factory=lambda: [42], min_length=1)
    metrics: list[MetricDefinition] = Field(default_factory=list, min_length=1)
    status: RunStatus = RunStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    environment: EnvironmentMetadata | None = None
    tags: dict[str, str] = Field(default_factory=dict)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported schema_version '{value}'. Supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
            )
        return value

    @field_validator("seeds")
    @classmethod
    def _validate_unique_seeds(cls, seeds: list[int]) -> list[int]:
        if any(seed < 0 for seed in seeds):
            raise ValueError("All random seeds must be non-negative integers")
        if len(set(seeds)) != len(seeds):
            raise ValueError("Duplicate seeds are disallowed in ExperimentSpec.seeds")
        return seeds

    def canonical_payload(self) -> dict[str, Any]:
        """Return deterministic specification payload excluding mutable runtime timestamps/status."""
        data = self.model_dump(mode="json")
        data.pop("created_at", None)
        data.pop("status", None)
        data.pop("environment", None)
        return data

    def canonical_hash(self) -> str:
        """Compute deterministic SHA-256 fingerprint of the experiment configuration."""
        serialized = json.dumps(self.canonical_payload(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the experiment specification cleanly to JSON."""
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, raw: str) -> ExperimentSpec:
        """Validate and parse a JSON string into an ExperimentSpec."""
        return cls.model_validate_json(raw)


def validate_experiment_spec(payload: dict[str, Any] | ExperimentSpec) -> ExperimentSpec:
    """Validate an arbitrary mapping or spec instance against ExperimentSpec."""
    if isinstance(payload, ExperimentSpec):
        return ExperimentSpec.model_validate(payload.model_dump())
    return ExperimentSpec.model_validate(payload)
