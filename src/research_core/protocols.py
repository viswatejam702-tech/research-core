"""
Structural typing protocols (PEP 544) for composable research infrastructure.
No mandatory base-class inheritance or plugin framework required.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .results import ExampleResult, ExperimentResult, MetricSummary
from .specs import DatasetProvenance, DecodingConfig, ExperimentSpec


@dataclass(frozen=True)
class DatasetExample:
    """Typed single dataset record supplied by a DatasetProvider."""

    item_id: str
    prompt: str
    expected_output: Any = None
    category: str = "general"
    reference_label: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelOutput:
    """Normalized return value from a ModelAdapter."""

    text: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    confidence: float | None = None
    confidence_source: str = "unavailable"
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ModelAdapter(Protocol):
    """Protocol implemented by local HF, API, or deterministic mock model adapters."""

    @property
    def model_id(self) -> str: ...

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        decoding: DecodingConfig | None = None,
        seed: int = 42,
    ) -> ModelOutput: ...

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        system_prompt: str | None = None,
        decoding: DecodingConfig | None = None,
        seed: int = 42,
    ) -> list[ModelOutput]: ...


@runtime_checkable
class DatasetProvider(Protocol):
    """Protocol for versioned dataset loaders."""

    @property
    def provenance(self) -> DatasetProvenance: ...

    def load(self) -> list[DatasetExample]: ...


@runtime_checkable
class Evaluator(Protocol):
    """Protocol for task/metric evaluators."""

    @property
    def name(self) -> str: ...

    def evaluate_example(
        self,
        example: DatasetExample,
        output: ModelOutput,
        *,
        seed: int = 42,
    ) -> ExampleResult: ...

    def aggregate(
        self,
        results: Sequence[ExampleResult],
    ) -> dict[str, MetricSummary]: ...


@runtime_checkable
class ExperimentRunner(Protocol):
    """Protocol for running and replaying typed experiments."""

    def run(
        self,
        spec: ExperimentSpec,
        *,
        adapter: ModelAdapter,
        dataset: DatasetProvider,
        evaluator: Evaluator,
    ) -> ExperimentResult: ...


@runtime_checkable
class ResultStore(Protocol):
    """Protocol for persistent local-first result storage backends."""

    def save_result(self, result: ExperimentResult, spec: ExperimentSpec | None = None) -> str: ...

    def load_result(self, run_id: str) -> ExperimentResult: ...

    def list_runs(self, *, experiment_id: str | None = None) -> list[dict[str, Any]]: ...

    def load_examples(self, run_id: str) -> list[ExampleResult]: ...
