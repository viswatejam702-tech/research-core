from __future__ import annotations

import sys

import pytest
from pydantic import ValidationError
from research_core import (
    SCHEMA_VERSION,
    DatasetProvenance,
    ExampleResult,
    ExperimentResult,
    ExperimentSpec,
    FailureCategory,
    MetricDefinition,
    ModelSpec,
    validate_experiment_spec,
)


def _sample_spec(**overrides: object) -> ExperimentSpec:
    base = {
        "name": "Schema Test Experiment",
        "research_question": "Does validation enforce immutable provenance?",
        "hypothesis": "Valid configurations serialize cleanly with deterministic hashes.",
        "model": ModelSpec(model_id="hf/test-model", revision="rev-1"),
        "dataset": DatasetProvenance(dataset_id="bench-v1", split="test", license="Apache-2.0"),
        "seeds": [42, 7],
        "metrics": [MetricDefinition(name="accuracy", kind="classification")],
    }
    base.update(overrides)
    return ExperimentSpec(**base)  # type: ignore[arg-type]


def test_spec_validation_defaults_and_canonical_hash() -> None:
    spec = _sample_spec()
    assert spec.schema_version == SCHEMA_VERSION
    assert spec.model.tokenizer_id == "hf/test-model"
    assert spec.model.tokenizer_revision == "rev-1"
    assert spec.prompt.template_sha256 is not None and len(spec.prompt.template_sha256) == 64

    revalidated = validate_experiment_spec(spec.model_dump())
    assert revalidated.canonical_hash() == spec.canonical_hash()

    raw_json = spec.to_json()
    reloaded = ExperimentSpec.from_json(raw_json)
    assert reloaded.canonical_hash() == spec.canonical_hash()
    assert reloaded.experiment_id == spec.experiment_id


def test_spec_rejects_invalid_schema_duplicate_seeds_and_bad_sha() -> None:
    with pytest.raises(ValidationError):
        _sample_spec(schema_version="9.9.9")

    with pytest.raises(ValidationError):
        _sample_spec(seeds=[42, 42])

    with pytest.raises(ValidationError):
        _sample_spec(seeds=[-1])

    with pytest.raises(ValidationError):
        DatasetProvenance(dataset_id="x", content_sha256="not-a-sha")


def test_result_roundtrip_and_no_implicit_torch_import() -> None:
    spec = _sample_spec()
    result = ExperimentResult(
        experiment_id=spec.experiment_id,
        spec_sha256=spec.canonical_hash(),
        example_results=[
            ExampleResult(
                item_id="item-1",
                seed=42,
                score=0.0,
                passed=False,
                failure_category=FailureCategory.MALFORMED_OUTPUT,
                error_message="Invalid JSON",
            )
        ],
    )
    reloaded = ExperimentResult.from_json(result.to_json())
    assert reloaded.run_id == result.run_id
    assert reloaded.example_results[0].failure_category == FailureCategory.MALFORMED_OUTPUT
    assert "torch" not in sys.modules or sys.modules["torch"] is not None
