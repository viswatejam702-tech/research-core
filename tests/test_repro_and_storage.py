from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from research_core import (
    DatasetExample,
    DatasetProvenance,
    DatasetProvider,
    DecodingConfig,
    DeterministicExperimentRunner,
    Evaluator,
    ExampleResult,
    ExperimentRunner,
    ExperimentSpec,
    FailureCategory,
    LocalResultStore,
    MetricDefinition,
    MetricSummary,
    ModelAdapter,
    ModelOutput,
    ModelSpec,
    ResultStore,
    capture_environment_metadata,
    set_global_seeds,
)


class _DummyDataset:
    def __init__(self) -> None:
        self._prov = DatasetProvenance(dataset_id="dummy", version="1.0.0", split="test", item_count=3)

    @property
    def provenance(self) -> DatasetProvenance:
        return self._prov

    def load(self) -> list[DatasetExample]:
        return [
            DatasetExample(item_id="d1", prompt="a", expected_output="A", category="alpha"),
            DatasetExample(item_id="d2", prompt="b", expected_output="B", category="alpha"),
            DatasetExample(item_id="d3", prompt="c", expected_output="C", category="beta"),
        ]


class _DummyAdapter:
    @property
    def model_id(self) -> str:
        return "mock/dummy"

    def generate(self, prompt: str, *, system_prompt=None, decoding=None, seed: int = 42) -> ModelOutput:
        _ = (system_prompt, decoding, seed)
        return ModelOutput(text=prompt.upper(), latency_ms=0.5, confidence=0.8)

    def generate_batch(self, prompts, *, system_prompt=None, decoding=None, seed: int = 42) -> list[ModelOutput]:
        return [self.generate(p, system_prompt=system_prompt, decoding=decoding, seed=seed) for p in prompts]


class _DummyEvaluator:
    @property
    def name(self) -> str:
        return "upper-match"

    def evaluate_example(self, example: DatasetExample, output: ModelOutput, *, seed: int = 42) -> ExampleResult:
        ok = output.text == str(example.expected_output)
        return ExampleResult(
            item_id=example.item_id,
            seed=seed,
            category=example.category,
            prompt=example.prompt,
            expected_output=example.expected_output,
            observed_output=output.text,
            score=1.0 if ok else 0.0,
            passed=ok,
            confidence=output.confidence,
            failure_category=FailureCategory.NONE if ok else FailureCategory.INCORRECT_OUTPUT,
        )

    def aggregate(self, results) -> dict[str, MetricSummary]:
        return {
            "exact": MetricSummary(
                name="exact",
                value=sum(r.score for r in results) / max(1, len(results)),
                n=len(results),
            )
        }


def test_protocols_and_seed_report_and_env() -> None:
    dataset = _DummyDataset()
    adapter = _DummyAdapter()
    evaluator = _DummyEvaluator()
    runner = DeterministicExperimentRunner()

    assert isinstance(dataset, DatasetProvider)
    assert isinstance(adapter, ModelAdapter)
    assert isinstance(evaluator, Evaluator)
    assert isinstance(runner, ExperimentRunner)

    report = set_global_seeds(123)
    assert report.seed == 123
    assert "python.random" in report.seeded_subsystems
    assert len(report.limitations) >= 1

    env = capture_environment_metadata()
    assert env.cpu_count >= 1
    assert env.python_version


def test_runner_replay_and_local_storage(tmp_path: Path) -> None:
    dataset = _DummyDataset()
    adapter = _DummyAdapter()
    evaluator = _DummyEvaluator()
    spec = ExperimentSpec(
        experiment_id="exp-store-test",
        name="Store Replay Test",
        research_question="Does replay match and storage persist cleanly?",
        hypothesis="Exact determinism yields exact_match=True.",
        model=ModelSpec(model_id="mock/dummy", provider="mock"),
        dataset=dataset.provenance,
        decoding=DecodingConfig(temperature=0.0),
        seeds=[42, 99],
        metrics=[MetricDefinition(name="exact", kind="classification")],
    )
    runner = DeterministicExperimentRunner()
    res = runner.run(spec, adapter=adapter, dataset=dataset, evaluator=evaluator, bootstrap_resamples=100)
    replay = runner.verify_replay(spec, res, adapter=adapter, dataset=dataset, evaluator=evaluator)
    assert replay["exact_match"] is True

    store = LocalResultStore(tmp_path)
    assert isinstance(store, ResultStore)

    has_pyarrow = importlib.util.find_spec("pyarrow") is not None
    store.save_result(res, spec=spec, write_parquet=has_pyarrow)

    reloaded = store.load_result(res.run_id)
    assert reloaded.spec_sha256 == res.spec_sha256
    assert len(store.load_examples(res.run_id)) == 6
    runs = store.list_runs(experiment_id=spec.experiment_id)
    assert len(runs) == 1 and runs[0]["run_id"] == res.run_id

    if has_pyarrow:
        pq_rows = store.load_parquet(runs[0]["examples_parquet_path"])
        assert len(pq_rows) == 6

    with pytest.raises(ValueError):
        store.load_result("..")
