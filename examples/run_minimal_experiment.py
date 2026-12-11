"""
Minimal CPU-only runnable experiment example demonstrating research-core:
- Typed ExperimentSpec validation
- Structural ModelAdapter, DatasetProvider, Evaluator implementations
- Deterministic run execution + replay check
- Local JSONL + SQLite (+ optional Parquet) serialization and reload
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

from research_core import (
    DatasetExample,
    DatasetProvenance,
    DecodingConfig,
    DeterministicExperimentRunner,
    ExampleResult,
    ExperimentSpec,
    FailureCategory,
    LocalResultStore,
    MetricDefinition,
    MetricSummary,
    ModelOutput,
    ModelSpec,
    PromptConfig,
    compute_calibration_metrics,
    compute_classification_metrics,
    config_sha256,
)


class ExactLookupDataset:
    def __init__(self, items: Sequence[DatasetExample]) -> None:
        self._items = list(items)
        digest = config_sha256([{"id": x.item_id, "p": x.prompt, "e": x.expected_output} for x in self._items])
        self._prov = DatasetProvenance(
            dataset_id="toy-arithmetic-qa",
            version="1.0.0",
            split="test",
            content_sha256=digest,
            license="MIT",
            item_count=len(self._items),
        )

    @property
    def provenance(self) -> DatasetProvenance:
        return self._prov

    def load(self) -> list[DatasetExample]:
        return list(self._items)


class RuleBasedMockAdapter:
    """Explicitly labeled deterministic mock adapter for offline smoke verification."""

    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = dict(responses)

    @property
    def model_id(self) -> str:
        return "mock/rule-arithmetic-v1"

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        decoding: DecodingConfig | None = None,
        seed: int = 42,
    ) -> ModelOutput:
        _ = (system_prompt, decoding, seed)
        answer = self._responses.get(prompt, "unknown")
        conf = 0.9 if answer != "unknown" else 0.35
        return ModelOutput(
            text=answer,
            latency_ms=1.2,
            prompt_tokens=len(prompt.split()),
            completion_tokens=1,
            confidence=conf,
            confidence_source="explicit_mock_score",
        )

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        system_prompt: str | None = None,
        decoding: DecodingConfig | None = None,
        seed: int = 42,
    ) -> list[ModelOutput]:
        return [self.generate(p, system_prompt=system_prompt, decoding=decoding, seed=seed) for p in prompts]


class ExactMatchEvaluator:
    @property
    def name(self) -> str:
        return "exact-match-v1"

    def evaluate_example(
        self,
        example: DatasetExample,
        output: ModelOutput,
        *,
        seed: int = 42,
    ) -> ExampleResult:
        passed = output.text.strip() == str(example.expected_output).strip()
        return ExampleResult(
            item_id=example.item_id,
            seed=seed,
            category=example.category,
            prompt=example.prompt,
            expected_output=example.expected_output,
            observed_output=output.text,
            score=1.0 if passed else 0.0,
            passed=passed,
            confidence=output.confidence,
            failure_category=FailureCategory.NONE if passed else FailureCategory.INCORRECT_OUTPUT,
            latency_ms=output.latency_ms,
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
        )

    def aggregate(self, results: Sequence[ExampleResult]) -> dict[str, MetricSummary]:
        y_true = [1 for _ in results]
        y_pred = [1 if r.passed else 0 for r in results]
        cls = compute_classification_metrics(y_true, y_pred)
        confs = [r.confidence if r.confidence is not None else 0.5 for r in results]
        calib = compute_calibration_metrics(y_pred, confs, num_bins=5)
        return {
            "accuracy": MetricSummary(
                name="accuracy",
                value=cls["accuracy"],
                n=cls["n"],
                metadata={"confusion_matrix": cls["confusion_matrix"]},
            ),
            "ece": MetricSummary(
                name="ece",
                value=calib["ece"],
                n=calib["n"],
                metadata={"brier_score": calib["brier_score"]},
            ),
        }


def main() -> None:
    examples = [
        DatasetExample(item_id="q1", prompt="2 + 2 =", expected_output="4", category="arithmetic"),
        DatasetExample(item_id="q2", prompt="3 * 5 =", expected_output="15", category="arithmetic"),
        DatasetExample(item_id="q3", prompt="9 - 4 =", expected_output="5", category="arithmetic"),
        DatasetExample(item_id="q4", prompt="8 / 2 =", expected_output="4", category="arithmetic"),
    ]
    dataset = ExactLookupDataset(examples)
    adapter = RuleBasedMockAdapter({"2 + 2 =": "4", "3 * 5 =": "15", "9 - 4 =": "5", "8 / 2 =": "99"})
    evaluator = ExactMatchEvaluator()

    spec = ExperimentSpec(
        experiment_id="exp-minimal-demo",
        name="Minimal Arithmetic Verification",
        research_question="Does DeterministicExperimentRunner record and replay exact-match results?",
        hypothesis="Deterministic execution yields identical scores across replays.",
        model=ModelSpec(model_id=adapter.model_id, provider="mock"),
        dataset=dataset.provenance,
        prompt=PromptConfig(template_id="raw", template_version="1.0.0", prompt_template="{prompt}"),
        decoding=DecodingConfig(temperature=0.0, max_new_tokens=16),
        seeds=[42, 7],
        metrics=[MetricDefinition(name="accuracy", kind="classification")],
    )

    runner = DeterministicExperimentRunner()
    result = runner.run(spec, adapter=adapter, dataset=dataset, evaluator=evaluator, bootstrap_resamples=200)
    replay = runner.verify_replay(spec, result, adapter=adapter, dataset=dataset, evaluator=evaluator)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = LocalResultStore(Path(tmpdir))
        store.save_result(result, spec=spec)
        reloaded = store.load_result(result.run_id)
        examples_reloaded = store.load_examples(result.run_id)
        runs = store.list_runs(experiment_id=spec.experiment_id)
        print(
            {
                "run_id": reloaded.run_id,
                "accuracy": reloaded.metric_summaries["accuracy"].value,
                "overall_score_ci": [
                    reloaded.metric_summaries["overall_score"].ci_lower,
                    reloaded.metric_summaries["overall_score"].ci_upper,
                ],
                "resampling_unit": reloaded.metric_summaries["overall_score"].metadata.get("resampling_unit"),
                "examples_reloaded": len(examples_reloaded),
                "runs_indexed": len(runs),
                "replay_exact_match": replay["exact_match"],
            }
        )


if __name__ == "__main__":
    main()
