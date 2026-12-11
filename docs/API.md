# research-core API Reference (Schema v1.0.0)

## 1. Schema Versioning & Compatibility
Every `ExperimentSpec` and `ExperimentResult` carries `schema_version = "1.0.0"` validated against `SUPPORTED_SCHEMA_VERSIONS`. Breaking changes to required fields increment the major version; additive optional fields retain compatibility within `"1.0.0"`.

## 2. Typed Specifications (`research_core.specs`)
- `ModelSpec(model_id, revision="main", tokenizer_id=None, tokenizer_revision=None, provider="local", parameters={})`
- `DatasetProvenance(dataset_id, version="1.0.0", split="test", source_uri=None, content_sha256=None, license="unspecified", item_count=None)`
- `PromptConfig(template_id="default", template_version="1.0.0", system_prompt=None, prompt_template="{prompt}", template_sha256=None)`
- `DecodingConfig(temperature=0.0, top_p=1.0, top_k=None, max_new_tokens=128, stop_sequences=[], extra={})`
- `MetricDefinition(name, kind="scalar", higher_is_better=True, aggregation="mean", threshold=None, params={})`
- `ExperimentSpec(...)` with `.canonical_hash()`, `.to_json()`, `.from_json()`, and `validate_experiment_spec()`.

## 3. Typed Results (`research_core.results`)
- `FailureCategory`: `none`, `timeout`, `rate_limit`, `model_error`, `malformed_output`, `validation_error`, `sandbox_violation`, `incorrect_output`, `refusal_error`, `unknown`.
- `ExampleResult(item_id, seed, category, prompt, expected_output, observed_output, score, passed, confidence, failure_category, error_message, latency_ms, prompt_tokens, completion_tokens, metrics, metadata)`
- `MetricSummary(name, value, n, ci_lower, ci_upper, std, metadata)`
- `ExperimentResult(...)` with `.to_json()` and `.from_json()`.

## 4. Protocols (`research_core.protocols`)
Structural PEP 544 runtime-checkable protocols (no base-class lock-in):
- `ModelAdapter`: `model_id`, `generate(...)`, `generate_batch(...)`
- `DatasetProvider`: `provenance`, `load()`
- `Evaluator`: `name`, `evaluate_example(...)`, `aggregate(...)`
- `ExperimentRunner`: `run(...)`
- `ResultStore`: `save_result(...)`, `load_result(...)`, `list_runs(...)`, `load_examples(...)`

## 5. Metrics (`research_core.metrics`)
- **Classification:** `compute_classification_metrics(y_true, y_pred)`, `compute_confusion_matrix(y_true, y_pred, labels=None)`
- **Ranking:** `precision_at_k`, `recall_at_k`, `ndcg_at_k`, `mean_reciprocal_rank`, `compute_ranking_metrics`
- **Calibration:** `compute_auroc`, `compute_calibration_metrics(outcomes, confidences, num_bins=10)`
- **Agreement:** `compute_cohens_kappa(rater1, rater2, bootstrap_samples=400, seed=42)` (exposes prevalence & bias indices)
- **Comparisons & Uncertainty:** `summarize_values`, `bootstrap_ci(..., unit_ids=None)`, `paired_bootstrap_diff(..., unit_ids=None)`, `cohens_d`, `cliffs_delta`, `mcnemar_exact`, `holm_bonferroni`, `benjamini_hochberg`

## 6. Reproducibility & Storage (`research_core.repro`, `research_core.storage`)
- `set_global_seeds(seed, deterministic_torch=False) -> SeedReport`
- `capture_environment_metadata(repo_root=None) -> EnvironmentMetadata`
- `DeterministicExperimentRunner`: `.run(...)`, `.verify_replay(...)`
- `LocalResultStore(root_dir)`: `.save_result(result, spec=None, write_parquet=False)`, `.load_result(run_id)`, `.load_examples(run_id)`, `.list_runs(...)`, `.export_parquet(...)`, `.load_parquet(...)`
