"""
Reproducibility helpers: deterministic seeding (with documented limitations),
configuration canonical hashing, lazy environment capture, and replayable experiment execution.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .metrics import bootstrap_ci, summarize_values
from .protocols import DatasetProvider, Evaluator, ModelAdapter
from .results import ExampleResult, ExperimentResult, MetricSummary
from .specs import EnvironmentMetadata, ExperimentSpec, RunStatus


@dataclass(frozen=True)
class SeedReport:
    """Explicit record of what PRNG subsystems were seeded and remaining non-determinism sources."""

    seed: int
    seeded_subsystems: list[str]
    limitations: list[str] = field(default_factory=list)


def set_global_seeds(seed: int, *, deterministic_torch: bool = False) -> SeedReport:
    """
    Pin Python's PRNG (and NumPy/Torch only if already imported or explicitly requested).
    Never silently imports torch on CPU-only environments unless deterministic_torch=True.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")

    random.seed(seed)
    seeded = ["python.random"]
    limitations: list[str] = [
        "PYTHONHASHSEED only takes effect at interpreter startup (not dynamically mid-process).",
        "Hosted external model APIs may remain non-deterministic across requests even when seed/temperature=0 are passed.",
    ]

    np_mod = sys.modules.get("numpy")
    if np_mod is not None:
        np_mod.random.seed(seed)
        seeded.append("numpy.random")

    torch_mod = sys.modules.get("torch")
    if torch_mod is None and deterministic_torch:
        try:
            import torch as _torch_mod

            torch_mod = _torch_mod
        except ImportError:
            torch_mod = None
            limitations.append("torch not installed; skipped torch determinism settings.")

    if torch_mod is not None:
        torch_mod.manual_seed(seed)
        seeded.append("torch.manual_seed")
        if deterministic_torch and hasattr(torch_mod, "use_deterministic_algorithms"):
            try:
                torch_mod.use_deterministic_algorithms(True, warn_only=True)
                seeded.append("torch.use_deterministic_algorithms(warn_only=True)")
            except (RuntimeError, TypeError, AttributeError) as exc:
                limitations.append(f"torch deterministic algorithms warning: {exc}")
        limitations.append(
            "Floating-point reductions across distinct CPU SIMD widths or GPU driver versions may still show ULP drift."
        )

    return SeedReport(seed=seed, seeded_subsystems=seeded, limitations=limitations)


def canonical_json(payload: Any) -> str:
    """Deterministic UTF-8 canonical JSON string with sorted keys."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def config_sha256(payload: Any) -> str:
    """Compute SHA-256 digest of any JSON-serializable configuration object."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a local file in bounded chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def capture_environment_metadata(repo_root: str | Path | None = None) -> EnvironmentMetadata:
    """
    Capture host Python, CPU, optional git SHA, lockfile hash, and loaded package versions
    without importing heavy ML runtimes such as torch unless already loaded.
    """
    git_commit: str | None = None
    lockfile_sha: str | None = None
    root = Path(repo_root) if repo_root else Path.cwd()

    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            git_commit = proc.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        git_commit = None

    for candidate_lock in ("requirements.lock", "requirements.txt", "poetry.lock", "uv.lock"):
        lock_path = root / candidate_lock
        if lock_path.exists() and lock_path.is_file():
            lockfile_sha = sha256_file(lock_path)
            break

    deps: dict[str, str] = {}
    for pkg in ("research-core", "pydantic", "pyarrow", "scipy", "numpy", "torch", "transformers"):
        try:
            deps[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue

    torch_mod = sys.modules.get("torch")
    gpu_available = False
    gpu_name: str | None = None
    torch_version = deps.get("torch")
    if torch_mod is not None:
        torch_version = getattr(torch_mod, "__version__", torch_version)
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)) and cuda_mod.is_available():
            gpu_available = True
            try:
                gpu_name = str(cuda_mod.get_device_name(0))
            except (RuntimeError, OSError, AttributeError):
                gpu_name = "cuda"

    return EnvironmentMetadata(
        python_version=platform.python_version(),
        platform=platform.platform(),
        processor=platform.processor() or "unknown",
        cpu_count=max(1, os.cpu_count() or 1),
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        torch_version=torch_version,
        git_commit=git_commit,
        lockfile_sha256=lockfile_sha,
        dependency_versions=deps,
    )


class DeterministicExperimentRunner:
    """Standard CPU-safe ExperimentRunner executing across spec.seeds and computing uncertainty-aware summaries."""

    def __init__(self, *, repo_root: str | Path | None = None) -> None:
        self.repo_root = repo_root

    def run(
        self,
        spec: ExperimentSpec,
        *,
        adapter: ModelAdapter,
        dataset: DatasetProvider,
        evaluator: Evaluator,
        bootstrap_resamples: int = 500,
    ) -> ExperimentResult:
        started_at = datetime.now(timezone.utc)
        t0 = time.perf_counter()
        env = spec.environment or capture_environment_metadata(self.repo_root)
        examples = dataset.load()

        seed_reports: list[dict[str, Any]] = []
        example_results: list[ExampleResult] = []

        for seed in spec.seeds:
            report = set_global_seeds(seed)
            seed_reports.append(
                {
                    "seed": report.seed,
                    "seeded_subsystems": report.seeded_subsystems,
                    "limitations": report.limitations,
                }
            )
            rendered_prompts = [
                spec.prompt.prompt_template.format(prompt=ex.prompt)
                for ex in examples
            ]
            outputs = adapter.generate_batch(
                rendered_prompts,
                system_prompt=spec.prompt.system_prompt,
                decoding=spec.decoding,
                seed=seed,
            )
            if len(outputs) != len(examples):
                raise RuntimeError(
                    f"ModelAdapter.generate_batch returned {len(outputs)} outputs for {len(examples)} examples"
                )
            for ex, out in zip(examples, outputs):
                ex_res = evaluator.evaluate_example(ex, out, seed=seed)
                example_results.append(ex_res)

        summaries: dict[str, MetricSummary] = dict(evaluator.aggregate(example_results))

        # Ensure primary score/pass_rate summaries never omit cluster-aware CI or sample size
        if example_results:
            scores = [r.score for r in example_results]
            passes = [1.0 if r.passed else 0.0 for r in example_results]
            unit_ids = [r.item_id for r in example_results]
            score_ci = bootstrap_ci(scores, n_resamples=bootstrap_resamples, seed=spec.seeds[0], unit_ids=unit_ids)
            pass_ci = bootstrap_ci(passes, n_resamples=bootstrap_resamples, seed=spec.seeds[0], unit_ids=unit_ids)
            summaries.setdefault(
                "overall_score",
                MetricSummary(
                    name="overall_score",
                    value=score_ci["mean"],
                    n=score_ci["n"],
                    ci_lower=score_ci["ci_lower"],
                    ci_upper=score_ci["ci_upper"],
                    std=score_ci["std"],
                    metadata={
                        "n_units": score_ci["n_units"],
                        "resampling_unit": score_ci["resampling_unit"],
                        "warnings": score_ci["warnings"],
                    },
                ),
            )
            summaries.setdefault(
                "pass_rate",
                MetricSummary(
                    name="pass_rate",
                    value=pass_ci["mean"],
                    n=pass_ci["n"],
                    ci_lower=pass_ci["ci_lower"],
                    ci_upper=pass_ci["ci_upper"],
                    std=pass_ci["std"],
                    metadata={
                        "n_units": pass_ci["n_units"],
                        "resampling_unit": pass_ci["resampling_unit"],
                        "warnings": pass_ci["warnings"],
                    },
                ),
            )

        by_cat: dict[str, list[ExampleResult]] = defaultdict(list)
        failure_counter: Counter[str] = Counter()
        for res in example_results:
            by_cat[res.category].append(res)
            failure_counter[res.failure_category.value] += 1

        cat_breakdown: dict[str, dict[str, Any]] = {}
        for cat, items in sorted(by_cat.items()):
            cat_stats = summarize_values([r.score for r in items])
            cat_passes = sum(1 for r in items if r.passed)
            cat_breakdown[cat] = {
                "n": len(items),
                "pass_rate": round(cat_passes / len(items), 6),
                "mean_score": cat_stats["mean"],
                "std": cat_stats["std"],
                "warnings": cat_stats["warnings"],
            }

        completed_at = datetime.now(timezone.utc)
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return ExperimentResult(
            experiment_id=spec.experiment_id,
            spec_sha256=spec.canonical_hash(),
            status=RunStatus.COMPLETED,
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=duration_ms,
            example_results=example_results,
            metric_summaries=summaries,
            category_breakdown=cat_breakdown,
            failure_counts=dict(failure_counter),
            environment=env,
            reproducibility={
                "seeds": spec.seeds,
                "seed_reports": seed_reports,
                "dataset_sha256": dataset.provenance.content_sha256,
                "prompt_template_sha256": spec.prompt.template_sha256,
            },
            notes=[
                f"evaluator={evaluator.name}",
                f"model={adapter.model_id}",
            ],
        )

    def verify_replay(
        self,
        spec: ExperimentSpec,
        prior_result: ExperimentResult,
        *,
        adapter: ModelAdapter,
        dataset: DatasetProvider,
        evaluator: Evaluator,
    ) -> dict[str, Any]:
        """Re-execute an experiment specification and compare against a stored prior run."""
        replayed = self.run(spec, adapter=adapter, dataset=dataset, evaluator=evaluator)
        if prior_result.spec_sha256 != replayed.spec_sha256:
            return {
                "exact_match": False,
                "reason": "spec_sha256_mismatch",
                "prior_spec_sha256": prior_result.spec_sha256,
                "replayed_spec_sha256": replayed.spec_sha256,
            }
        prior_pairs = [(r.item_id, r.seed, r.score, r.passed, r.observed_output) for r in prior_result.example_results]
        replay_pairs = [(r.item_id, r.seed, r.score, r.passed, r.observed_output) for r in replayed.example_results]
        return {
            "exact_match": prior_pairs == replay_pairs,
            "example_count": len(replay_pairs),
            "prior_run_id": prior_result.run_id,
            "replayed_run_id": replayed.run_id,
        }
