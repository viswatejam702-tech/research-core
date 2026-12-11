# research-core

A small, CPU-first, dependency-light shared Python package (`pydantic>=2.7.0` core dependency) providing typed experiment specifications, typed evaluation result schemas, runtime protocols, statistical and calibration metrics, reproducibility helpers, and local-first storage (JSONL, Parquet, SQLite) across independent ML research repositories.

## Design Goals

- **Zero GPU requirement:** Runs in plain Python environments without importing `torch` or `transformers`.
- **No circular dependencies or monolithic plugins:** Small, composable submodules (`specs`, `results`, `protocols`, `metrics`, `repro`, `storage`).
- **Explicit schema versioning:** Public schemas carry `schema_version = "1.0.0"` with strict Pydantic v2 validation.
- **Optional extras:** Install `[parquet]` for Apache Parquet serialization, `[stats]` for optional SciPy helpers, and `[dev]` for `pytest` / `hypothesis` / `mypy` / `ruff`.

## Installation

```bash
pip install -e ./research-core
# With optional Parquet & test tooling:
pip install -e "./research-core[parquet,dev]"
```

## Quickstart

```bash
python research-core/examples/run_minimal_experiment.py
```

See [API Documentation](docs/API.md), [ADR-001](docs/ADR_001_PROTOCOLS_AND_SCHEMAS.md), and [ADR-002](docs/ADR_002_REPRODUCIBILITY_AND_STORAGE.md).
