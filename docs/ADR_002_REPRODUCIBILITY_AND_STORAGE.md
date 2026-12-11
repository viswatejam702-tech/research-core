# ADR-002: Local-First Storage & Reproducibility Boundaries

## Status
Accepted (2026-12-11)

## Context
Experiment code should produce deterministic, inspectable local records from a clean checkout without requiring a running PostgreSQL cluster, Redis queue, or external cloud storage bucket, while also documenting honestly what deterministic seeding can and cannot guarantee.

## Decision
1. **LocalResultStore Layout:** Store human-readable `spec.json` and `result.json`, streamable `examples.jsonl`, optional Zstd `examples.parquet` (`pyarrow`), and a lightweight SQLite index (`metadata.sqlite`) inside a single directory.
2. **Honest Seed Reporting:** `set_global_seeds()` returns a `SeedReport` explicitly listing what was seeded (`python.random`, loaded `numpy`/`torch`) and reminding callers of non-determinism sources outside Python's control (`PYTHONHASHSEED`, GPU kernels, remote API sampling).
3. **Resampling Unit Tracking:** `bootstrap_ci` and `paired_bootstrap_diff` accept optional `unit_ids` to perform cluster resampling when multiple seeds or turns share the same underlying `item_id`.

## Consequences
- Every experiment runs offline and persists reloadable, verifiable artifacts locally.
- Heavy analytics engines (DuckDB, PostgreSQL in Aegis) can ingest exported JSON/Parquet tables cleanly without coupling `research-core` to server databases.
