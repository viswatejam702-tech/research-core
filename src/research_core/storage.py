"""
Local-first persistent experiment storage (JSONL + optional Apache Parquet + SQLite index).
Requires no external database or network service.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .results import ExampleResult, ExperimentResult
from .specs import ExperimentSpec


class LocalResultStore:
    """
    Stores experiment specifications, per-example JSONL logs, optional Parquet tables,
    and an indexed SQLite metadata catalog under a single workspace directory.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.runs_dir = self.root_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root_dir / "metadata.sqlite"
        self._init_sqlite()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiment_runs (
                    run_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    spec_sha256 TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    duration_ms REAL NOT NULL,
                    example_count INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL,
                    result_path TEXT NOT NULL,
                    examples_jsonl_path TEXT NOT NULL,
                    examples_parquet_path TEXT
                )
                """
            )
            conn.commit()

    def _run_dir(self, run_id: str) -> Path:
        safe_id = "".join(ch for ch in run_id if ch.isalnum() or ch in ("-", "_", "."))
        if not safe_id or safe_id in (".", ".."):
            raise ValueError(f"Unsafe run_id: {run_id!r}")
        path = (self.runs_dir / safe_id).resolve()
        if path.parent != self.runs_dir.resolve():
            raise ValueError(f"Path traversal rejected for run_id: {run_id!r}")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_result(
        self,
        result: ExperimentResult,
        spec: ExperimentSpec | None = None,
        *,
        write_parquet: bool = False,
    ) -> str:
        """Persist result JSON, JSONL per-example records, optional spec/Parquet, and SQLite index row."""
        run_dir = self._run_dir(result.run_id)
        if spec is not None:
            (run_dir / "spec.json").write_text(spec.to_json(), encoding="utf-8")

        result_path = run_dir / "result.json"
        result_path.write_text(result.to_json(), encoding="utf-8")

        jsonl_path = run_dir / "examples.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for item in result.example_results:
                handle.write(item.model_dump_json() + "\n")

        parquet_path_str: str | None = None
        if write_parquet:
            pq_path = self.export_parquet(result.example_results, run_dir / "examples.parquet")
            parquet_path_str = str(pq_path)

        metrics_compact = {
            k: {"value": v.value, "n": v.n, "ci_lower": v.ci_lower, "ci_upper": v.ci_upper}
            for k, v in result.metric_summaries.items()
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiment_runs (
                    run_id, experiment_id, spec_sha256, schema_version, status,
                    started_at, completed_at, duration_ms, example_count,
                    metrics_json, result_path, examples_jsonl_path, examples_parquet_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.run_id,
                    result.experiment_id,
                    result.spec_sha256,
                    result.schema_version,
                    result.status.value,
                    result.started_at.isoformat(),
                    result.completed_at.isoformat() if result.completed_at else None,
                    float(result.duration_ms),
                    len(result.example_results),
                    json.dumps(metrics_compact, sort_keys=True),
                    str(result_path),
                    str(jsonl_path),
                    parquet_path_str,
                ),
            )
            conn.commit()
        return str(result_path)

    def load_result(self, run_id: str) -> ExperimentResult:
        """Reload and schema-validate a stored ExperimentResult."""
        result_path = self._run_dir(run_id) / "result.json"
        if not result_path.exists():
            raise FileNotFoundError(f"No stored result found for run_id='{run_id}'")
        return ExperimentResult.from_json(result_path.read_text(encoding="utf-8"))

    def load_examples(self, run_id: str) -> list[ExampleResult]:
        """Stream and validate per-example records from examples.jsonl."""
        jsonl_path = self._run_dir(run_id) / "examples.jsonl"
        if not jsonl_path.exists():
            raise FileNotFoundError(f"No examples.jsonl found for run_id='{run_id}'")
        records: list[ExampleResult] = []
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    records.append(ExampleResult.model_validate_json(stripped))
        return records

    def list_runs(self, *, experiment_id: str | None = None) -> list[dict[str, Any]]:
        """Query lightweight run metadata from SQLite without loading large per-example payloads."""
        query = "SELECT * FROM experiment_runs"
        params: list[Any] = []
        if experiment_id is not None:
            query += " WHERE experiment_id = ?"
            params.append(experiment_id)
        query += " ORDER BY started_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["metrics"] = json.loads(item.pop("metrics_json"))
            out.append(item)
        return out

    @staticmethod
    def export_parquet(examples: list[ExampleResult], output_path: str | Path) -> Path:
        """Write ExampleResult records to Zstd Parquet using optional pyarrow."""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError(
                "Parquet support requires optional dependency 'pyarrow'. Install with: pip install research-core[parquet]"
            ) from exc

        rows = [
            {
                "item_id": r.item_id,
                "seed": r.seed,
                "category": r.category,
                "prompt": r.prompt or "",
                "expected_json": json.dumps(r.expected_output, default=str),
                "observed_json": json.dumps(r.observed_output, default=str),
                "score": float(r.score),
                "passed": bool(r.passed),
                "confidence": float(r.confidence) if r.confidence is not None else None,
                "failure_category": r.failure_category.value,
                "error_message": r.error_message or "",
                "latency_ms": float(r.latency_ms),
                "prompt_tokens": int(r.prompt_tokens),
                "completion_tokens": int(r.completion_tokens),
                "metrics_json": json.dumps(r.metrics, sort_keys=True),
                "metadata_json": json.dumps(r.metadata, sort_keys=True, default=str),
            }
            for r in examples
        ]
        table = pa.Table.from_pylist(rows)
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dest, compression="zstd")
        return dest

    @staticmethod
    def load_parquet(parquet_path: str | Path) -> list[dict[str, Any]]:
        """Read Parquet rows cleanly into Python dicts."""
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError(
                "Parquet support requires optional dependency 'pyarrow'. Install with: pip install research-core[parquet]"
            ) from exc
        table = pq.read_table(parquet_path)
        rows: list[dict[str, Any]] = list(table.to_pylist())
        return rows
