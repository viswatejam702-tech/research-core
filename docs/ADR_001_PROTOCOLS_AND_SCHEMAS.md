# ADR-001: Structural Protocols & Versioned Pydantic Schemas

## Status
Accepted (2026-12-11)

## Context
Research repositories across post-training evaluation (`llm-eval-harness`), RL/RLVR (`rlvr-reward-hacking`), verified retrieval (`verified-rag`), domain fine-tuning (`vernacular-telugu-llm`), and agent evaluation (`long-horizon-lab`) have widely varying dependency stacks (e.g. PyTorch/CUDA on GPU boxes vs. pure-CPU FastAPI/Next servers vs. Gymnasium environments). Forcing every repository to inherit from a shared base hierarchy or pull in heavy ML dependencies creates tight coupling and import failures.

## Decision
1. Define all public contracts (`ModelAdapter`, `DatasetProvider`, `Evaluator`, `ExperimentRunner`, `ResultStore`) using PEP 544 `typing.Protocol` (`@runtime_checkable`) rather than abstract base classes or a plugin registry.
2. Require `pydantic>=2.7.0` as the sole mandatory dependency of `research-core` and strictly forbid importing `torch`, `transformers`, `scipy`, or `pyarrow` at package initialization time.
3. Attach explicit `schema_version = "1.0.0"` validation to `ExperimentSpec` and `ExperimentResult` so serialized artifacts remain inspectable across versions.

## Consequences
- Downstream packages can adopt `research-core` incrementally without rewriting existing class hierarchies.
- A plain CPU Python environment installs and validates specifications in milliseconds.
