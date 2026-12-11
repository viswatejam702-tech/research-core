from __future__ import annotations

import math

from hypothesis import given, settings
from hypothesis import strategies as st
from research_core.metrics import (
    benjamini_hochberg,
    bootstrap_ci,
    compute_auroc,
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_cohens_kappa,
    compute_confusion_matrix,
    compute_ranking_metrics,
    holm_bonferroni,
    mcnemar_exact,
    ndcg_at_k,
    paired_bootstrap_diff,
)


def test_classification_and_multiclass_confusion_matrix() -> None:
    y_true = [1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0]
    out = compute_classification_metrics(y_true, y_pred)
    assert out["n"] == 6
    assert out["confusion_matrix"]["tp"] == 2
    assert out["confusion_matrix"]["tn"] == 2
    assert out["confusion_matrix"]["fp"] == 1
    assert out["confusion_matrix"]["fn"] == 1
    assert math.isclose(out["accuracy"], 4 / 6, abs_tol=1e-5)
    assert math.isclose(out["precision"], 2 / 3, abs_tol=1e-5)
    assert math.isclose(out["recall"], 2 / 3, abs_tol=1e-5)

    empty = compute_classification_metrics([], [])
    assert empty["n"] == 0
    assert empty["warnings"] == ["empty_inputs"]

    mc = compute_confusion_matrix(["a", "b", "c", "a"], ["a", "a", "c", "b"], labels=["a", "b", "c"])
    assert mc["matrix"] == [[1, 1, 0], [1, 0, 0], [0, 0, 1]]


def test_ranking_metrics_known_values() -> None:
    # Query 1: relevant at rank 1 (RR=1.0); Query 2: relevant at rank 2 (RR=0.5) -> MRR = 0.75
    metrics = compute_ranking_metrics([[1, 0, 0], [0, 1, 0]], k=2)
    assert math.isclose(metrics["mrr"], 0.75, abs_tol=1e-6)
    assert math.isclose(metrics["precision_at_k"], 0.5, abs_tol=1e-6)
    assert math.isclose(metrics["recall_at_k"], 1.0, abs_tol=1e-6)
    # Query 2 NDCG@2: DCG = 1/log2(3), IDCG = 1/log2(2)=1 -> 0.63093; avg = (1 + 0.63093)/2
    assert math.isclose(ndcg_at_k([0, 1, 0], 2), 1.0 / math.log2(3), abs_tol=1e-6)


def test_calibration_and_auroc_analytical() -> None:
    # Separable scores -> AUROC = 1.0
    outcomes = [0, 0, 1, 1]
    confs = [0.1, 0.2, 0.8, 0.9]
    calib = compute_calibration_metrics(outcomes, confs, num_bins=5)
    assert calib["auroc"] == 1.0
    assert calib["ece"] > 0.0
    assert len(calib["reliability_bins"]) == 5
    # Single class -> AUROC is None with warning
    single = compute_calibration_metrics([1, 1, 1], [0.7, 0.8, 0.9], num_bins=5)
    assert single["auroc"] is None
    assert "single_class_auroc_undefined" in single["warnings"]


def test_cohens_kappa_analytical_and_paradox_warning() -> None:
    # 2x2 table: TP=40, FP=10, FN=10, TN=40 => Po=0.8, Pe=0.5 => kappa=0.6
    r1 = [1] * 50 + [0] * 50
    r2 = [1] * 40 + [0] * 10 + [1] * 10 + [0] * 40
    res = compute_cohens_kappa(r1, r2, bootstrap_samples=100, seed=42)
    assert math.isclose(res["kappa"], 0.6, abs_tol=1e-6)
    assert res["interpretation"] == "Moderate Agreement"

    # High prevalence paradox: 95 TP, 2 FP, 2 FN, 1 TN -> Po=0.96, very skewed prevalence -> low kappa
    p1 = [1] * 97 + [0] * 3
    p2 = [1] * 95 + [0] * 2 + [1] * 2 + [0] * 1
    paradox = compute_cohens_kappa(p1, p2, bootstrap_samples=100, seed=42)
    assert paradox["observed_agreement"] == 0.96
    assert paradox["kappa"] < 0.40
    assert "high_prevalence_kappa_paradox_low_kappa_despite_high_agreement" in paradox["warnings"]


def test_cluster_bootstrap_paired_comparison_and_mcnemar() -> None:
    vals = [1.0, 0.0, 1.0, 0.0, 0.5, 0.5]
    unit_ids = ["u1", "u1", "u2", "u2", "u3", "u3"]
    ci = bootstrap_ci(vals, n_resamples=300, seed=42, unit_ids=unit_ids)
    assert ci["resampling_unit"] == "cluster"
    assert ci["n_units"] == 3
    assert ci["n"] == 6

    base = [1.0, 1.0, 0.9, 0.9, 1.0, 0.9]
    cand = [0.2, 0.1, 0.3, 0.2, 0.2, 0.1]
    diff = paired_bootstrap_diff(base, cand, n_resamples=300, seed=42)
    assert diff["mean_diff"] < -0.6
    assert diff["ci_upper"] < 0.0
    assert diff["p_value"] < 0.05

    mc = mcnemar_exact([True] * 12, [False] * 10 + [True] * 2)
    assert mc["b_regressions"] == 10
    assert mc["c_improvements"] == 0
    assert math.isclose(mc["p_value"], 2.0 * (0.5 ** 10), abs_tol=1e-6)

    adj_h = holm_bonferroni([0.01, 0.04, 0.03])
    adj_bh = benjamini_hochberg([0.01, 0.04, 0.03])
    assert adj_h[0] <= adj_h[2] <= adj_h[1]
    assert adj_bh[0] <= adj_bh[2] <= adj_bh[1]


@settings(max_examples=40, deadline=None)
@given(
    pairs=st.lists(
        st.tuples(st.integers(0, 1), st.integers(0, 1)),
        min_size=1,
        max_size=40,
    )
)
def test_property_confusion_matrix_matches_accuracy(pairs: list[tuple[int, int]]) -> None:
    y_true = [p[0] for p in pairs]
    y_pred = [p[1] for p in pairs]
    res = compute_classification_metrics(y_true, y_pred)
    cm = res["confusion_matrix"]
    assert cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"] == len(pairs)
    assert math.isclose((cm["tp"] + cm["tn"]) / len(pairs), res["accuracy"], abs_tol=1e-5)


@settings(max_examples=40, deadline=None)
@given(
    pairs=st.lists(
        st.tuples(st.integers(0, 1), st.floats(min_value=0.0, max_value=1.0, allow_nan=False)),
        min_size=2,
        max_size=40,
    )
)
def test_property_calibration_bounds(pairs: list[tuple[int, float]]) -> None:
    outcomes = [p[0] for p in pairs]
    confs = [p[1] for p in pairs]
    res = compute_calibration_metrics(outcomes, confs, num_bins=5)
    assert 0.0 <= res["ece"] <= 1.0 + 1e-6
    assert 0.0 <= res["brier_score"] <= 1.0 + 1e-6
    auroc = compute_auroc(outcomes, confs)
    if len(set(outcomes)) == 2:
        assert auroc is not None and 0.0 <= auroc <= 1.0
    else:
        assert auroc is None
