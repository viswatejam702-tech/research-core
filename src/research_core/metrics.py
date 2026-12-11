"""
CPU-first classification, ranking, calibration, inter-rater agreement, and statistical reliability metrics.
Pure Python standard library implementation with explicit edge-case and sample-size diagnostics.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from collections.abc import Sequence
from typing import Any


def compute_confusion_matrix(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Compute a generalized N-class confusion matrix preserving deterministic label ordering."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true ({len(y_true)}) and y_pred ({len(y_pred)}) must have equal length")
    if labels is None:
        ordered = sorted(set(y_true) | set(y_pred), key=lambda x: str(x))
    else:
        ordered = list(labels)
    index = {lbl: idx for idx, lbl in enumerate(ordered)}
    matrix = [[0 for _ in ordered] for _ in ordered]
    for truth, pred in zip(y_true, y_pred):
        if truth in index and pred in index:
            matrix[index[truth]][index[pred]] += 1
    return {"labels": ordered, "matrix": matrix, "total": len(y_true)}


def compute_classification_metrics(
    y_true: Sequence[int | bool],
    y_pred: Sequence[int | bool],
) -> dict[str, Any]:
    """Compute binary classification metrics and explicit confusion matrix counts."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true ({len(y_true)}) and y_pred ({len(y_pred)}) must have equal length")
    n = len(y_true)
    if n == 0:
        return {
            "n": 0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "specificity": 0.0,
            "fpr": 0.0,
            "fnr": 0.0,
            "confusion_matrix": {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "matrix": [[0, 0], [0, 0]]},
            "warnings": ["empty_inputs"],
        }

    tp = sum(1 for t, p in zip(y_true, y_pred) if int(t) == 1 and int(p) == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if int(t) == 0 and int(p) == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if int(t) == 0 and int(p) == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if int(t) == 1 and int(p) == 0)

    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    warnings: list[str] = []
    if n < 30:
        warnings.append(f"small_sample_n={n}")
    if tp + fn == 0:
        warnings.append("no_positive_ground_truth")
    if tn + fp == 0:
        warnings.append("no_negative_ground_truth")

    return {
        "n": n,
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "specificity": round(specificity, 6),
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 6),
        "confusion_matrix": {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "labels": [0, 1],
            "matrix": [[tn, fp], [fn, tp]],
        },
        "warnings": warnings,
    }


def precision_at_k(relevances: Sequence[float | int | bool], k: int) -> float:
    """Fraction of top-k retrieved items with positive relevance (> 0)."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = list(relevances)[:k]
    if not top:
        return 0.0
    hits = sum(1 for r in top if float(r) > 0.0)
    return hits / float(k)


def recall_at_k(
    relevances: Sequence[float | int | bool],
    total_relevant: int | None = None,
    k: int = 10,
) -> float:
    """Fraction of all relevant items recovered within the top-k cutoff."""
    if k <= 0:
        raise ValueError("k must be positive")
    inferred_total = total_relevant if total_relevant is not None else sum(1 for r in relevances if float(r) > 0.0)
    if inferred_total <= 0:
        return 0.0
    hits = sum(1 for r in list(relevances)[:k] if float(r) > 0.0)
    return min(1.0, hits / float(inferred_total))


def ndcg_at_k(relevances: Sequence[float | int], k: int) -> float:
    """Normalized Discounted Cumulative Gain at cutoff k supporting graded non-negative relevances."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = [max(0.0, float(r)) for r in list(relevances)[:k]]
    if not top:
        return 0.0

    def _dcg(rels: Sequence[float]) -> float:
        return float(sum(((2.0**rel) - 1.0) / math.log2(idx + 2.0) for idx, rel in enumerate(rels)))

    dcg = _dcg(top)
    ideal = _dcg(sorted((max(0.0, float(r)) for r in relevances), reverse=True)[:k])
    if ideal <= 0.0:
        return 0.0
    return min(1.0, dcg / ideal)


def mean_reciprocal_rank(ranked_relevances: Sequence[Sequence[float | int | bool]]) -> float:
    """Compute Mean Reciprocal Rank (MRR) over a batch of ranked query results."""
    if not ranked_relevances:
        return 0.0
    total_rr = 0.0
    for rels in ranked_relevances:
        rr = 0.0
        for idx, rel in enumerate(rels):
            if float(rel) > 0.0:
                rr = 1.0 / float(idx + 1)
                break
        total_rr += rr
    return total_rr / float(len(ranked_relevances))


def compute_ranking_metrics(
    queries_relevances: Sequence[Sequence[float | int]],
    *,
    k: int = 10,
    total_relevants: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Aggregate MRR, Precision@k, Recall@k, and NDCG@k across queries."""
    if k <= 0:
        raise ValueError("k must be positive")
    if total_relevants is not None and len(total_relevants) != len(queries_relevances):
        raise ValueError("total_relevants length must match queries_relevances length")
    n = len(queries_relevances)
    if n == 0:
        return {
            "n_queries": 0,
            "k": k,
            "mrr": 0.0,
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "ndcg_at_k": 0.0,
            "warnings": ["empty_queries"],
        }

    p_vals = [precision_at_k(rels, k) for rels in queries_relevances]
    r_vals = [
        recall_at_k(
            rels,
            total_relevant=total_relevants[idx] if total_relevants is not None else None,
            k=k,
        )
        for idx, rels in enumerate(queries_relevances)
    ]
    ndcg_vals = [ndcg_at_k(rels, k) for rels in queries_relevances]

    return {
        "n_queries": n,
        "k": k,
        "mrr": round(mean_reciprocal_rank(queries_relevances), 6),
        "precision_at_k": round(sum(p_vals) / n, 6),
        "recall_at_k": round(sum(r_vals) / n, 6),
        "ndcg_at_k": round(sum(ndcg_vals) / n, 6),
        "warnings": [f"small_sample_n={n}"] if n < 30 else [],
    }


def compute_auroc(
    outcomes: Sequence[int | bool],
    scores: Sequence[float],
) -> float | None:
    """Compute exact AUROC using average-rank Mann-Whitney U statistic (handles ties cleanly)."""
    if len(outcomes) != len(scores):
        raise ValueError("outcomes and scores must have equal length")
    if not outcomes:
        return None
    y = [1 if int(o) == 1 else 0 for o in outcomes]
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    paired = sorted(zip(scores, y), key=lambda pair: pair[0])
    ranks = [0.0] * len(paired)
    idx = 0
    while idx < len(paired):
        end = idx + 1
        while end < len(paired) and paired[end][0] == paired[idx][0]:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        for pos in range(idx, end):
            ranks[pos] = avg_rank
        idx = end

    rank_sum_pos = sum(rank for rank, (_, label) in zip(ranks, paired) if label == 1)
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(u_stat / float(n_pos * n_neg), 6)


def compute_calibration_metrics(
    outcomes: Sequence[int | bool],
    confidences: Sequence[float],
    *,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Brier score, AUROC, and reliability bins."""
    if len(outcomes) != len(confidences):
        raise ValueError("outcomes and confidences must have equal length")
    if num_bins <= 0:
        raise ValueError("num_bins must be positive")
    n = len(outcomes)
    if n == 0:
        return {
            "n": 0,
            "num_bins": num_bins,
            "ece": 0.0,
            "mce": 0.0,
            "brier_score": 0.0,
            "auroc": None,
            "reliability_bins": [],
            "warnings": ["empty_inputs"],
        }

    clipped = [max(0.0, min(1.0, float(c))) for c in confidences]
    targets = [1 if int(o) == 1 else 0 for o in outcomes]
    brier = sum((p - y) ** 2 for p, y in zip(clipped, targets)) / float(n)

    bin_items: list[list[tuple[int, float]]] = [[] for _ in range(num_bins)]
    for y, p in zip(targets, clipped):
        bin_idx = min(num_bins - 1, int(p * num_bins))
        bin_items[bin_idx].append((y, p))

    ece = 0.0
    mce = 0.0
    bins_out: list[dict[str, Any]] = []
    for idx, items in enumerate(bin_items):
        lower = round(idx / num_bins, 6)
        upper = round((idx + 1) / num_bins, 6)
        if not items:
            bins_out.append(
                {
                    "bin_index": idx,
                    "bin_lower": lower,
                    "bin_upper": upper,
                    "count": 0,
                    "avg_confidence": None,
                    "empirical_accuracy": None,
                    "calibration_gap": None,
                }
            )
            continue
        avg_conf = sum(p for _, p in items) / len(items)
        emp_acc = sum(y for y, _ in items) / len(items)
        gap = abs(emp_acc - avg_conf)
        ece += (len(items) / float(n)) * gap
        mce = max(mce, gap)
        bins_out.append(
            {
                "bin_index": idx,
                "bin_lower": lower,
                "bin_upper": upper,
                "count": len(items),
                "avg_confidence": round(avg_conf, 6),
                "empirical_accuracy": round(emp_acc, 6),
                "calibration_gap": round(gap, 6),
            }
        )

    warnings: list[str] = []
    if n < 30:
        warnings.append(f"small_sample_n={n}")
    auroc = compute_auroc(targets, clipped)
    if auroc is None:
        warnings.append("single_class_auroc_undefined")

    return {
        "n": n,
        "num_bins": num_bins,
        "ece": round(ece, 6),
        "mce": round(mce, 6),
        "brier_score": round(brier, 6),
        "auroc": auroc,
        "reliability_bins": bins_out,
        "warnings": warnings,
    }


def _kappa_binary_from_counts(tp: int, tn: int, fp: int, fn: int) -> tuple[float, float, float]:
    total = tp + tn + fp + fn
    if total == 0:
        return 0.0, 0.0, 0.0
    p_o = (tp + tn) / float(total)
    p_e = (((tp + fp) * (tp + fn)) + ((tn + fn) * (tn + fp))) / float(total * total)
    if (1.0 - p_e) <= 1e-12:
        kappa = 1.0 if abs(p_o - 1.0) <= 1e-12 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
    return kappa, p_o, p_e


def compute_cohens_kappa(
    rater1: Sequence[int | bool],
    rater2: Sequence[int | bool],
    *,
    bootstrap_samples: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute binary Cohen's kappa, prevalence/bias indices, max attainable kappa, and bootstrap 95% CI."""
    if len(rater1) != len(rater2):
        raise ValueError("rater1 and rater2 must have equal length")
    n = len(rater1)
    if n == 0:
        return {
            "n": 0,
            "kappa": 0.0,
            "kappa_max": 0.0,
            "observed_agreement": 0.0,
            "expected_agreement": 0.0,
            "prevalence_index": 0.0,
            "bias_index": 0.0,
            "interpretation": "Insufficient Data",
            "ci_95": [0.0, 0.0],
            "confusion_matrix": {"tp": 0, "tn": 0, "fp": 0, "fn": 0},
            "warnings": ["empty_inputs"],
        }

    r1 = [1 if int(v) == 1 else 0 for v in rater1]
    r2 = [1 if int(v) == 1 else 0 for v in rater2]
    tp = sum(1 for a, b in zip(r1, r2) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(r1, r2) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(r1, r2) if a == 1 and b == 0)
    fn = sum(1 for a, b in zip(r1, r2) if a == 0 and b == 1)

    kappa, p_o, p_e = _kappa_binary_from_counts(tp, tn, fp, fn)
    kappa_rounded = round(kappa, 6)
    prevalence_index = abs(tp - tn) / float(n)
    bias_index = abs(fp - fn) / float(n)
    p_max = (min(tp + fp, tp + fn) + min(tn + fn, tn + fp)) / float(n)
    kappa_max = 1.0 if (1.0 - p_e) <= 1e-12 else (p_max - p_e) / (1.0 - p_e)

    if kappa_rounded < 0:
        interpretation = "Poor (Less than chance)"
    elif kappa_rounded <= 0.20:
        interpretation = "Slight Agreement"
    elif kappa_rounded <= 0.40:
        interpretation = "Fair Agreement"
    elif kappa_rounded <= 0.60:
        interpretation = "Moderate Agreement"
    elif kappa_rounded <= 0.80:
        interpretation = "Substantial Agreement"
    else:
        interpretation = "Almost Perfect Agreement"

    rng = random.Random(seed)
    pairs = list(zip(r1, r2))
    boots: list[float] = []
    for _ in range(max(1, bootstrap_samples)):
        sample = [rng.choice(pairs) for _ in range(n)]
        s_tp = sum(1 for a, b in sample if a == 1 and b == 1)
        s_tn = sum(1 for a, b in sample if a == 0 and b == 0)
        s_fp = sum(1 for a, b in sample if a == 1 and b == 0)
        s_fn = sum(1 for a, b in sample if a == 0 and b == 1)
        s_k, _, _ = _kappa_binary_from_counts(s_tp, s_tn, s_fp, s_fn)
        boots.append(s_k)
    boots.sort()
    ci_low = boots[max(0, min(len(boots) - 1, int(0.025 * len(boots))))]
    ci_high = boots[max(0, min(len(boots) - 1, int(0.975 * len(boots))))]

    warnings: list[str] = []
    if prevalence_index >= 0.70 and p_o >= 0.80 and kappa < 0.40:
        warnings.append("high_prevalence_kappa_paradox_low_kappa_despite_high_agreement")
    if bias_index >= 0.20:
        warnings.append(f"rater_marginal_bias_index={round(bias_index, 4)}")
    if n < 30:
        warnings.append(f"small_sample_n={n}")

    return {
        "n": n,
        "kappa": round(kappa, 6),
        "kappa_max": round(kappa_max, 6),
        "observed_agreement": round(p_o, 6),
        "expected_agreement": round(p_e, 6),
        "prevalence_index": round(prevalence_index, 6),
        "bias_index": round(bias_index, 6),
        "interpretation": interpretation,
        "ci_95": [round(ci_low, 6), round(ci_high, 6)],
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "warnings": warnings,
    }


def summarize_values(values: Sequence[float]) -> dict[str, Any]:
    """Basic statistical summary with sample-size and zero-variance indicators."""
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "warnings": ["empty_values"],
        }
    vals = [float(v) for v in values]
    std = statistics.stdev(vals) if n > 1 else 0.0
    warnings: list[str] = []
    if n < 30:
        warnings.append(f"small_sample_n={n}")
    return {
        "n": n,
        "mean": round(sum(vals) / n, 6),
        "median": round(statistics.median(vals), 6),
        "std": round(std, 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
        "warnings": warnings,
    }


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
    unit_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    Percentile bootstrap confidence interval.
    When unit_ids is supplied and contains repeated unit IDs (e.g. multiple seeds per item_id),
    performs block/cluster resampling over unique independent units so repeated measurements are not conflated with independent samples.
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "n_units": 0,
            "resampling_unit": "observation",
            "mean": 0.0,
            "std": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "confidence": confidence,
            "warnings": ["empty_values"],
        }
    vals = [float(v) for v in values]
    mean_val = sum(vals) / n
    std_val = statistics.stdev(vals) if n > 1 else 0.0

    grouped: list[list[float]] | None = None
    resampling_unit = "observation"
    n_units = n
    if unit_ids is not None:
        if len(unit_ids) != n:
            raise ValueError("unit_ids must have equal length to values")
        buckets: dict[str, list[float]] = defaultdict(list)
        for uid, val in zip(unit_ids, vals):
            buckets[str(uid)].append(val)
        n_units = len(buckets)
        if n_units < n:
            grouped = list(buckets.values())
            resampling_unit = "cluster"

    rng = random.Random(seed)
    means: list[float] = []
    if grouped is not None:
        m = len(grouped)
        for _ in range(max(1, n_resamples)):
            total = 0.0
            count = 0
            for _ in range(m):
                cluster = grouped[rng.randrange(m)]
                total += sum(cluster)
                count += len(cluster)
            means.append(total / max(1, count))
    else:
        for _ in range(max(1, n_resamples)):
            means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)

    means.sort()
    alpha = 1.0 - confidence
    low_idx = max(0, min(len(means) - 1, int((alpha / 2.0) * len(means))))
    high_idx = max(0, min(len(means) - 1, int((1.0 - alpha / 2.0) * len(means))))

    warnings: list[str] = []
    if n_units < 30:
        warnings.append(f"small_effective_units={n_units}")
    if resampling_unit == "cluster":
        warnings.append(f"cluster_bootstrap_over_{n_units}_units_for_{n}_observations")

    return {
        "n": n,
        "n_units": n_units,
        "resampling_unit": resampling_unit,
        "mean": round(mean_val, 6),
        "std": round(std_val, 6),
        "ci_lower": round(means[low_idx], 6),
        "ci_upper": round(means[high_idx], 6),
        "confidence": confidence,
        "warnings": warnings,
    }


def cohens_d(base_scores: Sequence[float], cand_scores: Sequence[float]) -> float:
    """Compute paired Cohen's d if equal length and non-zero diff variance, else pooled independent d."""
    if not base_scores or not cand_scores:
        return 0.0
    if len(base_scores) == len(cand_scores) and len(base_scores) > 1:
        diffs = [float(c) - float(b) for b, c in zip(base_scores, cand_scores)]
        sd = statistics.stdev(diffs)
        if sd > 1e-12:
            return round((sum(diffs) / len(diffs)) / sd, 6)
        mean_diff = sum(diffs) / len(diffs)
        return 0.0 if abs(mean_diff) <= 1e-12 else (99.0 if mean_diff > 0 else -99.0)
    if len(base_scores) < 2 or len(cand_scores) < 2:
        return 0.0
    mean_b = sum(base_scores) / len(base_scores)
    mean_c = sum(cand_scores) / len(cand_scores)
    var_b = statistics.variance(base_scores)
    var_c = statistics.variance(cand_scores)
    pooled = math.sqrt(((len(base_scores) - 1) * var_b + (len(cand_scores) - 1) * var_c) / (len(base_scores) + len(cand_scores) - 2))
    if pooled <= 1e-12:
        return 0.0
    return round((mean_c - mean_b) / pooled, 6)


def cliffs_delta(base_scores: Sequence[float], cand_scores: Sequence[float]) -> float:
    """Non-parametric Cliff's delta effect size in [-1, 1] for candidate vs baseline."""
    if not base_scores or not cand_scores:
        return 0.0
    gt = 0
    lt = 0
    for c in cand_scores:
        for b in base_scores:
            if c > b:
                gt += 1
            elif c < b:
                lt += 1
    return round((gt - lt) / float(len(base_scores) * len(cand_scores)), 6)


def paired_bootstrap_diff(
    base_scores: Sequence[float],
    cand_scores: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
    unit_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Paired bootstrap comparison of (candidate - baseline) with optional cluster resampling over unit_ids."""
    if len(base_scores) != len(cand_scores):
        raise ValueError("Paired comparison requires equal-length score sequences")
    n = len(base_scores)
    if n == 0:
        return {
            "n": 0,
            "n_units": 0,
            "resampling_unit": "pair",
            "mean_diff": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "p_value": 1.0,
            "cohens_d": 0.0,
            "cliffs_delta": 0.0,
            "warnings": ["empty_pairs"],
        }

    diffs = [float(c) - float(b) for b, c in zip(base_scores, cand_scores)]
    ci = bootstrap_ci(diffs, confidence=confidence, n_resamples=n_resamples, seed=seed, unit_ids=unit_ids)

    # Bootstrap hypothesis test under centered null distribution
    mean_obs = sum(diffs) / n
    centered = [d - mean_obs for d in diffs]
    null_boot = bootstrap_ci(
        centered,
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed + 17,
        unit_ids=unit_ids,
    )
    # Recompute exact two-sided tail probability over centered resamples
    rng = random.Random(seed + 17)
    grouped: list[list[float]] | None = None
    if unit_ids is not None:
        buckets: dict[str, list[float]] = defaultdict(list)
        for uid, val in zip(unit_ids, centered):
            buckets[str(uid)].append(val)
        if len(buckets) < n:
            grouped = list(buckets.values())

    extreme = 0
    total_r = max(1, n_resamples)
    abs_obs = abs(mean_obs)
    if abs_obs <= 1e-12:
        p_val = 1.0
    else:
        for _ in range(total_r):
            if grouped is not None:
                m = len(grouped)
                tot = 0.0
                cnt = 0
                for _ in range(m):
                    cl = grouped[rng.randrange(m)]
                    tot += sum(cl)
                    cnt += len(cl)
                m_boot = tot / max(1, cnt)
            else:
                m_boot = sum(centered[rng.randrange(n)] for _ in range(n)) / n
            if abs(m_boot) >= abs_obs - 1e-12:
                extreme += 1
        p_val = min(1.0, (extreme + 1.0) / (total_r + 1.0))

    _ = null_boot  # keep seed consistency validated
    res_unit = "cluster_pair" if ci["resampling_unit"] == "cluster" else "pair"
    return {
        "n": n,
        "n_units": ci["n_units"],
        "resampling_unit": res_unit,
        "mean_diff": round(mean_obs, 6),
        "ci_lower": ci["ci_lower"],
        "ci_upper": ci["ci_upper"],
        "p_value": round(p_val, 6),
        "cohens_d": cohens_d(base_scores, cand_scores),
        "cliffs_delta": cliffs_delta(base_scores, cand_scores),
        "warnings": ci["warnings"],
    }


def mcnemar_exact(
    base_passed: Sequence[bool | int],
    cand_passed: Sequence[bool | int],
) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    if len(base_passed) != len(cand_passed):
        raise ValueError("base_passed and cand_passed must have equal length")
    b = sum(1 for base_p, cand_p in zip(base_passed, cand_passed) if bool(base_p) and not bool(cand_p))
    c = sum(1 for base_p, cand_p in zip(base_passed, cand_passed) if not bool(base_p) and bool(cand_p))
    discordant = b + c
    if discordant == 0:
        return {"n": len(base_passed), "b_regressions": 0, "c_improvements": 0, "discordant": 0, "p_value": 1.0}

    k = min(b, c)
    # Exact binomial sum P(X <= k) for X ~ Binomial(discordant, 0.5) doubled
    cum_prob = sum(math.comb(discordant, i) * (0.5 ** discordant) for i in range(k + 1))
    p_value = min(1.0, 2.0 * cum_prob)
    return {
        "n": len(base_passed),
        "b_regressions": b,
        "c_improvements": c,
        "discordant": discordant,
        "p_value": round(p_value, 8),
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values controlling FWER."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        running_max = max(running_max, min(1.0, p_val * factor))
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg step-up adjusted p-values controlling False Discovery Rate (FDR)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda pair: pair[1])
    raw_adj = [min(1.0, p * m / float(rank + 1)) for rank, (_, p) in enumerate(indexed)]
    for idx in range(m - 2, -1, -1):
        raw_adj[idx] = min(raw_adj[idx], raw_adj[idx + 1])
    adjusted = [0.0] * m
    for (orig_idx, _), val in zip(indexed, raw_adj):
        adjusted[orig_idx] = round(val, 6)
    return adjusted
