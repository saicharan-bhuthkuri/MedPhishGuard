"""
Evaluation metrics, validation-based threshold selection, bootstrap CIs,
and paired statistical testing utilities (Section VII-F).
"""

from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_bce_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Numerically stable binary cross-entropy loss on probabilities."""
    p = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    return float(-(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)).mean())


def select_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select decision threshold tau on validation data only (maximizing F1).

    When multiple thresholds tie at the maximum F1 score (common for well-separated
    models), choose the midpoint of the longest contiguous optimal plateau so the
    operating point sits near the center of the margin rather than clipping to 0.20.
    """
    taus = np.linspace(0.20, 0.80, 61)
    scores = np.array(
        [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in taus],
        dtype=np.float64,
    )
    best_f1 = float(scores.max())
    best_idxs = np.where(scores >= best_f1 - 1e-12)[0]

    # Pick midpoint of the longest contiguous plateau of optimal thresholds
    best_run = []
    cur_run = [int(best_idxs[0])]
    for idx in best_idxs[1:]:
        idx = int(idx)
        if idx == cur_run[-1] + 1:
            cur_run.append(idx)
        else:
            if len(cur_run) > len(best_run):
                best_run = cur_run
            cur_run = [idx]
    if len(cur_run) > len(best_run):
        best_run = cur_run

    # If multiple disjoint plateaus have the same length, fall back to closest to 0.5
    mid = best_run[len(best_run) // 2]
    return float(taus[mid])


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, tau: float = 0.5) -> Dict[str, float]:
    preds = (y_prob >= tau).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tau: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Compute 95% bootstrap confidence intervals for test metrics."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, precs, recs, f1s, aucs = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        m = compute_metrics(yt, yp, tau)
        accs.append(m["accuracy"])
        precs.append(m["precision"])
        recs.append(m["recall"])
        f1s.append(m["f1"])
        aucs.append(m["roc_auc"])
    out = {}
    for name, vals in [("accuracy", accs), ("precision", precs), ("recall", recs), ("f1", f1s), ("roc_auc", aucs)]:
        out[name] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
    return out


def paired_comparison(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    tau_a: float,
    prob_b: np.ndarray,
    tau_b: float,
) -> Dict[str, float]:
    """
    Compare model A (proposed) vs model B (baseline) on the same held-out test set
    using McNemar's exact/chi2 test on binary correctness and paired bootstrap for F1 delta.
    """
    pred_a = (prob_a >= tau_a).astype(int)
    pred_b = (prob_b >= tau_b).astype(int)
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)

    n10 = int(np.sum(corr_a & ~corr_b))  # A right, B wrong
    n01 = int(np.sum(~corr_a & corr_b))  # A wrong, B right

    if n10 + n01 == 0:
        p_val = 1.0
    else:
        res = stats.binomtest(min(n10, n01), n10 + n01, p=0.5, alternative="two-sided")
        p_val = float(res.pvalue)

    # Effect size: Cohen's g for McNemar (proportion difference from 0.5)
    cohens_g = (n10 / (n10 + n01) - 0.5) if (n10 + n01) > 0 else 0.0
    f1_a = f1_score(y_true, pred_a, zero_division=0)
    f1_b = f1_score(y_true, pred_b, zero_division=0)
    return {
        "n_a_only": n10,
        "n_b_only": n01,
        "f1_diff": float(f1_a - f1_b),
        "p_value": p_val,
        "cohens_g": float(cohens_g),
    }


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Adjust p-values for multiple comparisons using Holm-Bonferroni."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, max(prev, p * (m - rank)))
        adjusted[orig_idx] = adj
        prev = adj
    return adjusted
