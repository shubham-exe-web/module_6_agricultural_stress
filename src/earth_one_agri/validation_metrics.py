"""
Validation metrics, FAR-matched lead-time calibration, exact McNemar & paired
Wilcoxon hypothesis tests, and hierarchical cluster block bootstrap.
"""

from __future__ import annotations
from typing import Dict, Tuple
import numpy as np
from scipy import stats


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U equivalence)."""
    yt = np.asarray(y_true, dtype=int).ravel()
    ys = np.asarray(y_score, dtype=float).ravel()
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(ys)
    sum_pos_ranks = float(np.sum(ranks[yt == 1]))
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared probability error (Brier score)."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    return float(np.mean((yp - yt) ** 2))


def calibrate_far_matched_threshold(
    control_scores: np.ndarray,
    target_far: float = 0.05,
) -> float:
    """
    Calibrate a decision threshold tau on training-fold control (negative)
    sequences so that the empirical false-alarm rate equals target_far.
    """
    neg = np.asarray(control_scores, dtype=float).ravel()
    if neg.size == 0:
        return 0.5
    q = float(np.clip(1.0 - target_far, 0.0, 1.0))
    return float(np.quantile(neg, q))


def compute_far_matched_lead_time(
    gasi_series: np.ndarray,
    optical_onset_step: int,
    threshold_tau: float,
    step_days: float = 1.0,
    min_consecutive: int = 3,
) -> float:
    """
    Compute advance lead time (days) prior to optical canopy decline onset,
    requiring >= min_consecutive consecutive steps with GASI > threshold_tau.
    Positive values indicate detection BEFORE optical onset.
    """
    s = np.asarray(gasi_series, dtype=float)
    above = (s > threshold_tau).astype(int)
    run = 0
    onset_step = None
    for t in range(len(above)):
        if above[t] == 1:
            run += 1
            if run >= min_consecutive:
                onset_step = t - min_consecutive + 1
                break
        else:
            run = 0
    if onset_step is None:
        return 0.0
    return float((optical_onset_step - onset_step) * step_days)


def mcnemar_exact_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> Dict[str, float | int]:
    """
    Exact two-sided McNemar test comparing binary classification correctness
    of model A vs model B on paired instances.
    """
    yt = np.asarray(y_true, dtype=int).ravel()
    ca = (np.asarray(pred_a, dtype=int).ravel() == yt)
    cb = (np.asarray(pred_b, dtype=int).ravel() == yt)
    n01 = int(np.sum((~ca) & cb))  # A wrong, B right
    n10 = int(np.sum(ca & (~cb)))  # A right, B wrong
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(min(n01, n10), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {"n10_a_better": n10, "n01_b_better": n01, "p_value": p_val}


def paired_wilcoxon_test(scores_a: np.ndarray, scores_b: np.ndarray) -> Dict[str, float]:
    """Two-tailed paired Wilcoxon signed-rank test."""
    a = np.asarray(scores_a, dtype=float).ravel()
    b = np.asarray(scores_b, dtype=float).ravel()
    diff = a - b
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0}
    res = stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue)}


def hierarchical_cluster_bootstrap_auroc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    cluster_ids: np.ndarray,
    block_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Two-stage hierarchical cluster bootstrap (outer cluster = testbed,
    inner unit = spatial block nested within testbed).
    """
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    cids = np.asarray(cluster_ids)
    bids = np.asarray(block_ids)

    unique_clusters = np.unique(cids)
    cluster_block_indices = {}
    for c in unique_clusters:
        c_mask = (cids == c)
        u_blocks = np.unique(bids[c_mask])
        cluster_block_indices[c] = [np.where(c_mask & (bids == b))[0] for b in u_blocks]

    boots = []
    for _ in range(n_boot):
        sampled_clusters = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        idx_list = []
        for c in sampled_clusters:
            blocks = cluster_block_indices[c]
            chosen_b = rng.integers(0, len(blocks), size=len(blocks))
            for bi in chosen_b:
                idx_list.append(blocks[bi])
        idx = np.concatenate(idx_list)
        if len(np.unique(yt[idx])) < 2:
            continue
        boots.append(compute_auroc(yt[idx], ys[idx]))

    if not boots:
        base = compute_auroc(yt, ys)
        return base, base
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(lo), float(hi)


def compute_event_contingency_metrics(hits: int, misses: int, false_alarms: int, true_negatives: int = 0) -> Dict[str, float]:
    """Compute Event Hit Rate (POD), False Alarm Ratio (FAR), False Positive Rate (FPR), and CSI."""
    pod = hits / max(1, hits + misses)
    far = false_alarms / max(1, hits + false_alarms)
    csi = hits / max(1, hits + misses + false_alarms)
    out = {"POD": float(pod), "FAR": float(far), "CSI": float(csi)}
    if true_negatives > 0 or false_alarms > 0:
        out["FPR"] = float(false_alarms / max(1, false_alarms + true_negatives))
    return out


def holm_bonferroni_adjust(p_values: list[float] | np.ndarray) -> list[float]:
    """
    Step-down Holm-Bonferroni multiplicity adjustment for a family of m p-values.
    Preserves original input order and clips adjusted p-values to [0, 1].
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return [float(x) for x in adjusted]


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided Clopper-Pearson (1 - alpha) binomial confidence interval for k/n."""
    if n <= 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return round(lo, 4), round(hi, 4)


def temporal_block_bootstrap_spearman_ci(
    x: np.ndarray,
    y: np.ndarray,
    block_size: int = 10,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Moving-block temporal bootstrap (default 10-day blocks) for Spearman rank
    correlation to account for daily serial autocorrelation in flux-tower time series.
    """
    xa = np.asarray(x, dtype=float).ravel()
    ya = np.asarray(y, dtype=float).ravel()
    n = len(xa)
    if n < block_size:
        r = float(stats.spearmanr(xa, ya).statistic)
        return r, r
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size
    boots = []
    for _ in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        r = float(stats.spearmanr(xa[idx], ya[idx]).statistic)
        if np.isfinite(r):
            boots.append(r)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return round(float(lo), 3), round(float(hi), 3)


def exact_paired_sign_permutation_test(deltas: np.ndarray | list[float]) -> Dict[str, float | int | list[float]]:
    """
    Exact two-sided paired sign-flip permutation test across R independent clusters
    (e.g., R = 5 regional testbeds; 2^5 = 32 exact sign permutations).
    When all 5/5 clusters improve strictly (delta_r > 0), exact two-sided p = 2/32 = 0.0625
    (minimum achievable two-sided p-value for R = 5).
    """
    d = np.asarray(deltas, dtype=float).ravel()
    r = len(d)
    if r == 0:
        return {"n_clusters": 0, "n_improved": 0, "mean_delta": 0.0, "range": [0.0, 0.0], "p_value_two_sided": 1.0, "p_value_one_sided": 1.0}
    obs_mean = float(np.mean(d))
    abs_obs = abs(obs_mean)
    n_perm = 1 << r
    ge_two = 0
    ge_one = 0
    for mask in range(n_perm):
        signs = np.array([1.0 if (mask & (1 << i)) else -1.0 for i in range(r)], dtype=float)
        perm_mean = float(np.mean(d * signs))
        if abs(perm_mean) >= abs_obs - 1e-12:
            ge_two += 1
        if perm_mean >= obs_mean - 1e-12:
            ge_one += 1
    return {
        "n_clusters": int(r),
        "n_improved": int(np.sum(d > 0.0)),
        "mean_delta": round(obs_mean, 4),
        "range": [round(float(np.min(d)), 4), round(float(np.max(d)), 4)],
        "p_value_two_sided": round(ge_two / n_perm, 5),
        "p_value_one_sided": round(ge_one / n_perm, 5),
    }
