"""Statistical hypothesis tests, Holm correction, and Iman-Davenport-Nemenyi CD tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats


def holm_step_down(
    p_values: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Holm-Bonferroni step-down multiplicity correction."""
    alpha_f = float(alpha)
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    p_arr = np.asarray(p_values, dtype=np.float64).reshape(-1)
    m = int(p_arr.size)
    if m == 0:
        return np.empty(0, dtype=bool), np.empty(0, dtype=np.float64)
    if not np.isfinite(p_arr).all() or np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
        raise ValueError("All p_values must be finite and lie in [0, 1].")

    order = np.argsort(p_arr, kind="mergesort")
    p_sorted = p_arr[order]
    multipliers = np.arange(m, 0, -1, dtype=np.float64)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(p_sorted * multipliers))

    p_adjusted = np.empty(m, dtype=np.float64)
    p_adjusted[order] = adj_sorted
    rejected = p_adjusted <= alpha_f
    return rejected, p_adjusted


def one_sided_null_z_and_phipson_smyth(
    fly_value: float,
    null_values: Sequence[float] | np.ndarray,
    higher_is_better: bool = True,
) -> dict[str, float]:
    """Compute parametric z-test and Phipson-Smyth Monte Carlo rank p-value vs null.

    z > 0 and small one-sided p-values always mean that fly_value beats the null. Pass
    higher_is_better=False for errors such as NRMSE or MASE.
    """
    fly = float(fly_value)
    if not np.isfinite(fly):
        raise ValueError(f"fly_value must be finite, got {fly_value}.")
    null_arr = np.asarray(null_values, dtype=np.float64).reshape(-1)
    if null_arr.size == 0 or not np.isfinite(null_arr).all():
        raise ValueError("null_values must be non-empty and finite.")

    b_count = int(null_arr.size)
    null_mean = float(np.mean(null_arr))
    null_std = float(np.std(null_arr, ddof=1)) if b_count > 1 else 0.0

    advantage = fly - null_mean if higher_is_better else null_mean - fly
    if null_std <= 1e-15:
        if advantage > 1e-15:
            z_score, p_z_one, p_z_two = float("inf"), 0.0, 0.0
        elif advantage < -1e-15:
            z_score, p_z_one, p_z_two = float("-inf"), 1.0, 0.0
        else:
            z_score, p_z_one, p_z_two = 0.0, 0.5, 1.0
    else:
        z_score = advantage / null_std
        p_z_one = float(stats.norm.sf(z_score))
        p_z_two = float(min(1.0, 2.0 * stats.norm.sf(abs(z_score))))

    n_better_or_eq = int(np.sum(null_arr >= fly if higher_is_better else null_arr <= fly))
    p_rank_one = float((1 + n_better_or_eq) / (1 + b_count))

    if b_count < 3:
        shapiro_p = float("nan")
    elif float(np.ptp(null_arr)) == 0.0:
        shapiro_p = 1.0
    else:
        shapiro_p = float(stats.shapiro(null_arr).pvalue)

    return {
        "fly_value": fly,
        "null_mean": null_mean,
        "null_std": null_std,
        "z_score": float(z_score),
        "p_z_one_sided": p_z_one,
        "p_z_two_sided": p_z_two,
        "p_rank_one_sided": p_rank_one,
        "shapiro_p": shapiro_p,
    }


def wilcoxon_holm_pairwise(
    scores_by_method: dict[str, np.ndarray],
    reference_method: str,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Run two-sided Wilcoxon signed-rank tests vs reference_method with Holm adjustment."""
    if reference_method not in scores_by_method:
        raise KeyError(f"reference_method {reference_method!r} not in scores_by_method.")
    ref_arr = np.asarray(scores_by_method[reference_method], dtype=np.float64).reshape(-1)
    others = [name for name in scores_by_method if name != reference_method]
    if not others:
        return []

    rows: list[dict[str, Any]] = []
    raw_pvals: list[float] = []

    for method in others:
        other_arr = np.asarray(scores_by_method[method], dtype=np.float64).reshape(-1)
        if other_arr.shape != ref_arr.shape:
            raise ValueError(
                f"Method {method!r} length {other_arr.shape[0]} != "
                f"reference {reference_method!r} length {ref_arr.shape[0]}."
            )
        valid = np.isfinite(ref_arr) & np.isfinite(other_arr)
        ref_v = ref_arr[valid]
        other_v = other_arr[valid]
        n_valid = int(ref_v.size)

        if n_valid == 0:
            rows.append(
                {
                    "method": method,
                    "reference_method": reference_method,
                    "n_valid": 0,
                    "statistic": float("nan"),
                    "p_value": 1.0,
                    "wins": 0,
                    "ties": 0,
                    "losses": 0,
                    "median_diff": float("nan"),
                }
            )
            raw_pvals.append(1.0)
            continue

        diff = ref_v - other_v
        ties_mask = np.abs(diff) <= 1e-12
        wins = int(np.sum(diff > 1e-12))
        ties = int(np.sum(ties_mask))
        losses = int(np.sum(diff < -1e-12))
        median_diff = float(np.median(diff))

        if np.all(ties_mask):
            stat, p_val = 0.0, 1.0
        else:
            res = stats.wilcoxon(ref_v, other_v, zero_method="wilcox", alternative="two-sided")
            stat = float(res.statistic)
            p_val = float(res.pvalue)

        rows.append(
            {
                "method": method,
                "reference_method": reference_method,
                "n_valid": n_valid,
                "statistic": stat,
                "p_value": p_val,
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "median_diff": median_diff,
            }
        )
        raw_pvals.append(p_val)

    rejected, p_adj = holm_step_down(raw_pvals, alpha=alpha)
    for idx, row in enumerate(rows):
        row["p_adjusted"] = float(p_adj[idx])
        row["rejected"] = bool(rejected[idx])
    return rows


def iman_davenport_nemenyi(
    score_matrix_mk: np.ndarray,
    method_names: Sequence[str],
    higher_is_better: bool = True,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute Friedman chi2, Iman-Davenport F_F, and Nemenyi Critical Difference."""
    alpha_f = float(alpha)
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")

    scores = np.asarray(score_matrix_mk, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError(f"score_matrix_mk must be 2D (M, k), got {scores.shape}.")
    m_datasets, k_methods = int(scores.shape[0]), int(scores.shape[1])
    if m_datasets < 2 or k_methods < 2:
        raise ValueError(f"Require M >= 2 and k >= 2, got M={m_datasets}, k={k_methods}.")
    if len(method_names) != k_methods:
        raise ValueError(
            f"len(method_names) ({len(method_names)}) != k ({k_methods})."
        )
    if not np.isfinite(scores).all():
        raise ValueError("score_matrix_mk must contain finite values.")

    rank_input = -scores if higher_is_better else scores
    ranks = np.vstack([stats.rankdata(row, method="average") for row in rank_input])
    avg_ranks = np.mean(ranks, axis=0)

    chi2_f = (12.0 * m_datasets / (k_methods * (k_methods + 1.0))) * (
        float(np.sum(avg_ranks * avg_ranks)) - (k_methods * (k_methods + 1.0) ** 2) / 4.0
    )
    chi2_f = max(0.0, float(chi2_f))

    denom = m_datasets * (k_methods - 1.0) - chi2_f
    if chi2_f == 0.0:
        f_stat, p_value = 0.0, 1.0
    elif denom <= 1e-12:
        f_stat, p_value = float("inf"), 0.0
    else:
        f_stat = ((m_datasets - 1.0) * chi2_f) / denom
        df1 = k_methods - 1
        df2 = (k_methods - 1) * (m_datasets - 1)
        p_value = float(stats.f.sf(f_stat, df1, df2))

    q_alpha = float(stats.studentized_range.ppf(1.0 - alpha_f, k_methods, np.inf)) / np.sqrt(2.0)
    cd = float(q_alpha * np.sqrt((k_methods * (k_methods + 1.0)) / (6.0 * m_datasets)))

    return {
        "method_names": [str(name) for name in method_names],
        "average_ranks": {str(name): float(r) for name, r in zip(method_names, avg_ranks)},
        "avg_ranks_array": avg_ranks,
        "ranks": ranks,
        "friedman_chi2": float(chi2_f),
        "iman_davenport_f": float(f_stat),
        "p_value": float(p_value),
        "critical_difference": cd,
        "alpha": alpha_f,
        "n_datasets": m_datasets,
        "n_methods": k_methods,
        "significant": bool(p_value < alpha_f),
    }
