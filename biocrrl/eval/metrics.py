"""Classification, early-exit Pareto, forecasting, and dynamical-system evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute headline accuracy, balanced accuracy, and macro-F1."""
    y_t = np.asarray(y_true).reshape(-1)
    y_p = np.asarray(y_pred).reshape(-1)
    if y_t.size == 0 or y_t.shape[0] != y_p.shape[0]:
        raise ValueError(
            f"y_true and y_pred must be non-empty with equal length, "
            f"got {y_t.shape} and {y_p.shape}."
        )
    return {
        "accuracy": float(accuracy_score(y_t, y_p)),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_p)),
        "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
    }


def tau_to_full_earliness(
    tau: np.ndarray,
    lengths: np.ndarray,
    washouts: np.ndarray,
) -> np.ndarray:
    """Convert post-washout progress tau in [0, 1] into full-sequence earliness in (0, 1]."""
    tau_arr, len_arr, wash_arr = np.broadcast_arrays(
        np.asarray(tau, dtype=np.float64),
        np.asarray(lengths, dtype=np.float64),
        np.asarray(washouts, dtype=np.float64),
    )
    if tau_arr.size == 0:
        return np.empty(tau_arr.shape, dtype=np.float64)
    if not (np.isfinite(tau_arr).all() and np.isfinite(len_arr).all() and np.isfinite(wash_arr).all()):
        raise ValueError("tau, lengths, and washouts must be finite.")
    if np.any(len_arr < 1.0):
        raise ValueError("All sequence lengths must be >= 1.")
    if np.any(wash_arr < 0.0):
        raise ValueError("All washouts must be >= 0.")
    t_eff = len_arr - wash_arr
    if np.any(t_eff < 1.0):
        raise ValueError("Effective length (lengths - washouts) must be >= 1.")
    if np.any(tau_arr < -1e-9) or np.any(tau_arr > 1.0 + 1e-9):
        raise ValueError("tau values must lie in [0, 1].")

    tau_clipped = np.clip(tau_arr, 0.0, 1.0)
    t_stop = wash_arr + 1.0 + tau_clipped * np.maximum(0.0, t_eff - 1.0)
    return np.asarray(t_stop / len_arr, dtype=np.float64)


def compute_earliness_harmonic_mean(
    accuracy: float,
    mean_earliness_full: float,
) -> float:
    """Compute harmonic mean of accuracy and (1 - mean_earliness_full) (v14.3 §8.3)."""
    acc = float(accuracy)
    e = float(mean_earliness_full)
    if not (np.isfinite(acc) and np.isfinite(e)):
        raise ValueError("accuracy and mean_earliness_full must be finite.")
    return float(2.0 * acc * (1.0 - e) / (acc + (1.0 - e) + 1e-12))


def compute_canonical_auc_pareto(
    earliness_points: Sequence[float] | np.ndarray,
    accuracy_points: Sequence[float] | np.ndarray,
    class_prior_baseline: float,
    rule: Literal["trapezoid", "step"] = "trapezoid",
) -> float:
    """Integrate the endpoint-anchored monotone upper Pareto envelope over earliness [0, 1].

    `trapezoid` joins the swept points with straight lines; `step` holds each accuracy until the
    next point, as in v14.3 §8.3. Compare only values computed with the same rule.
    """
    if rule not in ("trapezoid", "step"):
        raise ValueError(f"rule must be 'trapezoid' or 'step', got {rule!r}.")
    a0 = float(class_prior_baseline)
    if not np.isfinite(a0) or a0 < 0.0 or a0 > 1.0:
        raise ValueError(f"class_prior_baseline must lie in [0, 1], got {class_prior_baseline}.")

    e_arr = np.asarray(earliness_points, dtype=np.float64).reshape(-1)
    a_arr = np.asarray(accuracy_points, dtype=np.float64).reshape(-1)
    if e_arr.shape != a_arr.shape:
        raise ValueError(
            f"earliness_points and accuracy_points must have equal length, "
            f"got {e_arr.shape} and {a_arr.shape}."
        )
    if e_arr.size == 0:
        return a0
    if not (np.isfinite(e_arr).all() and np.isfinite(a_arr).all()):
        raise ValueError("earliness_points and accuracy_points must be finite.")
    if np.any(e_arr < 0.0) or np.any(e_arr > 1.0):
        raise ValueError("earliness_points must lie in [0, 1].")
    if np.any(a_arr < 0.0) or np.any(a_arr > 1.0):
        raise ValueError("accuracy_points must lie in [0, 1].")

    order = np.argsort(e_arr, kind="mergesort")
    e_sorted = e_arr[order]
    a_sorted = a_arr[order]

    running_max = np.maximum.accumulate(np.maximum(a_sorted, a0))
    edges = np.concatenate(([0.0], e_sorted, [1.0]))
    heights = np.concatenate(([a0], running_max, [running_max[-1]]))
    held = heights[:-1] if rule == "step" else 0.5 * (heights[:-1] + heights[1:])
    return float(np.sum(np.diff(edges) * held))


def compute_mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    seasonality: int = 1,
) -> float | None:
    """Compute Mean Absolute Scaled Error, or None if seasonal naive denominator is zero."""
    seas = int(seasonality)
    if seas < 1:
        raise ValueError(f"seasonality must be >= 1, got {seasonality}.")

    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.size == 0 or y_t.shape != y_p.shape:
        raise ValueError(
            f"y_true and y_pred must be non-empty with matching shapes, "
            f"got {y_t.shape} and {y_p.shape}."
        )

    y_tr = np.asarray(y_train, dtype=np.float64)
    if y_tr.ndim == 1:
        if y_tr.size <= seas:
            return None
        diffs = np.abs(y_tr[seas:] - y_tr[:-seas])
    else:
        if y_tr.size <= seas or y_tr.shape[-1] <= seas:
            return None
        diffs = np.abs(y_tr[..., seas:] - y_tr[..., :-seas])

    denom = float(np.mean(diffs))
    if not np.isfinite(denom) or denom < 1e-12:
        return None
    mae = float(np.mean(np.abs(y_t - y_p)))
    return float(mae / denom)


def compute_smape(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Compute symmetric Mean Absolute Percentage Error in [0, 200]."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.size == 0 or y_t.shape != y_p.shape:
        raise ValueError(
            f"y_true and y_pred must be non-empty with matching shapes, "
            f"got {y_t.shape} and {y_p.shape}."
        )
    denom = np.abs(y_t) + np.abs(y_p) + float(eps)
    return float(200.0 * np.mean(np.abs(y_t - y_p) / denom))


def compute_nrmse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma_train: float,
    eps: float = 1e-8,
) -> float:
    """Compute Root Mean Squared Error normalised by training standard deviation."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.size == 0 or y_t.shape != y_p.shape:
        raise ValueError(
            f"y_true and y_pred must be non-empty with matching shapes, "
            f"got {y_t.shape} and {y_p.shape}."
        )
    sigma = float(sigma_train)
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError(f"sigma_train must be finite and >= 0, got {sigma_train}.")
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    return float(rmse / (sigma + float(eps)))


def compute_valid_prediction_time(
    u_true_dt: np.ndarray,
    u_pred_dt: np.ndarray,
    u_train_dt: np.ndarray,
    dt_sample: float,
    lyapunov_max: float,
    threshold: float = 0.4,
) -> float:
    """Compute Valid Prediction Time in Lyapunov time units (v14.3 §8.3)."""
    u_true = np.asarray(u_true_dt, dtype=np.float64)
    u_pred = np.asarray(u_pred_dt, dtype=np.float64)
    u_train = np.asarray(u_train_dt, dtype=np.float64)

    if u_true.ndim == 1:
        u_true = u_true.reshape(1, -1)
    if u_pred.ndim == 1:
        u_pred = u_pred.reshape(1, -1)
    if u_train.ndim == 1:
        u_train = u_train.reshape(1, -1)

    if u_true.ndim != 2 or u_pred.ndim != 2 or u_train.ndim != 2:
        raise ValueError("u_true_dt, u_pred_dt, and u_train_dt must be 1D or 2D.")
    if u_true.shape != u_pred.shape:
        raise ValueError(f"u_true_dt shape {u_true.shape} != u_pred_dt shape {u_pred.shape}.")
    if u_true.shape[0] != u_train.shape[0]:
        raise ValueError(
            f"Channel mismatch: u_true_dt has {u_true.shape[0]}, "
            f"u_train_dt has {u_train.shape[0]}."
        )
    if u_true.shape[1] < 1 or u_train.shape[1] < 1:
        raise ValueError("Horizon H and u_train_dt length T_train must both be >= 1.")
    if float(dt_sample) <= 0.0 or float(lyapunov_max) < 0.0 or float(threshold) <= 0.0:
        raise ValueError("dt_sample and threshold must be > 0, lyapunov_max >= 0.")

    u_mean = np.mean(u_train, axis=1, keepdims=True)
    centered = u_train - u_mean
    d_norm = float(np.sqrt(np.mean(np.sum(centered * centered, axis=0)))) + 1e-12

    e_h = np.linalg.norm(u_true - u_pred, axis=0) / d_norm
    exceed = np.flatnonzero(e_h > float(threshold))
    t_first = int(exceed[0]) + 1 if exceed.size > 0 else int(u_true.shape[1])
    return float(t_first * float(dt_sample) * float(lyapunov_max))


def compute_horizon_efficiency_ratio(
    mean_h_eff: float,
    h_max: float,
    mean_nrmse: float,
) -> float:
    """Compute Horizon Efficiency Ratio (HER) combining observation rate and NRMSE."""
    return float((float(mean_h_eff) / max(float(h_max), 1e-12)) / (float(mean_nrmse) + 1e-6))
