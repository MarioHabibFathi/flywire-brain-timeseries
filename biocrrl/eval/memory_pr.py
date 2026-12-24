"""RQ1 Memory Capacity (MC_proj, MC_full) and Participation Ratio (PR_gram, PR_split)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any, Literal

import numpy as np
import torch

from biocrrl.readouts.dual_ridge import ColumnChunkedDualRidge
from biocrrl.readouts.primal_ridge import StreamingPrimalRidge
from biocrrl.readouts.projection import ProjectionFactory, ProjectionOperator
from biocrrl.reservoir.stepper import ReservoirStepper


def _lag_r2_scores(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute per-lag squared correlation with ddof=0 in float64."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    yc = yt - np.mean(yt, axis=0, keepdims=True)
    ypc = yp - np.mean(yp, axis=0, keepdims=True)
    cov = np.mean(yc * ypc, axis=0)
    var_t = np.mean(yc * yc, axis=0)
    var_p = np.mean(ypc * ypc, axis=0)
    r2 = (cov * cov) / (var_t * var_p + 1e-15)
    return np.clip(r2, 0.0, 1.0)


def _build_lag_targets(
    u_1d: np.ndarray,
    start_idx: int,
    n_steps: int,
    k_max: int,
) -> np.ndarray:
    """Construct (n_steps, k_max) delayed target matrix for lags k = 1..k_max."""
    y_mat = np.empty((n_steps, k_max), dtype=np.float64)
    end_idx = start_idx + n_steps
    for k in range(1, k_max + 1):
        y_mat[:, k - 1] = u_1d[start_idx - k : end_idx - k]
    return y_mat


def _blocked_cv_best_lambda(
    x_train: np.ndarray,
    y_train: np.ndarray,
    lambda_grid: Sequence[float],
    fit_predict_fn: Any,
    n_folds: int = 5,
) -> float:
    """Select best lambda0 via n_folds chronological blocked CV."""
    n_rows = int(x_train.shape[0])
    folds = np.array_split(np.arange(n_rows, dtype=np.int64), n_folds)
    lam_list = [float(lam) for lam in lambda_grid]
    mean_scores = np.empty(len(lam_list), dtype=np.float64)

    for idx, lam in enumerate(lam_list):
        fold_mcs: list[float] = []
        for f in range(n_folds):
            val_idx = folds[f]
            tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f])
            y_val_hat = fit_predict_fn(lam, x_train[tr_idx], y_train[tr_idx], x_train[val_idx])
            fold_mcs.append(float(np.sum(_lag_r2_scores(y_train[val_idx], y_val_hat))))
        mean_scores[idx] = float(np.mean(fold_mcs))

    return lam_list[int(np.argmax(mean_scores))]


def _compute_participation_ratios(
    x_test: np.ndarray,
    chunk_cols: int,
) -> tuple[float, float]:
    """Compute Gram plug-in PR and split-half bias-corrected PR_split in float64."""
    t_test, n_neurons = int(x_test.shape[0]), int(x_test.shape[1])

    k_test = np.zeros((t_test, t_test), dtype=np.float64)
    for c0 in range(0, n_neurons, chunk_cols):
        c1 = min(c0 + chunk_cols, n_neurons)
        xc = np.asarray(x_test[:, c0:c1], dtype=np.float64)
        xc_c = xc - np.mean(xc, axis=0, keepdims=True)
        k_test += xc_c @ xc_c.T
    pr_gram = float((np.trace(k_test) ** 2) / (np.sum(k_test * k_test) + 1e-30))

    gap = min(100, max(1, t_test // 5))
    half = (t_test - gap) // 2
    a_half = x_test[:half]
    b_half = x_test[t_test - half :]

    tr_aa = 0.0
    tr_bb = 0.0
    k_ab = np.zeros((half, half), dtype=np.float64)
    for c0 in range(0, n_neurons, chunk_cols):
        c1 = min(c0 + chunk_cols, n_neurons)
        ac = np.asarray(a_half[:, c0:c1], dtype=np.float64)
        ac_c = ac - np.mean(ac, axis=0, keepdims=True)
        bc = np.asarray(b_half[:, c0:c1], dtype=np.float64)
        bc_c = bc - np.mean(bc, axis=0, keepdims=True)
        tr_aa += float(np.sum(ac_c * ac_c))
        tr_bb += float(np.sum(bc_c * bc_c))
        k_ab += ac_c @ bc_c.T
    pr_split = float((tr_aa * tr_bb) / (np.sum(k_ab * k_ab) + 1e-30))
    return pr_gram, pr_split


def evaluate_rq1_memory_and_pr(
    stepper: ReservoirStepper,
    projector: ProjectionOperator | None = None,
    input_dist: Literal["gaussian", "uniform"] = "gaussian",
    total_steps: int = 5_000,
    washout_steps: int = 500,
    train_steps: int = 3_000,
    k_max: int = 100,
    lambda_grid: Sequence[float] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    seed: int = 42,
    compute_mc_full: bool = True,
    chunk_cols: int = 2048,
) -> dict[str, Any]:
    """Evaluate RQ1 projected/full Memory Capacity and Gram/split-half Participation Ratios."""
    if not (washout_steps >= k_max >= 1):
        raise ValueError(
            f"Require washout_steps >= k_max >= 1, got washout={washout_steps}, k_max={k_max}."
        )
    if total_steps <= washout_steps + train_steps + 10:
        raise ValueError(
            f"Require total_steps > washout_steps + train_steps + 10, "
            f"got total={total_steps}, washout={washout_steps}, train={train_steps}."
        )
    if input_dist not in ("gaussian", "uniform"):
        raise ValueError(f"Unsupported input_dist {input_dist!r}.")
    if int(chunk_cols) < 1:
        raise ValueError(f"chunk_cols must be >= 1, got {chunk_cols}.")
    if not lambda_grid:
        raise ValueError("lambda_grid must be non-empty.")

    n_channels = int(stepper.encoder.spec.n_channels)
    n_neurons = int(stepper.circuit.n_neurons)
    rng = np.random.default_rng(int(seed))
    if input_dist == "gaussian":
        u_dt = rng.standard_normal((n_channels, total_steps)).astype(np.float64)
    else:
        bound = math.sqrt(3.0)
        u_dt = rng.uniform(-bound, bound, size=(n_channels, total_steps)).astype(np.float64)

    u_1d = np.ascontiguousarray(u_dt[0], dtype=np.float64)
    u_dt_f32 = np.ascontiguousarray(u_dt, dtype=np.float32)

    proj = (
        projector
        if projector is not None
        else ProjectionFactory.create(n_neurons, d_proj=512, k_proj=4, seed=int(seed))
    )
    t_post = total_steps - washout_steps
    z_post = np.empty((t_post, int(proj.d_proj)), dtype=np.float64)
    x_post = np.empty((t_post, n_neurons), dtype=np.float32)

    state = stepper.init_state(1)
    ctx = torch.no_grad() if stepper.backend.name == "pytorch" else nullcontext()
    with ctx:
        for t in range(total_steps):
            u_col = np.ascontiguousarray(u_dt_f32[:, t : t + 1], dtype=np.float32)
            stepper.step_frame(state, u_col, k_sub=1, sigma_noise=0.0)
            if t >= washout_steps:
                row = t - washout_steps
                z_t = proj.project_with_backend(state.x, stepper.backend)
                z_post[row] = stepper.backend.to_numpy(z_t)[:, 0].astype(np.float64, copy=False)
                x_post[row] = stepper.backend.to_numpy(state.x)[:, 0].astype(np.float32, copy=False)

    z_train, z_test = z_post[:train_steps], z_post[train_steps:]
    x_train, x_test = x_post[:train_steps], x_post[train_steps:]
    test_steps = t_post - train_steps

    y_train = _build_lag_targets(u_1d, washout_steps, train_steps, k_max)
    y_test = _build_lag_targets(u_1d, washout_steps + train_steps, test_steps, k_max)

    def _fit_pred_primal(lam: float, x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray) -> np.ndarray:
        return StreamingPrimalRidge(lambda0=lam).fit(x_tr, y_tr).predict_raw(x_val)

    best_lam = _blocked_cv_best_lambda(z_train, y_train, lambda_grid, _fit_pred_primal)
    proj_ridge = StreamingPrimalRidge(lambda0=best_lam).fit(z_train, y_train)
    r2_proj = _lag_r2_scores(y_test, proj_ridge.predict_raw(z_test))
    mc_proj = float(np.sum(r2_proj))

    mc_full: float | None = None
    if compute_mc_full:
        c_cols = int(chunk_cols)

        def _fit_pred_dual(lam: float, x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray) -> np.ndarray:
            return ColumnChunkedDualRidge(lambda0=lam, chunk_cols=c_cols).fit(x_tr, y_tr).predict_raw(x_val)

        best_lam_full = _blocked_cv_best_lambda(x_train, y_train, lambda_grid, _fit_pred_dual)
        full_ridge = ColumnChunkedDualRidge(lambda0=best_lam_full, chunk_cols=c_cols).fit(x_train, y_train)
        r2_full = _lag_r2_scores(y_test, full_ridge.predict_raw(x_test))
        mc_full = float(np.sum(r2_full))

    pr_gram, pr_split = _compute_participation_ratios(x_test, int(chunk_cols))
    return {
        "mc_proj": mc_proj,
        "mc_proj_by_lag": r2_proj,
        "mc_full": mc_full,
        "pr_gram": pr_gram,
        "pr_split": pr_split,
        "best_lambda0_proj": best_lam,
    }
