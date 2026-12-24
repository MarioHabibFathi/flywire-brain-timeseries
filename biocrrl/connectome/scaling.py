"""Weight normalisation, overflow-safe spectral scaling, and CPU ESP checks."""

from __future__ import annotations

from typing import Literal

import numpy as np
import scipy.sparse
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, eigs, svds


def apply_weight_normalisation(
    w_raw_csr: scipy.sparse.csr_matrix,
    weight_norm: Literal["none", "in_strength"] = "none",
) -> scipy.sparse.csr_matrix:
    """Normalise raw CSR weights in float64 ('none' or zero-guarded 'in_strength')."""
    w = w_raw_csr.astype(np.float64, copy=True)
    if weight_norm == "none":
        return w
    if weight_norm != "in_strength":
        raise ValueError(f"Unsupported weight_norm mode: {weight_norm!r}")

    if w.shape[0] == 0 or w.nnz == 0:
        return w

    row_abs_sum = np.asarray(np.abs(w).sum(axis=1)).ravel()
    inv_row = np.zeros_like(row_abs_sum, dtype=np.float64)
    nonzero_mask = row_abs_sum > 0.0
    inv_row[nonzero_mask] = 1.0 / row_abs_sum[nonzero_mask]
    w.data *= np.repeat(inv_row, np.diff(w.indptr))
    return w


def step_normalised_power_iteration(
    w_csr_f64: scipy.sparse.csr_matrix,
    n_steps: int = 200,
    tail: int = 50,
    seed: int = 42,
) -> float:
    """Overflow-safe float64 step-normalised power iteration for spectral radius."""
    n = w_csr_f64.shape[0]
    if n == 0 or w_csr_f64.nnz == 0:
        return 0.0

    w_f64 = w_csr_f64.astype(np.float64, copy=False)
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n).astype(np.float64)
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-30:
        return 0.0
    v /= v_norm

    gs: list[float] = []
    for _ in range(max(1, n_steps)):
        w_v = w_f64 @ v
        g_t = float(np.linalg.norm(w_v))
        if not np.isfinite(g_t) or g_t < 1e-30:
            return 0.0
        gs.append(g_t)
        v = w_v / (g_t + 1e-30)

    tail_arr = np.asarray(gs[-max(1, tail) :], dtype=np.float64)
    return float(np.exp(np.mean(np.log(np.maximum(tail_arr, 1e-30)))))


def compute_spectral_radius_safe(
    w_csr_f64: scipy.sparse.csr_matrix,
    seed: int = 42,
) -> tuple[float, float, str]:
    """Compute (rho, eigenpair_residual, method) using dense/ARPACK/power-iteration."""
    w_f64 = w_csr_f64.astype(np.float64, copy=False)
    n = w_f64.shape[0]
    if n == 0 or w_f64.nnz == 0:
        return (0.0, 0.0, "empty")

    if n <= 64:
        eigvals = np.linalg.eigvals(w_f64.toarray())
        rho = float(np.max(np.abs(eigvals)))
        return (rho, 0.0, "dense_eig")

    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(n).astype(np.float64)
    try:
        vals, vecs = eigs(
            w_f64,
            k=min(6, n - 2),
            ncv=min(n, 40),
            which="LM",
            tol=1e-4,
            maxiter=1000,
            v0=v0,
        )
        j = int(np.argmax(np.abs(vals)))
        lam = vals[j]
        vec = vecs[:, j]
        rho = float(np.abs(lam))
        if rho < 1e-12:
            return (0.0, 0.0, "arpack_zero")
        resid = float(
            np.linalg.norm(w_f64 @ vec - lam * vec)
            / (rho * np.linalg.norm(vec) + 1e-15)
        )
        if np.isfinite(rho) and np.isfinite(resid) and resid < 1e-3:
            return (rho, resid, "arpack_eigs")
    except (ArpackNoConvergence, ArpackError, ValueError, RuntimeError):
        pass

    rho_pi = step_normalised_power_iteration(w_f64, seed=seed)
    return (rho_pi, 0.0, "power_iter_fallback")


def _compute_largest_singular_value(w_f64: scipy.sparse.csr_matrix, seed: int) -> float:
    n = w_f64.shape[0]
    if n == 0 or w_f64.nnz == 0:
        return 0.0
    if n <= 64:
        return float(np.linalg.svd(w_f64.toarray(), compute_uv=False)[0])
    try:
        s_vals = svds(w_f64, k=1, return_singular_vectors=False, tol=1e-4)
        return float(np.max(s_vals))
    except (ArpackNoConvergence, ArpackError, ValueError, RuntimeError):
        gram_csr = (w_f64.T @ w_f64).tocsr()
        return float(np.sqrt(step_normalised_power_iteration(gram_csr, seed=seed)))


def scale_connectome_weights(
    w_raw_csr: scipy.sparse.csr_matrix,
    weight_norm: Literal["none", "in_strength"] = "none",
    rho_target: float = 1.0,
    seed: int = 42,
) -> tuple[scipy.sparse.csr_matrix, float, float, float]:
    """Normalise and spectrally scale CSR weights; fall back to sigma_max for DAGs."""
    w_norm = apply_weight_normalisation(w_raw_csr, weight_norm)
    rho_raw, resid, _ = compute_spectral_radius_safe(w_norm, seed=seed)

    if rho_raw >= 1e-8:
        denom = rho_raw
    else:
        denom = _compute_largest_singular_value(w_norm, seed=seed)

    if denom > 1e-12:
        w_scaled = (w_norm * (float(rho_target) / denom)).tocsr()
        rho_scaled = float(rho_target)
    else:
        w_scaled = w_norm.tocsr(copy=True)
        rho_scaled = 0.0

    w_scaled.sort_indices()
    return (w_scaled, float(rho_raw), float(rho_scaled), float(resid))


def quick_esp_check_cpu(
    w_scaled_csr: scipy.sparse.csr_matrix,
    alpha: float = 0.2,
    n_steps: int = 500,
    seed: int = 42,
) -> tuple[float, bool]:
    """Fast deterministic noiseless CPU Echo-State Property check in float32."""
    n = w_scaled_csr.shape[0]
    if n == 0:
        return (0.0, True)

    w_f32 = w_scaled_csr.astype(np.float32, copy=False)
    rng = np.random.default_rng(seed)

    x0 = rng.standard_normal(n).astype(np.float32)
    x0 /= np.float32(np.linalg.norm(x0) + 1e-12)
    x1 = rng.standard_normal(n).astype(np.float32)
    x1 /= np.float32(np.linalg.norm(x1) + 1e-12)
    x_pair = np.ascontiguousarray(np.column_stack([x0, x1]), dtype=np.float32)

    w_in = (0.1 * rng.standard_normal(n)).astype(np.float32)
    u_seq = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=n_steps).astype(np.float32)
    one_minus_a = np.float32(1.0 - alpha)
    a_f32 = np.float32(alpha)

    for t in range(n_steps):
        pre = w_f32 @ x_pair + (w_in * u_seq[t])[:, None]
        x_pair = one_minus_a * x_pair + a_f32 * np.tanh(pre)

    delta_esp = float(
        np.linalg.norm(x_pair[:, 0] - x_pair[:, 1])
        / (np.linalg.norm(x_pair[:, 0]) + 1e-12)
    )
    passed = bool(np.isfinite(delta_esp) and delta_esp < 1e-3)
    return (delta_esp, passed)
