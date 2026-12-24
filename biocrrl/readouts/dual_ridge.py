"""Column-chunked dual and primal ridge readout solver (v14.3 §6.2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.linalg
import torch

from biocrrl.core.assertions import assert_fp64_psd, assert_readout_orientation
from biocrrl.core.exceptions import BioCRRLError

_PRIMAL_ROW_BATCH = 2048


def _as_host_array_no_cast(arr: Any) -> np.ndarray:
    """Convert tensor to host NumPy view without upcasting its dtype."""
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    if hasattr(arr, "numpy") and not isinstance(arr, np.ndarray):
        return np.asarray(arr.numpy())
    return np.asarray(arr)


def _solve_spd_system(mat: np.ndarray, rhs: np.ndarray, lam: float) -> np.ndarray:
    """Solve (mat + lam * I) X = rhs in float64 via Cholesky with eigh fallback."""
    n = mat.shape[0]
    reg_mat = np.array(mat, dtype=np.float64, copy=True)
    idx = np.arange(n)
    reg_mat[idx, idx] += lam
    try:
        c_fac = scipy.linalg.cho_factor(reg_mat, lower=True, check_finite=False)
        return scipy.linalg.cho_solve(c_fac, rhs, check_finite=False)
    except (scipy.linalg.LinAlgError, ValueError):
        sym = 0.5 * (mat + mat.T)
        evals, evecs = np.linalg.eigh(sym)
        inv_evals = 1.0 / np.maximum(evals + lam, 1e-12)
        return evecs @ (inv_evals[:, None] * (evecs.T @ rhs))


def compute_balanced_omega_weights(y_labels: np.ndarray) -> np.ndarray:
    """Compute class-balanced sample weights w_i = M / (C * count(c_i)) in float64."""
    y_arr = _as_host_array_no_cast(y_labels).reshape(-1)
    m = int(y_arr.size)
    if m == 0:
        raise ValueError("y_labels must be non-empty.")
    _, inverse, counts = np.unique(y_arr, return_inverse=True, return_counts=True)
    n_classes = int(counts.size)
    denom = float(n_classes) * counts[inverse].astype(np.float64)
    return (float(m) / denom).astype(np.float64)


class ColumnChunkedDualRidge:
    """Cancellation-free column-chunked float64 dual/primal ridge ReadoutSolver."""

    def __init__(
        self,
        lambda0: float = 1e-4,
        chunk_cols: int = 2048,
        temperature: float = 1.0,
        force_dual: bool = False,
    ) -> None:
        if float(lambda0) < 0.0:
            raise ValueError(f"lambda0 must be non-negative, got {lambda0}.")
        if int(chunk_cols) < 1:
            raise ValueError(f"chunk_cols must be >= 1, got {chunk_cols}.")
        if float(temperature) <= 0.0 or not np.isfinite(float(temperature)):
            raise ValueError(f"temperature must be finite and positive, got {temperature}.")

        self.lambda0 = float(lambda0)
        self.chunk_cols = int(chunk_cols)
        self.temperature = float(temperature)
        self.force_dual = bool(force_dual)

        self._weights: np.ndarray | None = None
        self._bias: np.ndarray | None = None
        self.effective_lambda_: float = 0.0
        self.gram_matrix_: np.ndarray | None = None

    @property
    def weights(self) -> np.ndarray:
        """Return readout weight matrix of shape (D_out, D_feat)."""
        if self._weights is None:
            raise BioCRRLError("ColumnChunkedDualRidge must be fitted before accessing weights.")
        return self._weights

    @property
    def bias(self) -> np.ndarray:
        """Return readout bias vector of shape (D_out,)."""
        if self._bias is None:
            raise BioCRRLError("ColumnChunkedDualRidge must be fitted before accessing bias.")
        return self._bias

    def set_temperature(self, beta: float) -> None:
        """Set logit temperature scaling factor beta > 0."""
        val = float(beta)
        if val <= 0.0 or not np.isfinite(val):
            raise ValueError(f"temperature beta must be finite and positive, got {beta}.")
        self.temperature = val

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> ColumnChunkedDualRidge:
        """Fit weighted centered ridge readout using automatic primal or chunked dual solve."""
        X_ref = _as_host_array_no_cast(X) if not hasattr(X, "shape") or isinstance(X, torch.Tensor) else X
        if getattr(X_ref, "ndim", 0) != 2:
            raise BioCRRLError(f"X must be 2D (M, D_h), got ndim={getattr(X_ref, 'ndim', None)}.")
        m, d_h = int(X_ref.shape[0]), int(X_ref.shape[1])
        if m < 1 or d_h < 1:
            raise ValueError(f"X must be non-empty, got shape ({m}, {d_h}).")

        Y_arr = _as_host_array_no_cast(Y)
        if Y_arr.ndim == 1:
            Y_arr = Y_arr[:, None]
        if Y_arr.ndim != 2 or int(Y_arr.shape[0]) != m:
            raise BioCRRLError(
                f"Y must have shape ({m}, D_out), got {Y_arr.shape}."
            )
        d_out = int(Y_arr.shape[1])
        Y_f64 = np.asarray(Y_arr, dtype=np.float64)

        if sample_weights is None:
            w = np.ones(m, dtype=np.float64)
        else:
            w_raw = np.asarray(_as_host_array_no_cast(sample_weights), dtype=np.float64).reshape(-1)
            if w_raw.shape != (m,):
                raise BioCRRLError(f"sample_weights must have length {m}, got {w_raw.shape}.")
            if not bool(np.isfinite(w_raw).all()) or bool(np.any(w_raw < 0.0)):
                raise ValueError("sample_weights must be finite and non-negative.")
            w_sum = float(np.sum(w_raw))
            if w_sum <= 0.0:
                raise ValueError("sample_weights must have positive sum.")
            w = w_raw * (float(m) / w_sum)
        sqrt_w = np.sqrt(w)

        mu_y = (Y_f64.T @ w) / float(m)
        y_hat = (Y_f64 - mu_y[None, :]) * sqrt_w[:, None]
        rank_denom = float(min(m, d_h))

        if m > d_h and not self.force_dual:
            mu_x = np.zeros(d_h, dtype=np.float64)
            for r_start in range(0, m, _PRIMAL_ROW_BATCH):
                r_end = min(r_start + _PRIMAL_ROW_BATCH, m)
                x_b = np.asarray(X_ref[r_start:r_end], dtype=np.float64)
                mu_x += x_b.T @ w[r_start:r_end]
            mu_x /= float(m)

            c_xx = np.zeros((d_h, d_h), dtype=np.float64)
            c_xy = np.zeros((d_h, d_out), dtype=np.float64)
            for r_start in range(0, m, _PRIMAL_ROW_BATCH):
                r_end = min(r_start + _PRIMAL_ROW_BATCH, m)
                x_b = np.asarray(X_ref[r_start:r_end], dtype=np.float64)
                x_hat_b = (x_b - mu_x[None, :]) * sqrt_w[r_start:r_end, None]
                c_xx += x_hat_b.T @ x_hat_b
                c_xy += x_hat_b.T @ y_hat[r_start:r_end]
            c_xx = 0.5 * (c_xx + c_xx.T)

            lam = max(self.lambda0 * float(np.trace(c_xx)) / rank_denom, 1e-15)
            w_t = _solve_spd_system(c_xx, c_xy, lam)
            w_out = np.ascontiguousarray(w_t.T, dtype=np.float64)
            b_out = mu_y - w_out @ mu_x
            self.gram_matrix_ = None
            self.effective_lambda_ = lam
        else:
            k_hat = np.zeros((m, m), dtype=np.float64)
            mu_x = np.zeros(d_h, dtype=np.float64)
            for c_start in range(0, d_h, self.chunk_cols):
                c_end = min(c_start + self.chunk_cols, d_h)
                x_c = np.asarray(X_ref[:, c_start:c_end], dtype=np.float64)
                mu_x_c = (x_c.T @ w) / float(m)
                mu_x[c_start:c_end] = mu_x_c
                x_hat_c = (x_c - mu_x_c[None, :]) * sqrt_w[:, None]
                k_hat += x_hat_c @ x_hat_c.T
            k_hat = 0.5 * (k_hat + k_hat.T)
            assert_fp64_psd(k_hat, tol=-1e-6, name="K_tilde")

            lam = max(self.lambda0 * float(np.trace(k_hat)) / rank_denom, 1e-15)
            a_hat = _solve_spd_system(k_hat, y_hat, lam)
            a_weighted = a_hat * sqrt_w[:, None]

            w_out = np.empty((d_out, d_h), dtype=np.float64)
            for c_start in range(0, d_h, self.chunk_cols):
                c_end = min(c_start + self.chunk_cols, d_h)
                x_c = np.asarray(X_ref[:, c_start:c_end], dtype=np.float64)
                w_out[:, c_start:c_end] = a_weighted.T @ (
                    x_c - mu_x[c_start:c_end][None, :]
                )
            b_out = mu_y - w_out @ mu_x
            self.gram_matrix_ = k_hat
            self.effective_lambda_ = lam

        assert_readout_orientation(w_out, d_out, d_h, name="W_out")
        self._weights = w_out
        self._bias = b_out
        return self

    def predict_raw(self, features_bf: np.ndarray | Any) -> np.ndarray:
        """Compute uncalibrated logits or regression outputs of shape (B, D_out)."""
        w_out = self.weights
        b_out = self.bias
        feats = _as_host_array_no_cast(features_bf)
        if feats.ndim != 2:
            raise BioCRRLError(f"features_bf must be 2D (B, D_feat), got shape {feats.shape}.")
        batch_size, d_feat = int(feats.shape[0]), int(feats.shape[1])
        if d_feat != int(w_out.shape[1]):
            raise BioCRRLError(
                f"Feature dimension mismatch: expected {w_out.shape[1]}, got {d_feat}."
            )

        if d_feat <= self.chunk_cols:
            out = np.asarray(feats, dtype=np.float64) @ w_out.T
        else:
            out = np.zeros((batch_size, int(w_out.shape[0])), dtype=np.float64)
            for c_start in range(0, d_feat, self.chunk_cols):
                c_end = min(c_start + self.chunk_cols, d_feat)
                out += np.asarray(feats[:, c_start:c_end], dtype=np.float64) @ w_out[:, c_start:c_end].T
        out += b_out[None, :]
        return out

    def predict_proba(self, features_bf: np.ndarray | Any) -> np.ndarray:
        """Compute temperature-scaled softmax class probabilities of shape (B, D_out)."""
        logits = self.predict_raw(features_bf) * self.temperature
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)
