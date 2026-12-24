"""Temperature calibration for Ridge and RLS classification logits (v14.3 §6.2)."""

from __future__ import annotations

import math

import numpy as np
import scipy.optimize

from biocrrl.core.exceptions import BioCRRLError

_CHUNK_ELEMENTS = 1 << 20


class TemperatureCalibrator:
    """Single-parameter softmax temperature scaling minimizing validation NLL."""

    def __init__(
        self,
        default_beta: float = 10.0,
        min_beta: float = 1e-3,
        max_beta: float = 1e3,
    ) -> None:
        if min_beta <= 0.0 or max_beta <= min_beta or not (min_beta <= default_beta <= max_beta):
            raise BioCRRLError(
                f"Invalid beta bounds: default={default_beta}, min={min_beta}, max={max_beta}."
            )
        self.default_beta = float(default_beta)
        self.min_beta = float(min_beta)
        self.max_beta = float(max_beta)
        self.beta_: float = float(default_beta)

    def fit(self, logits: np.ndarray, y_true: np.ndarray, sample_weights: np.ndarray | None = None) -> float:
        """Fit inverse temperature beta minimising the (optionally row-weighted) mean NLL.

        Rows are cast to float64 chunk by chunk, so millions of float32 rows need no full copy.
        """
        L = np.asarray(logits)
        y = np.asarray(y_true, dtype=np.int64).reshape(-1)
        if L.ndim != 2:
            raise BioCRRLError(f"logits must be 2D (M, C), got {L.ndim}D.")
        if L.shape[0] != y.shape[0]:
            raise BioCRRLError(f"Row mismatch: logits={L.shape[0]}, y_true={y.shape[0]}.")

        m_samples, n_classes = L.shape
        if m_samples < 2 or n_classes < 2 or len(np.unique(y)) < 2:
            self.beta_ = float(self.default_beta)
            return self.beta_

        w = None if sample_weights is None else np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        if w is not None and (w.shape[0] != m_samples or not np.isfinite(w).all() or np.any(w < 0.0) or not np.any(w > 0.0)):
            raise BioCRRLError(f"sample_weights must be {m_samples} finite non-negative values with a positive sum.")
        w_sum = float(m_samples) if w is None else float(np.sum(w))
        if not np.isfinite(L).all():
            raise BioCRRLError("logits must contain finite values.")
        if np.any((y < 0) | (y >= n_classes)):
            raise BioCRRLError(f"y_true labels must be in [0, {n_classes - 1}].")

        n_rows = max(1, _CHUNK_ELEMENTS // n_classes)

        def nll_and_grad(u_arr: np.ndarray) -> tuple[float, np.ndarray]:
            u = float(u_arr[0])
            beta = math.exp(u)
            nll_sum = grad_sum = 0.0
            for start in range(0, m_samples, n_rows):
                L_c = np.asarray(L[start : start + n_rows], dtype=np.float64)
                y_c = y[start : start + n_rows]
                row_idx = np.arange(y_c.size)
                scaled = beta * L_c
                shifted = scaled - np.max(scaled, axis=1, keepdims=True)
                exp_s = np.exp(shifted)
                sum_exp = np.sum(exp_s, axis=1, keepdims=True)
                log_p_true = (shifted - np.log(sum_exp))[row_idx, y_c]
                d_beta = np.sum(exp_s / sum_exp * L_c, axis=1) - L_c[row_idx, y_c]
                if w is not None:
                    w_c = w[start : start + n_rows]
                    log_p_true, d_beta = w_c * log_p_true, w_c * d_beta
                nll_sum -= float(np.sum(log_p_true))
                grad_sum += float(np.sum(d_beta))
            nll, d_nll_d_beta = nll_sum / w_sum, grad_sum / w_sum
            loss = nll + 1e-6 * (u * u)
            grad_u = beta * d_nll_d_beta + 2e-6 * u
            return loss, np.array([grad_u], dtype=np.float64)

        bounds = [(math.log(self.min_beta), math.log(self.max_beta))]
        best_loss = math.inf
        best_u = math.log(self.default_beta)
        for u0 in (math.log(self.default_beta), 0.0):
            res = scipy.optimize.minimize(
                nll_and_grad,
                x0=np.array([u0], dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
            )
            if np.isfinite(res.fun) and float(res.fun) < best_loss:
                best_loss = float(res.fun)
                best_u = float(res.x[0])

        self.beta_ = float(np.clip(math.exp(best_u), self.min_beta, self.max_beta))
        return self.beta_

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Compute calibrated softmax probabilities exp(beta * logits) / Z."""
        L = np.asarray(logits, dtype=np.float64)
        scaled = self.beta_ * L
        shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
        exp_s = np.exp(shifted)
        return exp_s / np.sum(exp_s, axis=-1, keepdims=True)
