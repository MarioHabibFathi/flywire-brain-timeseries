"""Streaming float64 Primal Ridge readout solver (v14.3 §6.3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.linalg
import torch

from biocrrl.core.assertions import assert_fp64_psd, assert_readout_orientation
from biocrrl.core.exceptions import BioCRRLError


def _stable_softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


class StreamingPrimalRidge:
    """Streaming float64 Primal Ridge solver with unified lambda scaling."""

    def __init__(
        self,
        lambda0: float = 1e-4,
        fixed_lambda: float | None = None,
        temperature: float = 1.0,
    ) -> None:
        if lambda0 < 0.0 or not np.isfinite(lambda0):
            raise BioCRRLError(f"lambda0 must be finite and >= 0, got {lambda0}.")
        if fixed_lambda is not None and (fixed_lambda <= 0.0 or not np.isfinite(fixed_lambda)):
            raise BioCRRLError(f"fixed_lambda must be finite and > 0, got {fixed_lambda}.")
        if temperature <= 0.0 or not np.isfinite(temperature):
            raise BioCRRLError(f"temperature must be finite and > 0, got {temperature}.")

        self.lambda0 = float(lambda0)
        self.fixed_lambda = None if fixed_lambda is None else float(fixed_lambda)
        self.temperature = float(temperature)
        self.reset()

    def reset(self) -> None:
        """Reset streaming sufficient statistics and fitted parameters."""
        self._C_ZZ: np.ndarray | None = None
        self._C_ZY: np.ndarray | None = None
        self._mu_Z: np.ndarray | None = None
        self._mu_Y: np.ndarray | None = None
        self._weight_sum: float = 0.0
        self.n_samples: int = 0
        self.d_feat_: int | None = None
        self.d_out_: int | None = None
        self.W_out_: np.ndarray | None = None
        self.b_out_: np.ndarray | None = None
        self.effective_lambda_: float | None = None

    def update(
        self,
        Z_batch: np.ndarray,
        Y_batch: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> None:
        """Accumulate weighted float64 centered statistics via Chan's parallel update."""
        Z_f64 = np.asarray(Z_batch, dtype=np.float64)
        Y_raw = np.asarray(Y_batch, dtype=np.float64)
        if Y_raw.ndim == 1:
            Y_f64 = Y_raw.reshape(-1, 1)
        elif Y_raw.ndim == 2:
            Y_f64 = Y_raw
        else:
            raise BioCRRLError(f"Y_batch must be 1D or 2D, got {Y_raw.ndim}D.")

        if Z_f64.ndim != 2:
            raise BioCRRLError(f"Z_batch must be 2D (B, D_feat), got {Z_f64.ndim}D.")
        n_batch, d_feat = Z_f64.shape
        if Y_f64.shape[0] != n_batch:
            raise BioCRRLError(
                f"Batch mismatch: Z_batch has {n_batch} rows, Y_batch has {Y_f64.shape[0]}."
            )
        if n_batch == 0:
            return
        if not (np.isfinite(Z_f64).all() and np.isfinite(Y_f64).all()):
            raise BioCRRLError("Z_batch and Y_batch must contain finite values.")

        d_out = Y_f64.shape[1]
        if sample_weights is None:
            w = np.ones(n_batch, dtype=np.float64)
        else:
            w = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
            if w.shape[0] != n_batch:
                raise BioCRRLError(
                    f"sample_weights length {w.shape[0]} != batch size {n_batch}."
                )
            if not np.isfinite(w).all() or np.any(w < 0.0):
                raise BioCRRLError("sample_weights must be finite and non-negative.")

        w_b = float(np.sum(w))
        if self._C_ZZ is None:
            self.d_feat_ = d_feat
            self.d_out_ = d_out
            self._C_ZZ = np.zeros((d_feat, d_feat), dtype=np.float64)
            self._C_ZY = np.zeros((d_feat, d_out), dtype=np.float64)
            self._mu_Z = np.zeros(d_feat, dtype=np.float64)
            self._mu_Y = np.zeros(d_out, dtype=np.float64)
        else:
            if d_feat != self.d_feat_ or d_out != self.d_out_:
                raise BioCRRLError(
                    f"Batch dimensions ({d_feat}, {d_out}) do not match "
                    f"initialized ({self.d_feat_}, {self.d_out_})."
                )

        self.n_samples += int(n_batch)
        if w_b <= 0.0:
            return

        mu_Zb = (Z_f64.T @ w) / w_b
        mu_Yb = (Y_f64.T @ w) / w_b
        Zc = Z_f64 - mu_Zb[None, :]
        Yc = Y_f64 - mu_Yb[None, :]
        Zcw = Zc * w[:, None]
        C_ZZb = Zcw.T @ Zc
        C_ZYb = Zcw.T @ Yc

        w_a = self._weight_sum
        if w_a <= 0.0:
            self._C_ZZ[:] = C_ZZb
            self._C_ZY[:] = C_ZYb
            self._mu_Z[:] = mu_Zb
            self._mu_Y[:] = mu_Yb
            self._weight_sum = w_b
            return

        w_ab = w_a + w_b
        delta_Z = mu_Zb - self._mu_Z
        delta_Y = mu_Yb - self._mu_Y
        factor = (w_a * w_b) / w_ab

        self._C_ZZ += C_ZZb
        self._C_ZZ += factor * np.outer(delta_Z, delta_Z)
        self._C_ZY += C_ZYb
        self._C_ZY += factor * np.outer(delta_Z, delta_Y)
        self._mu_Z += (w_b / w_ab) * delta_Z
        self._mu_Y += (w_b / w_ab) * delta_Y
        self._weight_sum = w_ab

    def finalize(self) -> StreamingPrimalRidge:
        """Rescale centered statistics and solve the regularized primal system."""
        if (
            self._C_ZZ is None
            or self._C_ZY is None
            or self._mu_Z is None
            or self._mu_Y is None
            or self.d_feat_ is None
            or self.d_out_ is None
            or self.n_samples <= 0
            or self._weight_sum <= 0.0
        ):
            raise BioCRRLError("Cannot finalize StreamingPrimalRidge with no positive-weight samples.")

        scale = float(self.n_samples) / float(self._weight_sum)
        mu_Z = np.array(self._mu_Z, dtype=np.float64, copy=True)
        mu_Y = np.array(self._mu_Y, dtype=np.float64, copy=True)
        C_ZZ = self._C_ZZ * scale
        C_ZZ = 0.5 * (C_ZZ + C_ZZ.T)
        C_ZY = self._C_ZY * scale

        assert_fp64_psd(C_ZZ, tol=-1e-6, name="C_ZZ")

        d = self.d_feat_
        if self.fixed_lambda is not None:
            lam = float(self.fixed_lambda)
        else:
            lam = max(float(self.lambda0) * float(np.trace(C_ZZ)) / float(min(self.n_samples, d)), 1e-15)

        A = C_ZZ + lam * np.eye(d, dtype=np.float64)
        A = 0.5 * (A + A.T)
        try:
            cho = scipy.linalg.cho_factor(A, lower=True, check_finite=False)
            W_T = scipy.linalg.cho_solve(cho, C_ZY, check_finite=False)
        except scipy.linalg.LinAlgError:
            evals, evecs = scipy.linalg.eigh(A, check_finite=False)
            evals = np.maximum(evals, 1e-15)
            W_T = evecs @ ((evecs.T @ C_ZY) / evals[:, None])

        W_out = np.ascontiguousarray(W_T.T, dtype=np.float64)
        assert_readout_orientation(W_out, self.d_out_, self.d_feat_, name="W_out")
        b_out = np.ascontiguousarray(mu_Y - W_out @ mu_Z, dtype=np.float64)

        self.W_out_ = W_out
        self.b_out_ = b_out
        self.effective_lambda_ = lam
        return self

    def fit(
        self,
        Z: np.ndarray,
        Y: np.ndarray,
        sample_weights: np.ndarray | None = None,
        chunk_rows: int = 4096,
    ) -> StreamingPrimalRidge:
        """Fit Primal Ridge in row chunks and return self."""
        if chunk_rows <= 0:
            raise BioCRRLError(f"chunk_rows must be > 0, got {chunk_rows}.")
        self.reset()
        Z_arr = np.asarray(Z)
        Y_arr = np.asarray(Y)
        n_rows = Z_arr.shape[0]
        if n_rows == 0:
            raise BioCRRLError("Cannot fit StreamingPrimalRidge on empty inputs.")

        w_arr = None if sample_weights is None else np.asarray(sample_weights)
        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            w_chunk = None if w_arr is None else w_arr[start:end]
            self.update(Z_arr[start:end], Y_arr[start:end], sample_weights=w_chunk)
        return self.finalize()

    @classmethod
    def stack(cls, heads: Sequence[StreamingPrimalRidge]) -> StreamingPrimalRidge:
        """Join separately fitted heads into one readout whose outputs are the heads' outputs in order.

        `n_samples` is the largest head's row count and `effective_lambda_` the mean over heads.
        """
        if not heads:
            raise BioCRRLError("Cannot stack zero readout heads.")
        out = cls(heads[0].lambda0, heads[0].fixed_lambda, heads[0].temperature)
        out.W_out_ = np.ascontiguousarray(np.concatenate([h.weights for h in heads], axis=0))
        out.b_out_ = np.ascontiguousarray(np.concatenate([h.bias for h in heads]))
        out.d_out_, out.d_feat_ = out.W_out_.shape
        out.n_samples = max(h.n_samples for h in heads)
        out.effective_lambda_ = float(np.mean([h.effective_lambda_ for h in heads]))
        return out

    @property
    def weights(self) -> np.ndarray:
        """Return readout weight matrix in (D_out, D_feat) layout."""
        if self.W_out_ is None:
            raise BioCRRLError("StreamingPrimalRidge must be fitted before accessing weights.")
        return self.W_out_

    @property
    def bias(self) -> np.ndarray:
        """Return readout bias vector in (D_out,) layout."""
        if self.b_out_ is None:
            raise BioCRRLError("StreamingPrimalRidge must be fitted before accessing bias.")
        return self.b_out_

    def set_temperature(self, beta: float) -> None:
        """Set inference softmax calibration inverse temperature."""
        if beta <= 0.0 or not np.isfinite(beta):
            raise BioCRRLError(f"temperature beta must be finite and > 0, got {beta}.")
        self.temperature = float(beta)

    def predict_raw(self, features_bf: Any) -> Any:
        """Compute uncalibrated outputs for (B, D_feat) features."""
        W = self.weights
        b = self.bias
        if isinstance(features_bf, torch.Tensor):
            w_t = torch.as_tensor(W, device=features_bf.device, dtype=features_bf.dtype)
            b_t = torch.as_tensor(b, device=features_bf.device, dtype=features_bf.dtype)
            return features_bf @ w_t.T + b_t
        arr = np.asarray(features_bf, dtype=np.float64)
        return arr @ W.T + b

    def predict_proba(self, features_bf: Any) -> Any:
        """Compute calibrated class probabilities for (B, D_feat) features."""
        logits = self.predict_raw(features_bf)
        if isinstance(logits, torch.Tensor):
            return torch.softmax(logits * float(self.temperature), dim=-1)
        return _stable_softmax_np(np.asarray(logits, dtype=np.float64) * float(self.temperature))
