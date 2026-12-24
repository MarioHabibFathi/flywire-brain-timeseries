"""Precision-stabilised float64 Recursive Least Squares readout solver (v14.3 §6.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.linalg
import torch

from biocrrl.core.assertions import assert_fp64_psd, assert_readout_orientation
from biocrrl.core.contracts import RLSLearnerState
from biocrrl.core.exceptions import BioCRRLError


def _stable_softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


class PrecisionStabilisedRLS:
    """Online float64 RLS readout backed by persistent RLSLearnerState (zero windup)."""

    def __init__(
        self,
        d_feat: int,
        d_out: int,
        lambda_rls: float = 0.995,
        lambda_reg: float = 1e-2,
        bias_reg: float = 1e-8,
        cholesky_refresh_interval: int = 50,
        temperature: float = 1.0,
    ) -> None:
        if d_feat < 1 or d_out < 1:
            raise BioCRRLError(f"d_feat and d_out must be >= 1, got ({d_feat}, {d_out}).")
        if not (0.0 < lambda_rls <= 1.0) or not np.isfinite(lambda_rls):
            raise BioCRRLError(f"lambda_rls must be in (0, 1], got {lambda_rls}.")
        if lambda_reg <= 0.0 or not np.isfinite(lambda_reg):
            raise BioCRRLError(f"lambda_reg must be finite and > 0, got {lambda_reg}.")
        if bias_reg <= 0.0 or not np.isfinite(bias_reg):
            raise BioCRRLError(f"bias_reg must be finite and > 0, got {bias_reg}.")
        if cholesky_refresh_interval < 1:
            raise BioCRRLError(
                f"cholesky_refresh_interval must be >= 1, got {cholesky_refresh_interval}."
            )
        if temperature <= 0.0 or not np.isfinite(temperature):
            raise BioCRRLError(f"temperature must be finite and > 0, got {temperature}.")

        self.d_feat = int(d_feat)
        self.d_out = int(d_out)
        self.lambda_rls = float(lambda_rls)
        self.lambda_reg = float(lambda_reg)
        self.bias_reg = float(bias_reg)
        self.cholesky_refresh_interval = int(cholesky_refresh_interval)
        self.temperature = float(temperature)

        diag_reg = np.full(self.d_feat + 1, self.lambda_reg, dtype=np.float64)
        diag_reg[-1] = self.bias_reg
        self._diag_reg = diag_reg

        self.state = RLSLearnerState(
            R_prec=torch.from_numpy(np.diag(diag_reg)),
            P_cov=torch.from_numpy(np.diag(1.0 / diag_reg)),
            S_cross=torch.zeros((self.d_feat + 1, self.d_out), dtype=torch.float64),
            theta=torch.zeros((self.d_out, self.d_feat + 1), dtype=torch.float64),
            mu_z0=torch.zeros(self.d_feat, dtype=torch.float64),
            sigma_z0=torch.ones(self.d_feat, dtype=torch.float64),
            n_steps=0,
        )
        self._R = self.state.R_prec.numpy()
        self._P = self.state.P_cov.numpy()
        self._S = self.state.S_cross.numpy()
        self._theta = self.state.theta.numpy()
        self._mu_z0 = self.state.mu_z0.numpy()
        self._sigma_z0 = self.state.sigma_z0.numpy()
        self._eye = np.eye(self.d_feat + 1, dtype=np.float64)

    def fit_warmup_scaler(self, Z_warmup: np.ndarray) -> None:
        """Compute fixed causal warm-up standardization statistics once."""
        Z_f64 = np.asarray(Z_warmup, dtype=np.float64)
        if Z_f64.ndim != 2 or Z_f64.shape[0] == 0 or Z_f64.shape[1] != self.d_feat:
            raise BioCRRLError(
                f"Z_warmup must be non-empty 2D (T, {self.d_feat}), got {Z_f64.shape}."
            )
        if not np.isfinite(Z_f64).all():
            raise BioCRRLError("Z_warmup must contain finite values.")
        mu = np.mean(Z_f64, axis=0)
        sigma = np.maximum(np.std(Z_f64, axis=0, ddof=0), 1e-3)
        np.copyto(self._mu_z0, mu)
        np.copyto(self._sigma_z0, sigma)

    def _augment(self, z: np.ndarray) -> np.ndarray:
        """Standardize features with warm-up stats and append 1.0 bias coordinate."""
        z_f64 = np.asarray(z, dtype=np.float64)
        if z_f64.ndim == 1:
            if z_f64.shape[0] != self.d_feat:
                raise BioCRRLError(f"Expected 1D feature len {self.d_feat}, got {z_f64.shape[0]}.")
            z_std = (z_f64 - self._mu_z0) / self._sigma_z0
            out = np.empty(self.d_feat + 1, dtype=np.float64)
            out[: self.d_feat] = z_std
            out[self.d_feat] = 1.0
            return out
        if z_f64.ndim == 2:
            if z_f64.shape[1] != self.d_feat:
                raise BioCRRLError(
                    f"Expected 2D feature width {self.d_feat}, got {z_f64.shape[1]}."
                )
            z_std = (z_f64 - self._mu_z0[None, :]) / self._sigma_z0[None, :]
            out = np.empty((z_f64.shape[0], self.d_feat + 1), dtype=np.float64)
            out[:, : self.d_feat] = z_std
            out[:, self.d_feat] = 1.0
            return out
        raise BioCRRLError(f"Expected 1D or 2D features, got {z_f64.ndim}D.")

    def refresh_cholesky(self) -> None:
        """Recompute exact P_cov = R_prec^{-1} and theta = S_cross^T P_cov via Cholesky."""
        R_sym = 0.5 * (self._R + self._R.T)
        np.copyto(self._R, R_sym)
        assert_fp64_psd(self._R, tol=0.0, name="R_prec")
        cho = scipy.linalg.cho_factor(self._R, lower=True, check_finite=False)
        P_exact = scipy.linalg.cho_solve(cho, self._eye, check_finite=False)
        P_exact = 0.5 * (P_exact + P_exact.T)
        np.copyto(self._P, P_exact)
        np.copyto(self._theta, self._S.T @ self._P)

    def update_step(self, z_t: np.ndarray, y_t: np.ndarray) -> np.ndarray:
        """Perform one prequential prediction + precision-stabilised RLS update step."""
        z_tilde = self._augment(np.asarray(z_t, dtype=np.float64).reshape(-1))
        y_vec = np.asarray(y_t, dtype=np.float64).reshape(self.d_out)
        if not (np.isfinite(z_tilde).all() and np.isfinite(y_vec).all()):
            raise BioCRRLError("z_t and y_t must contain finite values.")

        y_hat_pre = self._theta @ z_tilde

        lam = self.lambda_rls
        self._R *= lam
        self._R += np.outer(z_tilde, z_tilde)
        if lam < 1.0:
            idx = np.arange(self.d_feat + 1)
            self._R[idx, idx] += (1.0 - lam) * self._diag_reg

        self._S *= lam
        self._S += np.outer(z_tilde, y_vec)
        self.state.n_steps += 1

        if self.state.n_steps % self.cholesky_refresh_interval == 0:
            self.refresh_cholesky()
        else:
            p_inv_lam = self._P / lam
            pz = p_inv_lam @ z_tilde
            denom = 1.0 + float(z_tilde @ pz)
            P_new = p_inv_lam - np.outer(pz, pz) / denom
            P_new = 0.5 * (P_new + P_new.T)
            np.copyto(self._P, P_new)
            np.copyto(self._theta, self._S.T @ self._P)

        return y_hat_pre

    def update_batch(self, Z: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Stream a batch of rows sequentially and return stacked pre-update predictions."""
        Z_arr = np.asarray(Z, dtype=np.float64)
        Y_raw = np.asarray(Y, dtype=np.float64)
        if Y_raw.ndim == 1 and self.d_out == 1:
            Y_arr = Y_raw.reshape(-1, 1)
        elif Y_raw.ndim == 2:
            Y_arr = Y_raw
        else:
            raise BioCRRLError(f"Expected 2D Y (T, {self.d_out}), got shape {Y_raw.shape}.")

        if Z_arr.ndim != 2 or Z_arr.shape[1] != self.d_feat:
            raise BioCRRLError(f"Expected 2D Z (T, {self.d_feat}), got shape {Z_arr.shape}.")
        if Z_arr.shape[0] != Y_arr.shape[0] or Y_arr.shape[1] != self.d_out:
            raise BioCRRLError(
                f"Shape mismatch between Z={Z_arr.shape} and Y={Y_arr.shape} for d_out={self.d_out}."
            )

        n_rows = Z_arr.shape[0]
        preds = np.empty((n_rows, self.d_out), dtype=np.float64)
        for t in range(n_rows):
            preds[t] = self.update_step(Z_arr[t], Y_arr[t])
        return preds

    @property
    def weights(self) -> np.ndarray:
        """Return readout weight matrix in (D_out, D_feat) layout."""
        W = np.ascontiguousarray(self._theta[:, : self.d_feat], dtype=np.float64)
        assert_readout_orientation(W, self.d_out, self.d_feat, name="W_rls")
        return W

    @property
    def bias(self) -> np.ndarray:
        """Return readout bias vector in (D_out,) layout."""
        return np.ascontiguousarray(self._theta[:, self.d_feat], dtype=np.float64)

    def set_temperature(self, beta: float) -> None:
        """Set inference softmax calibration inverse temperature."""
        if beta <= 0.0 or not np.isfinite(beta):
            raise BioCRRLError(f"temperature beta must be finite and > 0, got {beta}.")
        self.temperature = float(beta)

    def predict_raw(self, features_bf: Any) -> Any:
        """Compute uncalibrated outputs for (B, D_feat) features."""
        if isinstance(features_bf, torch.Tensor):
            feat_f64 = features_bf.detach().to(device="cpu", dtype=torch.float64).numpy()
            z_aug = self._augment(feat_f64)
            out_np = z_aug @ self._theta.T
            return torch.as_tensor(out_np, device=features_bf.device, dtype=features_bf.dtype)
        arr = np.asarray(features_bf, dtype=np.float64)
        z_aug = self._augment(arr)
        return z_aug @ self._theta.T

    def predict_proba(self, features_bf: Any) -> Any:
        """Compute calibrated class probabilities for (B, D_feat) features."""
        logits = self.predict_raw(features_bf)
        if isinstance(logits, torch.Tensor):
            return torch.softmax(logits * float(self.temperature), dim=-1)
        return _stable_softmax_np(np.asarray(logits, dtype=np.float64) * float(self.temperature))
