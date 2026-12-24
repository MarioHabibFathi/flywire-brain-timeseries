"""Tier 2C static ridge and online RLS classification/forecasting strategies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

import biocrrl.preprocessing as prep
import biocrrl.readouts as rd
from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit, ReservoirState
from biocrrl.core.exceptions import BioCRRLError
from biocrrl.core.protocols import TrainingObserver
from biocrrl.strategies._shared import (
    _build_base_pipeline,
    _fit_forecast_readout,
    _fit_ridge_and_beta,
    _notify,
    _predict_horizons,
    _predict_one_step,
    _resolve_output_subset,
    _to_channel_time,
)


def _check_fitted(ok: bool, msg: str) -> None:
    if not ok:
        raise BioCRRLError(msg)


class StaticClassificationStrategy:
    """Static reservoir + pooled dual/primal ridge classification strategy."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg = cfg
        self.classes_, self.solver_, self.stepper_, self.projector_, self.subset_, self.plan_, self._channel_is_mask = (None,) * 7
        self.n_channels_: int = 0
        self._diagnostics: dict[str, Any] = {}

    def _preprocess_and_harvest(self, X: Any) -> np.ndarray:
        _check_fitted(self.stepper_ is not None and self.plan_ is not None, "StaticClassificationStrategy must be fitted before inference.")
        assert self.stepper_ is not None and self.plan_ is not None
        X_imp, ch_mask = prep.impute_missing_temporal(X, append_observed_mask=self.cfg.input.append_observed_mask)
        if self._channel_is_mask is None:
            self._channel_is_mask = ch_mask
        items = prep.normalize_input_collection(prep.znormalise_series(X_imp, channel_is_mask=self._channel_is_mask))
        if int(items[0].shape[0]) != self.n_channels_:
            raise BioCRRLError(f"Channel mismatch: expected {self.n_channels_}, got {items[0].shape[0]}.")
        return np.concatenate([
            self.stepper_.harvest_batch_pooled(
                b.u, b.lengths, b.washouts, pooling_mode=self.plan_.pooling_mode, k_sub=self.plan_.k_sub,
                sigma_noise=0.0, projector=self.projector_, neuron_subset=self.subset_, out_dtype=self.plan_.host_feature_dtype,
            )
            for b in prep.iter_padded_batches(items, batch_size=self.plan_.batch_size, shuffle=False, device="cpu")
        ], axis=0)

    def fit(self, circuit: ExtractedCircuit, X: Any, y: np.ndarray, plan: ExecutionPlan, observers: tuple[TrainingObserver, ...] = ()) -> StaticClassificationStrategy:
        """Harvest pooled reservoir features, optionally CV-tune lambda, and calibrate."""
        _notify(observers, "on_fit_start", circuit, plan)
        y_arr = np.asarray(y)
        if y_arr.ndim != 1 or y_arr.shape[0] < 1:
            raise ValueError(f"y must be non-empty 1D array, got shape {y_arr.shape}.")
        classes, y_enc = np.unique(y_arr, return_inverse=True)
        n_classes = int(classes.shape[0])
        Y_onehot = np.eye(n_classes, dtype=np.float64)[y_enc]

        X_imp, ch_mask = prep.impute_missing_temporal(X, append_observed_mask=self.cfg.input.append_observed_mask)
        self._channel_is_mask = ch_mask
        n_ch = int(prep.normalize_input_collection(X_imp)[0].shape[0])
        _, _, encoder, stepper, projector = _build_base_pipeline(self.cfg, circuit, n_ch, plan)
        subset = _resolve_output_subset(circuit, self.cfg, plan, encoder)
        projector = projector if plan.pooling_mode.startswith("projected_") else None
        self.classes_, self.stepper_, self.projector_, self.subset_, self.plan_, self.n_channels_ = classes, stepper, projector, subset, plan, n_ch

        X_feat = self._preprocess_and_harvest(X)
        omega = rd.compute_balanced_omega_weights(y_enc) if self.cfg.readout.class_weight == "balanced" else None
        split_plan = prep.resolve_inner_cv_splits(y_enc, seed=self.cfg.seed)
        solver, beta = _fit_ridge_and_beta(X_feat, Y_onehot, y_enc, omega, split_plan, self.cfg, plan.gram_chunk_cols, use_cv=self.cfg.readout.use_cv)
        self.solver_ = solver
        w_flat = solver.weights.ravel()
        self._diagnostics = {
            "train_accuracy": float(np.mean(np.argmax(solver.predict_raw(X_feat), axis=-1) == y_enc)),
            "effective_lambda": float(solver.effective_lambda_), "chosen_lambda0": float(solver.lambda0),
            "temperature_beta": float(beta), "n_injected": int(encoder.spec.n_injected),
            "fallback_tier": int(encoder.spec.fallback_tier), "n_features": int(X_feat.shape[1]),
            "n_classes": n_classes, "cv_mode": split_plan.mode,
            "weight_sample": w_flat[: min(4096, w_flat.size)].astype(np.float32),
        }
        _notify(observers, "on_fit_end", self._diagnostics)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict calibrated class probabilities of shape (M, C)."""
        _check_fitted(self.solver_ is not None, "StaticClassificationStrategy must be fitted before predict_proba.")
        assert self.solver_ is not None
        return np.asarray(self.solver_.predict_proba(self._preprocess_and_harvest(X)), dtype=np.float64)

    def predict(self, X: Any) -> np.ndarray:
        """Predict decoded class labels of shape (M,)."""
        _check_fitted(self.classes_ is not None, "StaticClassificationStrategy must be fitted before predict.")
        assert self.classes_ is not None
        return self.classes_[np.argmax(self.predict_proba(X), axis=-1)]

    def predict_early(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Static baseline emits full-horizon stopping time tau = 1.0."""
        y_pred = self.predict(X)
        return y_pred, np.ones(len(y_pred), dtype=np.float32)

    def export_state(self) -> dict[str, Any]:
        """Export fitted readout arrays and metadata."""
        _check_fitted(self.solver_ is not None and self.classes_ is not None, "StaticClassificationStrategy is not fitted.")
        assert self.solver_ is not None and self.classes_ is not None
        return {"weights": self.solver_.weights.copy(), "bias": self.solver_.bias.copy(), "temperature": float(self.solver_.temperature), "classes": self.classes_.copy(), "effective_lambda": float(self.solver_.effective_lambda_)}

    def get_diagnostics(self) -> dict[str, Any]:
        """Return fit diagnostics dictionary."""
        return dict(self._diagnostics)


class StaticForecastingStrategy:
    """Static Primal Ridge and online RLS forecasting strategy (direct/recursive/mimo/adaptive)."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg = cfg
        self.scaler_, self.backend_, self.stepper_, self.projector_, self.plan_, self.ridge_, self.rls_ = (None,) * 7
        self._last_state, self._last_z, self._clip_low, self._clip_high = (None,) * 4
        self.n_channels_: int = 0
        self._diagnostics: dict[str, Any] = {}

    def _step_and_project(self, state: ReservoirState, u_vec: np.ndarray) -> np.ndarray:
        assert self.stepper_ and self.projector_ and self.backend_ and self.plan_
        self.stepper_.step_frame(state, u_vec[:, None].astype(np.float32), k_sub=self.plan_.k_sub, sigma_noise=0.0)
        return self.backend_.to_numpy(self.projector_.project_with_backend(state.x, self.backend_))[:, 0]

    def _roll_series(self, u_scaled: np.ndarray, washout: int, sigma_in: float = 0.0, noise_rng: Any = None) -> tuple[np.ndarray, ReservoirState]:
        assert self.stepper_ and self.projector_ and self.backend_ and self.plan_
        d_ch, t_len = u_scaled.shape
        state = self.stepper_.init_state(1)
        Z = np.empty((max(0, t_len - washout), self.projector_.d_proj), dtype=np.float64)
        for t in range(t_len):
            u_t = u_scaled[:, t].astype(np.float32)
            if sigma_in > 0.0 and noise_rng is not None:
                u_t = u_t + (sigma_in * noise_rng.standard_normal(d_ch)).astype(np.float32)
            z_vec = self._step_and_project(state, u_t)
            if t >= washout:
                Z[t - washout] = z_vec
        return Z, state

    def fit(self, circuit: ExtractedCircuit, y: Any, X: Any | None, plan: ExecutionPlan, observers: tuple[TrainingObserver, ...] = ()) -> StaticForecastingStrategy:
        """Fit standardized reservoir + direct/recursive/mimo ridge or adaptive RLS."""
        del X
        _notify(observers, "on_fit_start", circuit, plan)
        y_dt = _to_channel_time(y)
        d_ch, t_len = y_dt.shape
        washout = int(prep.compute_safe_washout(t_len))
        t_post = t_len - washout
        _check_fitted(t_post >= 2, f"Series length {t_len} too short after washout {washout}.")

        scaler = prep.ForecastStandardScaler().fit(y_dt)
        u_scaled = np.asarray(scaler.transform(y_dt), dtype=np.float64)
        seeds, backend, encoder, stepper, projector = _build_base_pipeline(self.cfg, circuit, d_ch, plan)
        self.scaler_, self.backend_, self.stepper_, self.projector_, self.plan_, self.n_channels_ = scaler, backend, stepper, projector, plan, d_ch
        self._clip_low, self._clip_high = None, None

        mode = self.cfg.task.forecast_mode
        sigma_in = float(self.cfg.reservoir.sigma_in_noise) if mode == "recursive" else 0.0
        Z, state = self._roll_series(u_scaled, washout, sigma_in=sigma_in, noise_rng=(seeds.numpy_rng("noise") if sigma_in > 0.0 else None))
        self._last_state, self._last_z = state, Z[-1].copy()

        self.ridge_, self.rls_ = _fit_forecast_readout(self.cfg, mode, Z, u_scaled, washout, t_post, projector.d_proj, d_ch)
        if mode == "recursive":
            mid, half = 0.5 * (u_scaled.min(axis=1) + u_scaled.max(axis=1)), np.maximum(0.5 * np.ptp(u_scaled, axis=1), 1e-6)
            self._clip_low, self._clip_high = mid - 1.5 * half, mid + 1.5 * half

        w_arr = self.rls_.weights if self.rls_ is not None else self.ridge_.weights  # type: ignore[union-attr]
        eff_lam = self.ridge_.effective_lambda_ if self.ridge_ is not None else self.cfg.readout.lambda_reg
        self._diagnostics = {
            "forecast_mode": mode, "d_proj": int(projector.d_proj), "n_train_steps": int(t_post),
            "n_injected": int(encoder.spec.n_injected), "fallback_tier": int(encoder.spec.fallback_tier),
            "effective_lambda": float(eff_lam), "weight_sample": w_arr.ravel()[: min(4096, w_arr.size)].astype(np.float32),
        }
        _notify(observers, "on_fit_end", self._diagnostics)
        return self

    def _require_fitted(self) -> tuple[Any, ReservoirState, np.ndarray]:
        _check_fitted(self.scaler_ is not None and self._last_state is not None and self._last_z is not None, "StaticForecastingStrategy must be fitted first.")
        assert self.scaler_ is not None and self._last_state is not None and self._last_z is not None
        return self.scaler_, self._last_state, self._last_z

    def predict(self, fh: Sequence[int], y_context: np.ndarray | None = None) -> np.ndarray:
        """Predict physical-scale forecasts of shape (D, len(fh)) over 1-based horizon fh."""
        scaler, last_state, last_z = self._require_fitted()
        fh_arr = np.asarray(list(fh), dtype=np.int64)
        if fh_arr.size == 0 or int(fh_arr.min()) < 1:
            raise ValueError(f"Horizon fh must contain positive 1-based steps, got {fh_arr}.")
        max_h = int(fh_arr.max())
        if y_context is not None:
            ctx_scaled = np.asarray(scaler.transform(_to_channel_time(y_context)), dtype=np.float64)
            z_ctx, state_roll = self._roll_series(ctx_scaled, washout=max(0, ctx_scaled.shape[1] - 1))
            z_cur = z_ctx[-1]
        else:
            state_roll, z_cur = ReservoirState(x=self.backend_.to_tensor(self.backend_.to_numpy(last_state.x), "float32")), last_z.copy()

        if self.cfg.task.forecast_mode in ("direct", "mimo"):
            pred_scaled = _predict_horizons(self.ridge_, z_cur, fh_arr, self.cfg.task.horizon, self.n_channels_)
        else:
            solver: Any = self.rls_ if self.rls_ is not None else self.ridge_
            preds_all = np.empty((self.n_channels_, max_h), dtype=np.float64)
            for step_idx in range(1, max_h + 1):
                u_next = np.asarray(solver.predict_raw(z_cur[None, :]), dtype=np.float64)[0]
                if self._clip_low is not None and self._clip_high is not None:
                    u_next = np.clip(u_next, self._clip_low, self._clip_high)
                preds_all[:, step_idx - 1] = u_next
                if step_idx < max_h:
                    z_cur = self._step_and_project(state_roll, u_next)
            pred_scaled = preds_all[:, fh_arr - 1]
        return np.asarray(scaler.inverse_transform(pred_scaled), dtype=np.float64)

    def predict_adaptive(self, y_stream: np.ndarray) -> dict[str, np.ndarray]:
        """Run prequential predict -> update over physical stream y_stream (D, T)."""
        scaler, last_state, z_cur = self._require_fitted()
        y_dt = _to_channel_time(y_stream)
        _check_fitted(y_dt.shape[0] == self.n_channels_, f"Channel mismatch: expected {self.n_channels_}, got {y_dt.shape[0]}.")
        u_stream = np.asarray(scaler.transform(y_dt), dtype=np.float64)
        preds_scaled = np.empty_like(u_stream)
        for t in range(u_stream.shape[1]):
            y_t = u_stream[:, t]
            preds_scaled[:, t] = self.rls_.update_step(z_cur, y_t) if self.rls_ is not None else _predict_one_step(self.ridge_, z_cur, self.n_channels_)
            z_cur = self._step_and_project(last_state, y_t)
        self._last_z = z_cur.copy()
        return {"predictions": np.asarray(scaler.inverse_transform(preds_scaled), dtype=np.float64), "targets": y_dt}

    def update_stream(self, y_new: np.ndarray, X_new: np.ndarray | None = None) -> dict[str, float]:
        """Update online state with newly observed streaming targets."""
        del X_new
        arr = np.asarray(y_new, dtype=np.float64)
        if arr.ndim == 1 and self.n_channels_ > 1 and arr.shape[0] == self.n_channels_:
            arr = arr[:, np.newaxis]
        res = self.predict_adaptive(arr)
        err = res["predictions"] - res["targets"]
        return {"n_steps": float(res["targets"].shape[1]), "mse": float(np.mean(err * err)), "mae": float(np.mean(np.abs(err)))}

    def export_state(self) -> dict[str, Any]:
        """Export fitted readout arrays and forecast metadata."""
        if self.rls_ is not None:
            return {"weights": self.rls_.weights.copy(), "bias": self.rls_.bias.copy(), "n_rls_steps": int(self.rls_.state.n_steps), "forecast_mode": self.cfg.task.forecast_mode}
        if self.ridge_ is not None:
            return {"weights": self.ridge_.weights.copy(), "bias": self.ridge_.bias.copy(), "effective_lambda": float(self.ridge_.effective_lambda_), "forecast_mode": self.cfg.task.forecast_mode}
        raise BioCRRLError("StaticForecastingStrategy is not fitted.")

    def get_diagnostics(self) -> dict[str, Any]:
        """Return fit diagnostics dictionary."""
        return dict(self._diagnostics)
