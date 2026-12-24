"""Tier 2C Strategy 4: Polyak-Damped Closed-Loop Feedback Strategies (v14.3 §7.4)."""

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
from biocrrl.reservoir import (
    build_class_feedback_matrix,
    harvest_closed_loop_classification_batch,
    polyak_blend_weights,
    roll_closed_loop_forecast_series,
)
from biocrrl.strategies._shared import (
    _build_base_pipeline,
    _fit_forecast_readout,
    _fit_ridge_and_beta,
    _notify,
    _predict_horizons,
    _predict_one_step,
    _prepare_classification_data,
    _prepare_forecast_series,
    _resolve_output_subset,
    _to_channel_time,
)


class S4BClassificationStrategy:
    """Polyak-damped closed-loop class-evidence recirculation strategy (v14.3 §7.4.B)."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg = cfg
        self.classes_, self.solver_, self.stepper_, self.projector_, self.subset_, self.plan_ = (None,) * 6
        self.w_fb_: np.ndarray | None = None
        self.probe_w_: np.ndarray | None = None
        self.probe_b_: np.ndarray | None = None
        self.probe_beta_: float = 10.0
        self._channel_is_mask: np.ndarray | None = None
        self.n_channels_: int = 0
        self._diagnostics: dict[str, Any] = {}

    def _harvest_closed_loop(self, items: list[np.ndarray], pool_mode: str, subset: np.ndarray | None, w_probe: np.ndarray, b_probe: np.ndarray, beta: float) -> np.ndarray:
        assert self.stepper_ and self.projector_ and self.plan_ and self.w_fb_ is not None
        return np.concatenate([
            harvest_closed_loop_classification_batch(
                self.stepper_, b.u, b.lengths, b.washouts, self.projector_, self.w_fb_, w_probe, b_probe, beta,
                pooling_mode=pool_mode, neuron_subset=subset, k_sub=self.plan_.k_sub, out_dtype=self.plan_.host_feature_dtype,
            )
            for b in prep.iter_padded_batches(items, batch_size=self.plan_.batch_size, shuffle=False, device="cpu")
        ], axis=0)

    def _harvest_out_of_fold(
        self, items: list[np.ndarray], X_open: np.ndarray, Y_onehot: np.ndarray, omega: np.ndarray | None,
        folds: Sequence[tuple[np.ndarray, np.ndarray]], beta: float,
    ) -> np.ndarray:
        """First closed-loop pass: each series gets feedback from a probe that was not fitted on it.

        With fewer series than features the full probe has memorised its training labels, so its
        feedback would be far more confident than on new data.
        """
        assert self.plan_ is not None
        out: np.ndarray | None = None
        for tr, va in folds:
            probe = rd.ColumnChunkedDualRidge(float(self.cfg.readout.lambda0), self.plan_.gram_chunk_cols).fit(
                X_open[tr], Y_onehot[tr], sample_weights=None if omega is None else omega[tr])
            part = self._harvest_closed_loop([items[int(i)] for i in va], "projected_mean", None, probe.weights, probe.bias, beta)
            out = np.empty((len(items), part.shape[1]), dtype=part.dtype) if out is None else out
            out[va] = part
        assert out is not None
        return out

    def fit(self, circuit: ExtractedCircuit, X: Any, y: np.ndarray, plan: ExecutionPlan, observers: tuple[TrainingObserver, ...] = ()) -> S4BClassificationStrategy:
        """Fit open-loop probe, refine with Polyak damping, freeze probe, and fit final ridge."""
        _notify(observers, "on_fit_start", circuit, plan)
        classes, y_enc, Y_onehot, items, ch_mask, n_ch = _prepare_classification_data(X, y, self.cfg, "S4B")
        self._channel_is_mask = ch_mask
        n_classes = int(classes.shape[0])

        seeds, _, encoder, stepper, projector = _build_base_pipeline(self.cfg, circuit, n_ch, plan)
        subset = _resolve_output_subset(circuit, self.cfg, plan, encoder)
        self.classes_, self.stepper_, self.projector_, self.subset_, self.plan_, self.n_channels_ = classes, stepper, projector, subset, plan, n_ch
        self.w_fb_ = build_class_feedback_matrix(circuit, n_classes, self.cfg.strategy.gamma_fb_class, seeds)

        omega = rd.compute_balanced_omega_weights(y_enc) if self.cfg.readout.class_weight == "balanced" else None
        split_plan = prep.resolve_inner_cv_splits(y_enc, seed=self.cfg.seed)

        X_ol = np.concatenate([
            stepper.harvest_batch_pooled(b.u, b.lengths, b.washouts, pooling_mode="projected_mean", k_sub=plan.k_sub, sigma_noise=0.0, projector=projector, out_dtype=plan.host_feature_dtype)
            for b in prep.iter_padded_batches(items, batch_size=plan.batch_size, shuffle=False, device="cpu")
        ], axis=0)
        probe_solver, beta = _fit_ridge_and_beta(X_ol, Y_onehot, y_enc, omega, split_plan, self.cfg, plan.gram_chunk_cols)
        probe_w, probe_b = probe_solver.weights.copy(), probe_solver.bias.copy()

        for pass_idx in range(int(self.cfg.strategy.k_refine)):
            if pass_idx == 0 and split_plan.n_splits > 0:
                X_cl_mean = self._harvest_out_of_fold(items, X_ol, Y_onehot, omega, split_plan.folds, beta)
            else:
                X_cl_mean = self._harvest_closed_loop(items, "projected_mean", None, probe_w, probe_b, beta)
            new_probe, new_beta = _fit_ridge_and_beta(X_cl_mean, Y_onehot, y_enc, omega, split_plan, self.cfg, plan.gram_chunk_cols)
            probe_w, probe_b = polyak_blend_weights(probe_w, probe_b, new_probe.weights, new_probe.bias, polyak_alpha=self.cfg.strategy.polyak_alpha)
            beta = float(new_beta)

        self.probe_w_, self.probe_b_, self.probe_beta_ = probe_w, probe_b, beta
        X_final = self._harvest_closed_loop(items, plan.pooling_mode, subset, probe_w, probe_b, beta)
        solver, final_beta = _fit_ridge_and_beta(X_final, Y_onehot, y_enc, omega, split_plan, self.cfg, plan.gram_chunk_cols, use_cv=self.cfg.readout.use_cv)
        self.solver_ = solver
        self._diagnostics = {
            "train_accuracy": float(np.mean(np.argmax(solver.predict_raw(X_final), axis=-1) == y_enc)),
            "k_refine": int(self.cfg.strategy.k_refine), "gamma_fb_class": float(self.cfg.strategy.gamma_fb_class),
            "polyak_alpha": float(self.cfg.strategy.polyak_alpha), "probe_beta": float(beta),
            "temperature_beta": float(final_beta), "chosen_lambda0": float(solver.lambda0), "n_injected": int(encoder.spec.n_injected), "cv_mode": split_plan.mode,
        }
        _notify(observers, "on_fit_end", self._diagnostics)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict calibrated class probabilities with frozen closed-loop probe."""
        if self.solver_ is None or self.probe_w_ is None or self.probe_b_ is None or self.plan_ is None:
            raise BioCRRLError("S4BClassificationStrategy must be fitted before predict_proba.")
        X_imp, _ = prep.impute_missing_temporal(X, append_observed_mask=self.cfg.input.append_observed_mask)
        items = prep.normalize_input_collection(prep.znormalise_series(X_imp, channel_is_mask=self._channel_is_mask))
        X_feat = self._harvest_closed_loop(items, self.plan_.pooling_mode, self.subset_, self.probe_w_, self.probe_b_, self.probe_beta_)
        return np.asarray(self.solver_.predict_proba(X_feat), dtype=np.float64)

    def predict(self, X: Any) -> np.ndarray:
        """Predict decoded class labels."""
        if self.classes_ is None:
            raise BioCRRLError("S4BClassificationStrategy must be fitted before predict.")
        return self.classes_[np.argmax(self.predict_proba(X), axis=-1)]

    def predict_early(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return full-horizon predictions and tau = 1.0."""
        y_pred = self.predict(X)
        return y_pred, np.ones(len(y_pred), dtype=np.float32)

    def export_state(self) -> dict[str, Any]:
        """Export final readout and frozen closed-loop probe state."""
        if self.solver_ is None or self.classes_ is None or self.probe_w_ is None or self.probe_b_ is None or self.w_fb_ is None:
            raise BioCRRLError("S4BClassificationStrategy is not fitted.")
        return {
            "weights": self.solver_.weights.copy(), "bias": self.solver_.bias.copy(), "temperature": float(self.solver_.temperature),
            "classes": self.classes_.copy(), "probe_w": self.probe_w_.copy(), "probe_b": self.probe_b_.copy(),
            "probe_beta": float(self.probe_beta_), "w_fb": self.w_fb_.copy(),
        }

    def get_diagnostics(self) -> dict[str, Any]:
        """Return fit diagnostics dictionary."""
        return dict(self._diagnostics)


class S4AForecastingStrategy:
    """Polyak-damped predictive-coding closed-loop forecasting strategy (v14.3 §7.4.A)."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg = cfg
        self.scaler_, self.backend_, self.stepper_, self.projector_, self.plan_, self.ridge_, self.rls_ = (None,) * 7
        self.w1_: np.ndarray | None = None
        self.b1_: np.ndarray | None = None
        self._last_state, self._last_z, self._clip_low, self._clip_high = (None,) * 4
        self.n_channels_: int = 0
        self._diagnostics: dict[str, Any] = {}

    def _step_and_project(self, state: ReservoirState, u_eff_d: np.ndarray) -> np.ndarray:
        assert self.stepper_ and self.projector_ and self.backend_ and self.plan_
        self.stepper_.step_frame(state, u_eff_d[:, None].astype(np.float32), k_sub=self.plan_.k_sub, sigma_noise=0.0)
        return self.backend_.to_numpy(self.projector_.project_with_backend(state.x, self.backend_))[:, 0].astype(np.float64)

    def fit(self, circuit: ExtractedCircuit, y: Any, X: Any | None, plan: ExecutionPlan, observers: tuple[TrainingObserver, ...] = ()) -> S4AForecastingStrategy:
        """Fit open-loop 1-step conditioning readout, Polyak-refine, and fit final readout."""
        del X
        _notify(observers, "on_fit_start", circuit, plan)
        _, d_ch, _, washout, t_post, scaler, u_scaled = _prepare_forecast_series(y)

        _, backend, encoder, stepper, projector = _build_base_pipeline(self.cfg, circuit, d_ch, plan)
        self.scaler_, self.backend_, self.stepper_, self.projector_, self.plan_, self.n_channels_ = scaler, backend, stepper, projector, plan, d_ch

        mid, half = 0.5 * (u_scaled.min(axis=1) + u_scaled.max(axis=1)), np.maximum(0.5 * np.ptp(u_scaled, axis=1), 1e-6)
        clip_low, clip_high = mid - 1.5 * half, mid + 1.5 * half
        self._clip_low, self._clip_high = clip_low, clip_high

        z_ol, _ = roll_closed_loop_forecast_series(
            stepper, projector, u_scaled, washout, np.zeros((d_ch, projector.d_proj)), np.zeros(d_ch), 0.0, k_sub=plan.k_sub,
        )
        r_init = rd.StreamingPrimalRidge(lambda0=self.cfg.readout.lambda0).fit(z_ol[:-1], u_scaled[:, washout + 1 :].T)
        w1, b1 = r_init.weights.copy(), r_init.bias.copy()

        gamma_fb = float(self.cfg.strategy.gamma_fb_forecast)
        for _ in range(int(self.cfg.strategy.k_refine)):
            z_cl, _ = roll_closed_loop_forecast_series(
                stepper, projector, u_scaled, washout, w1, b1, gamma_fb, k_sub=plan.k_sub, clip_low=clip_low, clip_high=clip_high,
            )
            r_new = rd.StreamingPrimalRidge(lambda0=self.cfg.readout.lambda0).fit(z_cl[:-1], u_scaled[:, washout + 1 :].T)
            w1, b1 = polyak_blend_weights(w1, b1, r_new.weights, r_new.bias, polyak_alpha=self.cfg.strategy.polyak_alpha)

        self.w1_, self.b1_ = w1, b1
        z_final, last_state = roll_closed_loop_forecast_series(
            stepper, projector, u_scaled, washout, w1, b1, gamma_fb, k_sub=plan.k_sub, clip_low=clip_low, clip_high=clip_high,
        )
        self._last_state, self._last_z = last_state, z_final[-1].copy()

        mode = self.cfg.task.forecast_mode
        self.ridge_, self.rls_ = _fit_forecast_readout(self.cfg, mode, z_final, u_scaled, washout, t_post, projector.d_proj, d_ch)
        self._diagnostics = {
            "forecast_mode": mode, "k_refine": int(self.cfg.strategy.k_refine),
            "gamma_fb_forecast": gamma_fb, "polyak_alpha": float(self.cfg.strategy.polyak_alpha),
            "n_train_steps": int(t_post), "n_injected": int(encoder.spec.n_injected),
        }
        _notify(observers, "on_fit_end", self._diagnostics)
        return self

    def predict(self, fh: Sequence[int], y_context: np.ndarray | None = None) -> np.ndarray:
        """Predict physical-scale closed-loop forecasts of shape (D, len(fh))."""
        if self.scaler_ is None or self.w1_ is None or self.b1_ is None or self._last_state is None or self._last_z is None or self.backend_ is None:
            raise BioCRRLError("S4AForecastingStrategy must be fitted before predict.")
        fh_arr = np.asarray(list(fh), dtype=np.int64)
        if fh_arr.size == 0 or int(fh_arr.min()) < 1:
            raise ValueError(f"Horizon fh must contain positive steps, got {fh_arr}.")
        gamma_fb = float(self.cfg.strategy.gamma_fb_forecast)
        if y_context is not None:
            ctx_scaled = np.asarray(self.scaler_.transform(_to_channel_time(y_context)), dtype=np.float64)
            z_ctx, st_roll = roll_closed_loop_forecast_series(
                self.stepper_, self.projector_, ctx_scaled, max(0, ctx_scaled.shape[1] - 1), self.w1_, self.b1_, gamma_fb,
                k_sub=self.plan_.k_sub, clip_low=self._clip_low, clip_high=self._clip_high,  # type: ignore[arg-type]
            )
            z_cur = z_ctx[-1]
        else:
            st_roll = ReservoirState(x=self.backend_.to_tensor(self.backend_.to_numpy(self._last_state.x), "float32"))
            z_cur = self._last_z.copy()

        if self.cfg.task.forecast_mode in ("direct", "mimo") and self.ridge_ is not None:
            pred_scaled = _predict_horizons(self.ridge_, z_cur, fh_arr, self.cfg.task.horizon, self.n_channels_)
        else:
            solver: Any = self.rls_ if self.rls_ is not None else self.ridge_
            max_h = int(fh_arr.max())
            preds_all = np.empty((self.n_channels_, max_h), dtype=np.float64)
            for h_idx in range(max_h):
                u_next = np.clip(np.asarray(solver.predict_raw(z_cur[None, :]), dtype=np.float64)[0], self._clip_low, self._clip_high)
                preds_all[:, h_idx] = u_next
                if h_idx + 1 < max_h:
                    u_hat_cond = np.clip(self.w1_ @ z_cur + self.b1_, self._clip_low, self._clip_high)
                    z_cur = self._step_and_project(st_roll, (1.0 - gamma_fb) * u_hat_cond)
            pred_scaled = preds_all[:, fh_arr - 1]
        return np.asarray(self.scaler_.inverse_transform(pred_scaled), dtype=np.float64)

    def predict_adaptive(self, y_stream: np.ndarray) -> dict[str, np.ndarray]:
        """Run prequential closed-loop predict -> update over physical stream (D, T)."""
        if self.scaler_ is None or self.w1_ is None or self.b1_ is None or self._last_state is None or self._last_z is None:
            raise BioCRRLError("S4AForecastingStrategy must be fitted before predict_adaptive.")
        y_dt = _to_channel_time(y_stream)
        u_stream = np.asarray(self.scaler_.transform(y_dt), dtype=np.float64)
        gamma_fb, z_cur = float(self.cfg.strategy.gamma_fb_forecast), self._last_z.copy()
        preds_scaled = np.empty_like(u_stream)
        for t in range(u_stream.shape[1]):
            y_t = u_stream[:, t]
            if self.rls_ is not None:
                preds_scaled[:, t] = self.rls_.update_step(z_cur, y_t)
            else:
                preds_scaled[:, t] = _predict_one_step(self.ridge_, z_cur, self.n_channels_)  # type: ignore[arg-type]
            u_hat = np.clip(self.w1_ @ z_cur + self.b1_, self._clip_low, self._clip_high)
            z_cur = self._step_and_project(self._last_state, y_t - gamma_fb * u_hat)
        self._last_z = z_cur.copy()
        return {"predictions": np.asarray(self.scaler_.inverse_transform(preds_scaled), dtype=np.float64), "targets": y_dt}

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
        """Export final readout weights and frozen conditioning predictor."""
        if self.w1_ is None or self.b1_ is None or (self.rls_ is None and self.ridge_ is None):
            raise BioCRRLError("S4AForecastingStrategy is not fitted.")
        solver: Any = self.rls_ if self.rls_ is not None else self.ridge_
        return {"weights": solver.weights.copy(), "bias": solver.bias.copy(), "w1": self.w1_.copy(), "b1": self.b1_.copy()}

    def get_diagnostics(self) -> dict[str, Any]:
        """Return fit diagnostics dictionary."""
        return dict(self._diagnostics)
