"""Tier 2C Strategy 2: Three-Factor Plasticity Classification & Forecasting (v14.3 §7.2)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

import biocrrl.preprocessing as prep
import biocrrl.readouts as rd
from biocrrl import rl
from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit, ReservoirState
from biocrrl.core.exceptions import BioCRRLError
from biocrrl.core.protocols import RewardOracle, TrainingObserver
from biocrrl.core.seeds import SeedRegistry
from biocrrl.reservoir import CopyOnWriteSynapses, ThreeFactorPlasticityEngine
from biocrrl.strategies import _shared as sh


class S2PlasticClassificationStrategy:
    """Three-factor dopamine-modulated classification with frozen W* ridge readout."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg = cfg
        self.classes_, self.solver_, self.stepper_, self.projector_, self.subset_, self.plan_ = (None,) * 6
        self.cow_synapses_: CopyOnWriteSynapses | None = None
        self.plasticity_engine_: ThreeFactorPlasticityEngine | None = None
        self._channel_is_mask, self.n_channels_, self._diagnostics = None, 0, {}

    def _eval_rls_accuracy(self, items: list[np.ndarray], idx: np.ndarray, y_enc: np.ndarray, rls: rd.PrecisionStabilisedRLS, w_view: Any) -> float:
        assert self.stepper_ and self.projector_ and self.plan_
        backend, correct = self.stepper_.backend, 0
        for sid in idx:
            u_i = items[int(sid)]
            wash_i, st = int(prep.compute_safe_washout(u_i.shape[1])), self.stepper_.init_state(1)
            z_sum = np.zeros(self.projector_.d_proj, dtype=np.float64)
            for t in range(u_i.shape[1]):
                self.stepper_.step_frame(st, u_i[:, t : t + 1].astype(np.float32), k_sub=self.plan_.k_sub, sigma_noise=0.0, w_sparse_override=w_view)
                if t >= wash_i:
                    z_sum += backend.to_numpy(self.projector_.project_with_backend(st.x, backend))[:, 0]
            z_bar = z_sum / float(max(1, u_i.shape[1] - wash_i))
            if int(np.argmax(rls.predict_raw(z_bar[None, :])[0])) == int(y_enc[int(sid)]):
                correct += 1
        return float(correct) / float(max(1, idx.size))

    def fit(self, circuit: ExtractedCircuit, X: Any, y: np.ndarray, plan: ExecutionPlan, observers: tuple[TrainingObserver, ...] = ()) -> S2PlasticClassificationStrategy:
        """Train three-factor plasticity across episodes, freeze W*, and fit dual ridge."""
        sh._notify(observers, "on_fit_start", circuit, plan)
        classes, y_enc, Y_onehot, items, ch_mask, n_ch = sh._prepare_classification_data(X, y, self.cfg, "S2")
        self._channel_is_mask, n_classes = ch_mask, int(classes.shape[0])

        seeds, backend, encoder, stepper, cow, engine, projector, eff_set, fell_back = sh._build_plastic_pipeline(self.cfg, circuit, n_ch, plan)
        subset = sh._resolve_output_subset(circuit, self.cfg, plan, encoder)
        self.classes_, self.stepper_, self.projector_, self.subset_, self.plan_, self.n_channels_ = classes, stepper, projector, subset, plan, n_ch
        self.cow_synapses_, self.plasticity_engine_ = cow, engine

        oracle = rl.build_classification_oracle(
            y_enc, n_classes=n_classes, c_wait=0.0, r_floor=1.0, gamma_time=0.0, r_max=self.cfg.strategy.r_max,
            permutation_control=self.cfg.strategy.permutation_control, seed=seeds.int_seed("plastic"),
        )
        rls = rd.PrecisionStabilisedRLS(projector.d_proj, n_classes, self.cfg.readout.lambda_rls, self.cfg.readout.lambda_reg)
        n_warm = min(len(items), int(self.cfg.readout.rls_warmup_steps))
        warm_plan = ExecutionPlan(plan.backend, plan.device, min(plan.batch_size, n_warm), plan.k_sub, "float32", "projected_mean")
        rls.fit_warmup_scaler(sh._harvest_pooled_with_sparse(stepper, items[:n_warm], warm_plan, projector, None, cow.sparse_view()))

        train_idx, val_idx, _ = prep.resolve_ppo_holdout_split(y_enc, seed=self.cfg.seed)
        n_epochs = min(int(self.cfg.plasticity.max_epochs), max(1, int(np.ceil(2000.0 / max(1, len(items))))))
        ep_rng, noise_rng = np.random.default_rng(seeds.int_seed("plastic") + 1), seeds.numpy_rng("noise")
        best_val, no_improve, best_vals, ep_step = -1.0, 0, cow.plastic_values_numpy(), 0

        for _ in range(n_epochs):
            for sid in ep_rng.permutation(train_idx):
                u_i = items[int(sid)]
                t_len = int(u_i.shape[1])
                wash_i = int(prep.compute_safe_washout(t_len))
                t_eff_i = max(1, t_len - wash_i)
                state = stepper.init_state(1, n_plastic_edges=cow.n_plastic_edges)
                x_sum, z_sum = np.zeros(circuit.n_neurons, dtype=np.float64), np.zeros(projector.d_proj, dtype=np.float64)
                tau_e_ep, w_view = max(float(self.cfg.plasticity.tau_e), float(t_eff_i // 2)), cow.sparse_view()
                for t in range(t_len):
                    stepper.step_frame(state, u_i[:, t : t + 1].astype(np.float32), k_sub=plan.k_sub, sigma_noise=self.cfg.reservoir.sigma_noise, w_sparse_override=w_view, noise_rng=noise_rng)
                    if t >= wash_i:
                        engine.accumulate_eligibility(state, tau_e=tau_e_ep, continuous_baseline=False)
                        x_sum += backend.to_numpy(state.x)[:, 0]
                        z_sum += backend.to_numpy(projector.project_with_backend(state.x, backend))[:, 0]
                x_ep_mean, z_bar = (x_sum / float(t_eff_i)).astype(np.float32), z_sum / float(t_eff_i)
                y_hat = np.asarray(rls.predict_raw(z_bar[None, :]), dtype=np.float64)
                if self.cfg.plasticity.reward_type == "brier":
                    r_i = float(oracle.score_brier([int(sid)], sh._softmax(y_hat))[0])
                else:
                    r_i = float(oracle.score_stopping([int(sid)], [int(np.argmax(y_hat[0]))], [1.0])[0])
                delta_i = float(engine.compute_dopamine_surprise(r_i)[0])
                elig_1d = backend.to_numpy(state.eligibility)[:, 0] if state.eligibility is not None else np.empty(0, dtype=np.float32)
                engine.step_synapses(elig_1d, delta_i, online=False, x_nb_col=x_ep_mean)
                engine.update_episodic_baseline(x_ep_mean)
                if self.cfg.plasticity.use_online_rls:
                    rls.update_step(z_bar, Y_onehot[int(sid)])
                ep_step += 1
                sh._notify(observers, "on_step_end", ep_step, {"reward": r_i, "delta": delta_i, "r_bar": float(engine.learner_state.r_bar)}, cow)
            if val_idx is not None:
                val_acc = self._eval_rls_accuracy(items, val_idx, y_enc, rls, cow.sparse_view())
                if val_acc > best_val + 1e-6:
                    best_val, best_vals, no_improve = val_acc, cow.plastic_values_numpy(), 0
                else:
                    no_improve += 1
                    if no_improve >= int(self.cfg.plasticity.patience_epochs):
                        break

        if val_idx is not None:
            cow.load_plastic_values(best_vals)

        X_feat = sh._harvest_pooled_with_sparse(stepper, items, plan, projector, subset, cow.sparse_view())
        omega = rd.compute_balanced_omega_weights(y_enc) if self.cfg.readout.class_weight == "balanced" else None
        split_plan = prep.resolve_inner_cv_splits(y_enc, seed=self.cfg.seed)
        solver, beta = sh._fit_ridge_and_beta(X_feat, Y_onehot, y_enc, omega, split_plan, self.cfg, plan.gram_chunk_cols, use_cv=self.cfg.readout.use_cv)
        self.solver_ = solver
        self._diagnostics = {
            "train_accuracy": float(np.mean(np.argmax(solver.predict_raw(X_feat), axis=-1) == y_enc)),
            "effective_plastic_set": eff_set, "fell_back": fell_back, "n_plastic_updates": int(engine.learner_state.n_updates),
            "r_bar": float(engine.learner_state.r_bar), "oracle_audit": oracle.audit_log, "temperature_beta": float(beta), "chosen_lambda0": float(solver.lambda0),
        }
        sh._notify(observers, "on_fit_end", self._diagnostics)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities of shape (M, C) using frozen W*."""
        if self.solver_ is None or self.stepper_ is None or self.plan_ is None or self.cow_synapses_ is None:
            raise BioCRRLError("S2PlasticClassificationStrategy must be fitted before predict_proba.")
        X_imp, _ = prep.impute_missing_temporal(X, append_observed_mask=self.cfg.input.append_observed_mask)
        items = prep.normalize_input_collection(prep.znormalise_series(X_imp, channel_is_mask=self._channel_is_mask))
        X_feat = sh._harvest_pooled_with_sparse(self.stepper_, items, self.plan_, self.projector_, self.subset_, self.cow_synapses_.sparse_view())
        return np.asarray(self.solver_.predict_proba(X_feat), dtype=np.float64)

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels of shape (M,)."""
        if self.classes_ is None:
            raise BioCRRLError("S2PlasticClassificationStrategy must be fitted before predict.")
        return self.classes_[np.argmax(self.predict_proba(X), axis=-1)]

    def predict_early(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return full-horizon predictions and tau = 1.0."""
        y_pred = self.predict(X)
        return y_pred, np.ones(len(y_pred), dtype=np.float32)

    def export_state(self) -> dict[str, Any]:
        """Export readout weights, classes, and plastic synapse values."""
        if self.solver_ is None or self.classes_ is None or self.cow_synapses_ is None:
            raise BioCRRLError("S2PlasticClassificationStrategy is not fitted.")
        return {"weights": self.solver_.weights.copy(), "bias": self.solver_.bias.copy(), "temperature": float(self.solver_.temperature), "classes": self.classes_.copy(), "plastic_values": self.cow_synapses_.plastic_values_numpy()}

    def get_diagnostics(self) -> dict[str, Any]:
        """Return fit diagnostics dictionary."""
        return dict(self._diagnostics)


class S2PlasticForecastingStrategy:
    """Three-factor plasticity forecasting under Protocol A (stationary) or B (streaming)."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg = cfg
        self.scaler_, self.backend_, self.stepper_, self.projector_, self.plan_, self.ridge_, self.rls_ = (None,) * 7
        self.cow_synapses_: CopyOnWriteSynapses | None = None
        self.plasticity_engine_: ThreeFactorPlasticityEngine | None = None
        self._last_state, self._last_z, self._clip_low, self._clip_high = (None,) * 4
        self._observers: tuple[TrainingObserver, ...] = ()
        self._stream_step, self.n_channels_, self._diagnostics = 0, 0, {}

    def _step_and_project(self, state: ReservoirState, u_vec: np.ndarray, w_view: Any) -> np.ndarray:
        assert self.stepper_ and self.projector_ and self.backend_ and self.plan_
        self.stepper_.step_frame(state, u_vec[:, None].astype(np.float32), k_sub=self.plan_.k_sub, sigma_noise=0.0, w_sparse_override=w_view)
        return self.backend_.to_numpy(self.projector_.project_with_backend(state.x, self.backend_))[:, 0]

    def _roll_frozen(self, u_scaled: np.ndarray, washout: int, w_view: Any, sigma_in: float = 0.0, noise_rng: Any = None) -> tuple[np.ndarray, ReservoirState]:
        assert self.stepper_ and self.projector_
        st = self.stepper_.init_state(1, n_plastic_edges=(self.cow_synapses_.n_plastic_edges if self.cow_synapses_ else 0))
        Z = np.empty((max(0, u_scaled.shape[1] - washout), self.projector_.d_proj), dtype=np.float64)
        for t in range(u_scaled.shape[1]):
            u_t = u_scaled[:, t].astype(np.float32)
            if sigma_in > 0.0 and noise_rng is not None:
                u_t = u_t + (sigma_in * noise_rng.standard_normal(u_scaled.shape[0])).astype(np.float32)
            z_t = self._step_and_project(st, u_t, w_view)
            if t >= washout:
                Z[t - washout] = z_t
        return Z, st

    def _run_online_stream(
        self, u_stream: np.ndarray, state: ReservoirState, z_cur: np.ndarray, oracle: RewardOracle,
        observers: tuple[TrainingObserver, ...], start_t: int = 0, online: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.rls_ and self.plasticity_engine_ and self.cow_synapses_ and self.backend_ and self.stepper_ and self.projector_ and self.plan_
        preds = np.empty_like(u_stream)
        # Seeded by stream position: successive calls draw new noise, and a reloaded model repeats the same draws.
        noise_rng = np.random.default_rng([SeedRegistry(self.cfg.seed).int_seed("noise"), self._stream_step])
        needs_x = self.cfg.plasticity.dan_routing == "compartment"
        for t in range(start_t, u_stream.shape[1]):
            y_t = u_stream[:, t]
            y_hat = np.asarray(self.rls_.predict_raw(z_cur[None, :]), dtype=np.float64)[0]
            preds[:, t] = y_hat
            r_t = sh._score_online_step(oracle, self.plasticity_engine_, t, y_t, y_hat)
            delta_t = float(self.plasticity_engine_.compute_dopamine_surprise(r_t)[0])
            elig_1d = self.backend_.to_numpy(state.eligibility)[:, 0] if state.eligibility is not None else np.empty(0, dtype=np.float32)
            self.plasticity_engine_.step_synapses(elig_1d, delta_t, online=online, x_nb_col=self.backend_.to_numpy(state.x)[:, 0] if needs_x else None)
            self.rls_.update_step(z_cur, y_t)
            self.stepper_.step_frame(
                state, y_t[:, None].astype(np.float32), k_sub=self.plan_.k_sub, sigma_noise=self.cfg.reservoir.sigma_noise,
                w_sparse_override=self.cow_synapses_.sparse_view(), noise_rng=noise_rng,
            )
            self.plasticity_engine_.accumulate_eligibility(state, tau_e=self.cfg.plasticity.tau_e, continuous_baseline=True)
            z_cur = self.backend_.to_numpy(self.projector_.project_with_backend(state.x, self.backend_))[:, 0].astype(np.float64)
            self._stream_step += 1
            sh._notify(observers, "on_step_end", self._stream_step, {"reward": r_t, "delta": delta_t, "mse": float(np.mean((y_t - y_hat) ** 2))}, self.cow_synapses_)
        return preds, z_cur

    def fit(self, circuit: ExtractedCircuit, y: Any, X: Any | None, plan: ExecutionPlan, observers: tuple[TrainingObserver, ...] = ()) -> S2PlasticForecastingStrategy:
        """Fit Protocol A stationary plastic+ridge or Protocol B continuous online stream."""
        del X
        sh._notify(observers, "on_fit_start", circuit, plan)
        _, d_ch, t_len, washout, t_post, scaler, u_scaled = sh._prepare_forecast_series(y)

        seeds, backend, _, stepper, cow, engine, projector, eff_set, fell_back = sh._build_plastic_pipeline(self.cfg, circuit, d_ch, plan)
        self.scaler_, self.backend_, self.stepper_, self.projector_, self.plan_, self.n_channels_ = scaler, backend, stepper, projector, plan, d_ch
        self.cow_synapses_, self.plasticity_engine_, self.ridge_, self.rls_ = cow, engine, None, None
        oracle = sh._build_forecast_oracle(self.cfg, u_scaled, seeds.int_seed("plastic"))
        self._clip_low, self._clip_high, self._observers, self._stream_step = None, None, observers, 0

        rls = rd.PrecisionStabilisedRLS(projector.d_proj, d_ch, self.cfg.readout.lambda_rls, self.cfg.readout.lambda_reg)
        z_warm, _ = self._roll_frozen(u_scaled[:, : min(t_len, washout + min(self.cfg.readout.rls_warmup_steps, max(4, t_post)))], washout, cow.sparse_view())
        rls.fit_warmup_scaler(z_warm)
        self.rls_ = rls

        state, z_cur = sh._init_plastic_stream_state(stepper, backend, projector, cow, engine, u_scaled, washout, plan, self.cfg)
        if self.cfg.task.protocol == "B":
            sh._notify(observers, "on_step_end", 0, {"reward": 0.0, "delta": 0.0, "mse": 0.0}, cow)
            _, z_end = self._run_online_stream(u_scaled, state, z_cur, oracle, observers, start_t=washout + 1, online=True)
            self._last_state, self._last_z = state, z_end.copy()
        else:
            self._run_online_stream(u_scaled, state, z_cur, oracle, (), start_t=washout + 1, online=False)
            mode = self.cfg.task.forecast_mode
            sigma_in = float(self.cfg.reservoir.sigma_in_noise) if mode == "recursive" else 0.0
            Z, st_frozen = self._roll_frozen(u_scaled, washout, cow.sparse_view(), sigma_in=sigma_in, noise_rng=(seeds.numpy_rng("noise") if sigma_in > 0.0 else None))
            self._last_state, self._last_z = st_frozen, Z[-1].copy()
            self.ridge_, self.rls_ = sh._fit_forecast_readout(self.cfg, mode, Z, u_scaled, washout, t_post, projector.d_proj, d_ch)
            if mode == "recursive":
                mid, half = 0.5 * (u_scaled.min(axis=1) + u_scaled.max(axis=1)), np.maximum(0.5 * np.ptp(u_scaled, axis=1), 1e-6)
                self._clip_low, self._clip_high = mid - 1.5 * half, mid + 1.5 * half

        self._diagnostics = {"protocol": self.cfg.task.protocol, "forecast_mode": self.cfg.task.forecast_mode, "effective_plastic_set": eff_set, "fell_back": fell_back, "n_plastic_updates": int(engine.learner_state.n_updates), "n_train_steps": int(t_post), "oracle_audit": oracle.audit_log}
        sh._notify(observers, "on_fit_end", self._diagnostics)
        return self

    def predict(self, fh: Sequence[int], y_context: np.ndarray | None = None) -> np.ndarray:
        """Predict physical-scale forecasts of shape (D, len(fh))."""
        if self.scaler_ is None or self._last_state is None or self._last_z is None or self.cow_synapses_ is None or self.backend_ is None:
            raise BioCRRLError("S2PlasticForecastingStrategy must be fitted before predict.")
        fh_arr = np.asarray(list(fh), dtype=np.int64)
        if fh_arr.size == 0 or int(fh_arr.min()) < 1:
            raise ValueError(f"Horizon fh must contain positive steps, got {fh_arr}.")
        w_view = self.cow_synapses_.sparse_view()
        if y_context is not None:
            ctx_scaled = np.asarray(self.scaler_.transform(sh._to_channel_time(y_context)), dtype=np.float64)
            z_ctx, st_roll = self._roll_frozen(ctx_scaled, max(0, ctx_scaled.shape[1] - 1), w_view)
            z_cur = z_ctx[-1]
        else:
            st_roll, z_cur = ReservoirState(x=self.backend_.to_tensor(self.backend_.to_numpy(self._last_state.x), "float32")), self._last_z.copy()

        if self.cfg.task.forecast_mode in ("direct", "mimo") and self.ridge_ is not None:
            pred_scaled = sh._predict_horizons(self.ridge_, z_cur, fh_arr, self.cfg.task.horizon, self.n_channels_)
        else:
            solver: Any = self.rls_ if self.rls_ is not None else self.ridge_
            max_h = int(fh_arr.max())
            preds_all = np.empty((self.n_channels_, max_h), dtype=np.float64)
            for h_idx in range(max_h):
                u_next = np.asarray(solver.predict_raw(z_cur[None, :]), dtype=np.float64)[0]
                if self._clip_low is not None and self._clip_high is not None:
                    u_next = np.clip(u_next, self._clip_low, self._clip_high)
                preds_all[:, h_idx] = u_next
                if h_idx + 1 < max_h:
                    z_cur = self._step_and_project(st_roll, u_next, w_view)
            pred_scaled = preds_all[:, fh_arr - 1]
        return np.asarray(self.scaler_.inverse_transform(pred_scaled), dtype=np.float64)

    def predict_adaptive(self, y_stream: np.ndarray) -> dict[str, np.ndarray]:
        """Run prequential predict -> update over physical stream y_stream (D, T)."""
        if self.scaler_ is None or self._last_state is None or self._last_z is None or self.cow_synapses_ is None:
            raise BioCRRLError("S2PlasticForecastingStrategy must be fitted before predict_adaptive.")
        y_dt = sh._to_channel_time(y_stream)
        u_stream = np.asarray(self.scaler_.transform(y_dt), dtype=np.float64)
        if self.cfg.task.protocol == "B" and self.rls_ is not None:
            # Offsetting by the stream position gives successive calls different permutation draws.
            oracle = sh._build_forecast_oracle(self.cfg, u_stream, SeedRegistry(self.cfg.seed).int_seed("plastic") + self._stream_step)
            preds_scaled, z_end = self._run_online_stream(u_stream, self._last_state, self._last_z, oracle, self._observers, start_t=0, online=True)
        else:
            preds_scaled, z_end, w_view = np.empty_like(u_stream), self._last_z.copy(), self.cow_synapses_.sparse_view()
            for t in range(u_stream.shape[1]):
                if self.rls_ is not None:
                    preds_scaled[:, t] = self.rls_.update_step(z_end, u_stream[:, t])
                else:
                    preds_scaled[:, t] = sh._predict_one_step(self.ridge_, z_end, self.n_channels_)  # type: ignore[arg-type]
                z_end = self._step_and_project(self._last_state, u_stream[:, t], w_view)
        self._last_z = z_end.copy()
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
        """Export readout weights and plastic synapse values."""
        if self.cow_synapses_ is None or (self.rls_ is None and self.ridge_ is None):
            raise BioCRRLError("S2PlasticForecastingStrategy is not fitted.")
        solver: Any = self.rls_ if self.rls_ is not None else self.ridge_
        return {"weights": solver.weights.copy(), "bias": solver.bias.copy(), "plastic_values": self.cow_synapses_.plastic_values_numpy(), "protocol": self.cfg.task.protocol}

    def get_diagnostics(self) -> dict[str, Any]:
        """Return fit diagnostics dictionary."""
        return dict(self._diagnostics)
