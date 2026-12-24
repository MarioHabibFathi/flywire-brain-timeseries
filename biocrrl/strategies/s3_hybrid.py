"""Tier 2C Strategy 3: Rollout-Synchronised Hybrid RL + Plasticity (v14.3 §7.3)."""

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
from biocrrl.core.protocols import TrainingObserver
from biocrrl.reservoir import CopyOnWriteSynapses
from biocrrl.strategies._shared import (
    _build_forecast_oracle,
    _build_plastic_pipeline,
    _early_items,
    _early_normaliser,
    _harvest_cache_with_sparse,
    _init_plastic_stream_state,
    _notify,
    _prepare_classification_data,
    _prepare_forecast_series,
    _score_online_step,
    _to_channel_time,
)


class S3HybridClassificationStrategy:
    """Rollout-synchronised live co-adaptation of PPO stopping + three-factor plasticity."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg = cfg
        self.classes_, self.stepper_, self.projector_, self.plan_, self.actor_critic_ = (None,) * 5
        self.cow_synapses_: CopyOnWriteSynapses | None = None
        self._channel_is_mask: np.ndarray | None = None
        self.n_channels_: int = 0
        self._diagnostics: dict[str, Any] = {}

    def _harvest_cache(self, X: Any) -> rl.JaggedTrajectoryCache:
        if self.stepper_ is None or self.projector_ is None or self.plan_ is None or self.cow_synapses_ is None:
            raise BioCRRLError("S3HybridClassificationStrategy must be fitted first.")
        items = _early_items(X, self.cfg, self.n_channels_)
        return _harvest_cache_with_sparse(self.stepper_, self.projector_, items, self.plan_.batch_size, self.plan_.k_sub, self.cow_synapses_.sparse_view())

    def fit(self, circuit: ExtractedCircuit, X: Any, y: np.ndarray, plan: ExecutionPlan, observers: tuple[TrainingObserver, ...] = ()) -> S3HybridClassificationStrategy:
        """Run rollout-synchronised PPO + three-factor plasticity, then freeze W* and policy."""
        _notify(observers, "on_fit_start", circuit, plan)
        classes, y_enc, _, items, ch_mask, n_ch = _prepare_classification_data(X, y, self.cfg, "S3", _early_normaliser(self.cfg))
        self._channel_is_mask = ch_mask
        n_classes = int(classes.shape[0])

        seeds, _, encoder, stepper, cow, engine, projector, eff_set, fell_back = _build_plastic_pipeline(self.cfg, circuit, n_ch, plan)
        self.classes_, self.stepper_, self.projector_, self.plan_, self.n_channels_, self.cow_synapses_ = classes, stepper, projector, plan, n_ch, cow

        washouts = np.array([int(prep.compute_safe_washout(arr.shape[1])) for arr in items], dtype=np.int32)
        t_eff = np.array([arr.shape[1] for arr in items], dtype=np.int32) - washouts
        train_idx = np.arange(len(items), dtype=np.int64)  # No validation callback here, so holding data out would waste it.
        ppo_seed = seeds.int_seed("ppo")

        oracle = rl.build_classification_oracle(
            y_enc, n_classes=n_classes, t_eff=t_eff, c_wait=self.cfg.strategy.c_wait, r_floor=self.cfg.strategy.r_floor,
            gamma_time=self.cfg.strategy.gamma_time, r_max=self.cfg.strategy.r_max, permutation_control=self.cfg.strategy.permutation_control, seed=ppo_seed,
        )
        env = rl.LiveStoppingBatchEnv(
            items, washouts, stepper, projector, cow, engine, oracle, n_classes=n_classes,
            allowed_seq_ids=train_idx, n_envs=min(self.cfg.ppo.n_envs, max(4, int(train_idx.size))), k_sub=plan.k_sub, seed=ppo_seed + 1,
        )
        actor_critic = rl.DualBackendActorCritic(env.obs_dim, n_classes + 1, self.cfg.ppo.hidden_dim, plan.backend, plan.device, ppo_seed + 2)
        ppo = rl.ActionMaskedPPO(actor_critic, self.cfg.ppo, backend=plan.backend, seed=ppo_seed + 3)
        budget = min(int(self.cfg.ppo.max_steps), int(100 * np.sum(t_eff[train_idx])))
        summary = rl.run_s3_hybrid_coadaptation(ppo, env, total_steps=max(1, budget), observers=observers)
        self.actor_critic_ = actor_critic

        cache = _harvest_cache_with_sparse(stepper, projector, items, plan.batch_size, plan.k_sub, cow.sparse_view())
        tr_pred, _, tr_early = rl.evaluate_stopping_policy_greedy(cache, n_classes, actor_critic.greedy_actions)
        self._diagnostics = {
            "train_accuracy": float(np.mean(tr_pred == y_enc)), "mean_train_earliness": float(np.mean(tr_early)),
            "effective_plastic_set": eff_set, "fell_back": fell_back, "split_reason": "no_holdout",
            "ppo_updates": int(summary["updates"]), "env_steps": int(summary["env_steps"]),
            "plastic_updates": int(summary["plastic_updates"]), "policy_kl_shifts": list(summary["policy_kl_shifts"]),
            "n_injected": int(encoder.spec.n_injected), "oracle_audit": oracle.audit_log,
        }
        _notify(observers, "on_fit_end", self._diagnostics)
        return self

    def predict_early(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Predict decoded classes and earliness using frozen W* and frozen policy."""
        if self.actor_critic_ is None or self.classes_ is None:
            raise BioCRRLError("S3HybridClassificationStrategy must be fitted before predict_early.")
        cache = self._harvest_cache(X)
        pred_cls, _, full_early = rl.evaluate_stopping_policy_greedy(cache, int(self.classes_.shape[0]), self.actor_critic_.greedy_actions)
        return self.classes_[pred_cls], full_early

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels."""
        return self.predict_early(X)[0]

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return masked commit-head probabilities at stopping time."""
        if self.actor_critic_ is None or self.classes_ is None:
            raise BioCRRLError("S3HybridClassificationStrategy must be fitted before predict_proba.")
        n_classes = int(self.classes_.shape[0])
        cache = self._harvest_cache(X)
        _, tau_stop, _ = rl.evaluate_stopping_policy_greedy(cache, n_classes, self.actor_critic_.greedy_actions)
        cur = np.rint(tau_stop * np.maximum(1, cache.t_eff - 1)).astype(np.int64)
        obs_stop, _ = cache.gather_obs(np.arange(cache.n_sequences, dtype=np.int64), cur)
        mask = np.zeros((cache.n_sequences, n_classes + 1), dtype=bool)
        mask[:, :n_classes] = True
        return self.actor_critic_.action_probs(obs_stop, mask)[:, :n_classes].astype(np.float64)

    def export_state(self) -> dict[str, Any]:
        """Export actor-critic weights, classes, and plastic synapse values."""
        if self.actor_critic_ is None or self.classes_ is None or self.cow_synapses_ is None:
            raise BioCRRLError("S3HybridClassificationStrategy is not fitted.")
        return {**self.actor_critic_.export_weights_numpy(), "classes": self.classes_.copy(), "plastic_values": self.cow_synapses_.plastic_values_numpy()}

    def get_diagnostics(self) -> dict[str, Any]:
        """Return fit diagnostics dictionary."""
        return dict(self._diagnostics)


class S3HybridForecastingStrategy:
    """Plastic pre-adaptation + frozen W* 1-step ridge + SMDP PPO horizon selector."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg = cfg
        self.scaler_, self.backend_, self.stepper_, self.projector_, self.plan_ = (None,) * 5
        self.cow_synapses_: CopyOnWriteSynapses | None = None
        self.ridge_, self.actor_critic_, self._last_state, self._last_z, self._clip_low, self._clip_high = (None,) * 6
        self.horizons_: tuple[int, ...] = (1,)
        self.n_channels_: int = 0
        self._diagnostics: dict[str, Any] = {}

    def _clone_state(self, state: ReservoirState) -> ReservoirState:
        assert self.backend_ is not None
        return ReservoirState(x=self.backend_.to_tensor(np.ascontiguousarray(self.backend_.to_numpy(state.x), dtype=np.float32), "float32"))

    def _step_and_project(self, state: ReservoirState, u_vec: np.ndarray, w_view: Any) -> np.ndarray:
        assert self.stepper_ and self.projector_ and self.backend_ and self.plan_
        self.stepper_.step_frame(state, u_vec[:, None].astype(np.float32), k_sub=self.plan_.k_sub, sigma_noise=0.0, w_sparse_override=w_view)
        return self.backend_.to_numpy(self.projector_.project_with_backend(state.x, self.backend_))[:, 0]

    def _roll_and_capture(self, u_scaled: np.ndarray, washout: int, w_view: Any) -> tuple[np.ndarray, np.ndarray, ReservoirState]:
        assert self.stepper_ and self.projector_ and self.backend_
        t_len = int(u_scaled.shape[1])
        t_post = t_len - washout
        st = self.stepper_.init_state(1)
        Z = np.empty((t_post, self.projector_.d_proj), dtype=np.float32)
        X_st = np.empty((self.stepper_.circuit.n_neurons, max(0, t_post - 1)), dtype=np.float32)
        for t in range(t_len):
            z_t = self._step_and_project(st, u_scaled[:, t].astype(np.float32), w_view)
            if t >= washout:
                idx = t - washout
                Z[idx] = z_t
                if idx < t_post - 1:
                    X_st[:, idx] = self.backend_.to_numpy(st.x)[:, 0]
        return Z, X_st, st

    def _roll_closed_loop(self, state: ReservoirState, z_cur: np.ndarray, horizon: int, w_view: Any) -> np.ndarray:
        assert self.ridge_ is not None
        preds = np.empty((self.n_channels_, horizon), dtype=np.float64)
        z_f64 = z_cur.astype(np.float64, copy=True)
        for step in range(horizon):
            u_next = np.asarray(self.ridge_.predict_raw(z_f64[None, :]), dtype=np.float64)[0]
            if self._clip_low is not None and self._clip_high is not None:
                u_next = np.clip(u_next, self._clip_low, self._clip_high)
            preds[:, step] = u_next
            if step + 1 < horizon:
                z_f64 = self._step_and_project(state, u_next, w_view).astype(np.float64)
        return preds

    def fit(self, circuit: ExtractedCircuit, y: Any, X: Any | None, plan: ExecutionPlan, observers: tuple[TrainingObserver, ...] = ()) -> S3HybridForecastingStrategy:
        """Pre-adapt synapses, freeze W*, fit 1-step ridge + SMDP PPO horizon selector."""
        del X
        _notify(observers, "on_fit_start", circuit, plan)
        _, d_ch, t_len, washout, t_post, scaler, u_scaled = _prepare_forecast_series(y)

        seeds, backend, encoder, stepper, cow, engine, projector, eff_set, fell_back = _build_plastic_pipeline(self.cfg, circuit, d_ch, plan)
        self.scaler_, self.backend_, self.stepper_, self.projector_, self.plan_, self.n_channels_, self.cow_synapses_ = scaler, backend, stepper, projector, plan, d_ch, cow

        ppo_seed = seeds.int_seed("ppo")
        oracle = _build_forecast_oracle(self.cfg, u_scaled, ppo_seed)

        rls = rd.PrecisionStabilisedRLS(projector.d_proj, d_ch, self.cfg.readout.lambda_rls, self.cfg.readout.lambda_reg)
        z_warm, _, _ = self._roll_and_capture(u_scaled[:, : min(t_len, washout + min(self.cfg.readout.rls_warmup_steps, max(4, t_post)))], washout, cow.sparse_view())
        rls.fit_warmup_scaler(z_warm)
        st, z_cur = _init_plastic_stream_state(stepper, backend, projector, cow, engine, u_scaled, washout, plan, self.cfg)
        for t in range(washout + 1, t_len):
            y_t = u_scaled[:, t]
            y_hat = np.asarray(rls.predict_raw(z_cur[None, :]), dtype=np.float64)[0]
            delta_t = float(engine.compute_dopamine_surprise(_score_online_step(oracle, engine, t, y_t, y_hat))[0])
            elig_1d = backend.to_numpy(st.eligibility)[:, 0] if st.eligibility is not None else np.empty(0, dtype=np.float32)
            engine.step_synapses(elig_1d, delta_t, online=True)
            rls.update_step(z_cur, y_t)
            z_cur = self._step_and_project(st, y_t, cow.sparse_view()).astype(np.float64)
            engine.accumulate_eligibility(st, tau_e=self.cfg.plasticity.tau_e, continuous_baseline=True)

        w_frozen = cow.sparse_view()
        Z, X_st, last_state = self._roll_and_capture(u_scaled, washout, w_frozen)
        self._last_state, self._last_z = last_state, Z[-1].copy()
        self.ridge_ = rd.StreamingPrimalRidge(lambda0=self.cfg.readout.lambda0).fit(Z[:-1].astype(np.float64), u_scaled[:, washout + 1 :].T)
        mid, half = 0.5 * (u_scaled.min(axis=1) + u_scaled.max(axis=1)), np.maximum(0.5 * np.ptp(u_scaled, axis=1), 1e-6)
        self._clip_low, self._clip_high = mid - 1.5 * half, mid + 1.5 * half
        horizons = tuple(sorted({1, *(int(h) for h in self.cfg.strategy.smdp_horizons if int(h) >= 1)}))
        self.horizons_ = horizons

        n_dec, bs, max_h = int(Z.shape[0] - 1), max(1, int(plan.batch_size)), max(horizons)
        precomp = np.empty((n_dec, d_ch, max_h), dtype=np.float64)
        for b0 in range(0, n_dec, bs):
            b1 = min(b0 + bs, n_dec)
            st_b = ReservoirState(x=backend.to_tensor(np.ascontiguousarray(X_st[:, b0:b1], dtype=np.float32), "float32"))
            zb = Z[b0:b1].astype(np.float64)
            for h_idx in range(max_h):
                u_n = np.clip(np.asarray(self.ridge_.predict_raw(zb), dtype=np.float64), self._clip_low, self._clip_high)
                precomp[b0:b1, :, h_idx] = u_n
                if h_idx + 1 < max_h:
                    stepper.step_frame(st_b, np.ascontiguousarray(u_n.T, dtype=np.float32), k_sub=plan.k_sub, sigma_noise=0.0, w_sparse_override=w_frozen)
                    zb = np.asarray(backend.to_numpy(projector.project_with_backend(st_b.x, backend)).T, dtype=np.float64)

        env = rl.SMDPForecastBatchEnv(Z[:-1], precomp, oracle, horizons, washout, min(self.cfg.ppo.n_envs, max(4, n_dec // 2)), ppo_seed)
        ac = rl.DualBackendActorCritic(env.obs_dim, len(horizons), self.cfg.ppo.hidden_dim, plan.backend, plan.device, ppo_seed + 1)
        summary = rl.ActionMaskedPPO(ac, self.cfg.ppo.model_copy(update={"gamma": float(self.cfg.strategy.gamma_f)}), backend=plan.backend, seed=ppo_seed + 2).train(
            env, total_steps=min(int(self.cfg.ppo.max_steps), max(128, 25 * n_dec)), observers=observers
        )
        self.actor_critic_ = ac
        self._diagnostics = {
            "effective_plastic_set": eff_set, "fell_back": fell_back, "plastic_updates": int(engine.learner_state.n_updates),
            "ppo_updates": int(summary["updates"]), "env_steps": int(summary["env_steps"]), "n_injected": int(encoder.spec.n_injected), "oracle_audit": oracle.audit_log,
        }
        _notify(observers, "on_fit_end", self._diagnostics)
        return self

    def predict(self, fh: Sequence[int], y_context: np.ndarray | None = None) -> np.ndarray:
        """Predict physical-scale closed-loop forecasts of shape (D, len(fh))."""
        if self.scaler_ is None or self.ridge_ is None or self._last_state is None or self._last_z is None or self.cow_synapses_ is None:
            raise BioCRRLError("S3HybridForecastingStrategy must be fitted before predict.")
        fh_arr = np.asarray(list(fh), dtype=np.int64)
        if fh_arr.size == 0 or int(fh_arr.min()) < 1:
            raise ValueError(f"Horizon fh must contain positive steps, got {fh_arr}.")
        w_frozen = self.cow_synapses_.sparse_view()
        if y_context is not None:
            ctx_scaled = np.asarray(self.scaler_.transform(_to_channel_time(y_context)), dtype=np.float64)
            z_c, _, st_roll = self._roll_and_capture(ctx_scaled, max(0, ctx_scaled.shape[1] - 1), w_frozen)
            z_cur = z_c[-1]
        else:
            st_roll, z_cur = self._clone_state(self._last_state), self._last_z
        return np.asarray(self.scaler_.inverse_transform(self._roll_closed_loop(st_roll, z_cur, int(fh_arr.max()), w_frozen)[:, fh_arr - 1]), dtype=np.float64)

    def predict_adaptive(self, y_stream: np.ndarray) -> dict[str, np.ndarray]:
        """Run adaptive SMDP horizon-selection forecasting over physical stream y_stream (D, T)."""
        if self.scaler_ is None or self.ridge_ is None or self.actor_critic_ is None or self._last_state is None or self._last_z is None or self.cow_synapses_ is None:
            raise BioCRRLError("S3HybridForecastingStrategy must be fitted before predict_adaptive.")
        y_dt = _to_channel_time(y_stream)
        u_stream = np.asarray(self.scaler_.transform(y_dt), dtype=np.float64)
        t_stream, horizons_arr, w_frozen = int(u_stream.shape[1]), np.asarray(self.horizons_, dtype=np.int64), self.cow_synapses_.sparse_view()
        preds_scaled, selected_h, st, z_cur, t = np.empty_like(u_stream), [], self._clone_state(self._last_state), self._last_z.astype(np.float32, copy=True), 0
        while t < t_stream:
            rem = t_stream - t
            obs = np.concatenate([z_cur, [np.float32(float(t) / float(max(1, t_stream - 1)))]])[None, :].astype(np.float32)
            mask = (horizons_arr <= rem)[None, :]
            if not np.any(mask):
                mask[0, 0] = True
            h_eff = min(int(horizons_arr[int(self.actor_critic_.greedy_actions(obs, mask)[0])]), rem)
            selected_h.append(h_eff)
            preds_scaled[:, t : t + h_eff] = self._roll_closed_loop(self._clone_state(st), z_cur, h_eff, w_frozen)
            for k in range(h_eff):
                z_cur = self._step_and_project(st, u_stream[:, t + k].astype(np.float32), w_frozen).astype(np.float32)
            t += h_eff
        self._last_state, self._last_z = st, z_cur.copy()
        return {"predictions": np.asarray(self.scaler_.inverse_transform(preds_scaled), dtype=np.float64), "targets": y_dt, "selected_horizons": np.asarray(selected_h, dtype=np.int64), "observation_rate": np.array([float(len(selected_h)) / float(max(1, t_stream))], dtype=np.float64)}

    def update_stream(self, y_new: np.ndarray, X_new: np.ndarray | None = None) -> dict[str, float]:
        """Update streaming state and report adaptive forecast metrics."""
        del X_new
        arr = np.asarray(y_new, dtype=np.float64)
        if arr.ndim == 1 and self.n_channels_ > 1 and arr.shape[0] == self.n_channels_:
            arr = arr[:, np.newaxis]
        res = self.predict_adaptive(arr)
        err = res["predictions"] - res["targets"]
        return {"n_steps": float(res["targets"].shape[1]), "mse": float(np.mean(err * err)), "mae": float(np.mean(np.abs(err))), "observation_rate": float(res["observation_rate"][0])}

    def export_state(self) -> dict[str, Any]:
        """Export ridge weights, actor-critic weights, and plastic synapse values."""
        if self.ridge_ is None or self.actor_critic_ is None or self.cow_synapses_ is None:
            raise BioCRRLError("S3HybridForecastingStrategy is not fitted.")
        return {"ridge_weights": self.ridge_.weights.copy(), "ridge_bias": self.ridge_.bias.copy(), **{f"ac_{k}": v for k, v in self.actor_critic_.export_weights_numpy().items()}, "plastic_values": self.cow_synapses_.plastic_values_numpy(), "smdp_horizons": np.asarray(self.horizons_, dtype=np.int64)}

    def get_diagnostics(self) -> dict[str, Any]:
        """Return fit diagnostics dictionary."""
        return dict(self._diagnostics)
