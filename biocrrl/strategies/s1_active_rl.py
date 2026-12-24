"""Tier 2C Strategy 1: Action-Masked PPO Active Stopping & SMDP Forecasting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

import biocrrl.preprocessing as prep
import biocrrl.readouts as rd
from biocrrl import rl
from biocrrl.core.assertions import assert_frozen_substrate
from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit, ReservoirState
from biocrrl.core.exceptions import BioCRRLError
from biocrrl.core.protocols import TrainingObserver
from biocrrl.strategies._shared import (
    _build_base_pipeline,
    _build_forecast_oracle,
    _early_items,
    _early_normaliser,
    _notify,
    _prepare_classification_data,
    _to_channel_time,
)
from biocrrl.strategies.stopping_probe import StoppingProbe, fit_stopping_probe


def _check_fitted(ok: bool, msg: str) -> None:
    if not ok:
        raise BioCRRLError(msg)


class S1StoppingClassificationStrategy:
    """Active-listening early-stopping classification via Action-Masked PPO (v14.3 §7.1.A)."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg = cfg
        self.classes_, self.stepper_, self.projector_, self.plan_, self.actor_critic_, self._channel_is_mask = (None,) * 6
        self.n_channels_: int = 0
        self._diagnostics: dict[str, Any] = {}
        # Set only with ppo.obs_probe_logits; restored by name from .biocrrl archives.
        self.probe_w_: np.ndarray | None = None
        self.probe_b_: np.ndarray | None = None
        self.probe_beta_: float = 1.0

    def _harvest_for_inference(self, X: Any) -> rl.JaggedTrajectoryCache:
        cache = self._harvest_cache(_early_items(X, self.cfg, self.n_channels_))
        if self.probe_w_ is None or self.probe_b_ is None:
            return cache
        return StoppingProbe(self.probe_w_, self.probe_b_, self.probe_beta_).attach(cache)

    def _harvest_cache(self, items: list[np.ndarray]) -> rl.JaggedTrajectoryCache:
        _check_fitted(self.stepper_ is not None and self.projector_ is not None and self.plan_ is not None, "Strategy must be fitted first.")
        assert self.stepper_ is not None and self.projector_ is not None and self.plan_ is not None
        batches = prep.iter_padded_batches(items, batch_size=self.plan_.batch_size, shuffle=False, device="cpu")
        return rl.JaggedTrajectoryCache.harvest(self.stepper_, self.projector_, batches, n_sequences=len(items), k_sub=self.plan_.k_sub)

    def fit(self, circuit: ExtractedCircuit, X: Any, y: np.ndarray, plan: ExecutionPlan, observers: tuple[TrainingObserver, ...] = ()) -> S1StoppingClassificationStrategy:
        """Harvest projected trajectories and train Action-Masked PPO against sealed oracle."""
        _notify(observers, "on_fit_start", circuit, plan)
        classes, y_enc, _, items, self._channel_is_mask, n_ch = _prepare_classification_data(X, y, self.cfg, "S1", _early_normaliser(self.cfg))
        n_classes = int(classes.shape[0])
        seeds, _, encoder, stepper, projector = _build_base_pipeline(self.cfg, circuit, n_ch, plan)
        assert_frozen_substrate(stepper.w_conn_view, name="W_conn")

        self.classes_, self.stepper_, self.projector_, self.plan_, self.n_channels_ = classes, stepper, projector, plan, n_ch
        cache = self._harvest_cache(items)
        train_idx, val_idx, split_reason = prep.resolve_ppo_holdout_split(y_enc, seed=self.cfg.seed)
        ppo_seed = seeds.int_seed("ppo")

        use_probe, self.probe_w_, self.probe_b_ = bool(self.cfg.ppo.obs_probe_logits), None, None
        if use_probe:
            # The label control must also blind the supervised probe, or it would hand the policy the true labels.
            y_probe = rl.permute_labels(y_enc, ppo_seed) if self.cfg.strategy.permutation_control == "label_permute" else y_enc
            folds = prep.resolve_inner_cv_splits(y_probe, seed=self.cfg.seed).folds
            probe, cache = fit_stopping_probe(cache, y_probe, n_classes, folds, self.cfg.readout.lambda0, self.cfg.readout.default_beta)
            self.probe_w_, self.probe_b_, self.probe_beta_ = probe.weights, probe.bias, probe.beta

        oracle = rl.build_classification_oracle(
            y_enc, n_classes=n_classes, t_eff=cache.t_eff, c_wait=self.cfg.strategy.c_wait, r_floor=self.cfg.strategy.r_floor,
            gamma_time=self.cfg.strategy.gamma_time, r_max=self.cfg.strategy.r_max, permutation_control=self.cfg.strategy.permutation_control, seed=ppo_seed,
        )
        env = rl.CachedStoppingBatchEnv(cache, oracle, n_classes=n_classes, allowed_seq_ids=train_idx, n_envs=min(self.cfg.ppo.n_envs, max(4, int(train_idx.size))), seed=ppo_seed + 1, include_probe=use_probe)
        actor_critic = rl.DualBackendActorCritic(env.obs_dim, n_classes + 1, self.cfg.ppo.hidden_dim, plan.backend, plan.device, ppo_seed + 2)
        ppo = rl.ActionMaskedPPO(actor_critic, self.cfg.ppo, backend=plan.backend, seed=ppo_seed + 3)

        eval_fn = None
        if val_idx is not None:
            def _eval_holdout(ac: rl.DualBackendActorCritic) -> float:
                pred_cls, tau_stop, _ = rl.evaluate_stopping_policy_greedy(cache, n_classes, ac.greedy_actions, seq_ids=val_idx, include_probe=use_probe)
                return float(np.mean(oracle.score_stopping(val_idx, pred_cls, tau_stop)))

            eval_fn = _eval_holdout

        budget = min(int(self.cfg.ppo.max_steps), int(100 * np.sum(cache.t_eff[train_idx])))
        summary = ppo.train(env, total_steps=max(1, budget), eval_fn=eval_fn, patience_updates=self.cfg.ppo.patience_updates, observers=observers)
        assert_frozen_substrate(stepper.w_conn_view, name="W_conn")
        self.actor_critic_ = actor_critic

        tr_pred, _, tr_earliness = rl.evaluate_stopping_policy_greedy(cache, n_classes, actor_critic.greedy_actions, include_probe=use_probe)
        self._diagnostics = {
            "train_accuracy": float(np.mean(tr_pred == y_enc)), "mean_train_earliness": float(np.mean(tr_earliness)), "n_classes": n_classes,
            "n_injected": int(encoder.spec.n_injected), "fallback_tier": int(encoder.spec.fallback_tier), "split_reason": split_reason,
            "ppo_updates": int(summary["updates"]), "env_steps": int(summary["env_steps"]), "oracle_audit": oracle.audit_log,
            "observation_label": "RL + probe features" if use_probe else "RL",
        }
        _notify(observers, "on_fit_end", self._diagnostics)
        return self

    def predict_early(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Predict decoded classes and full-sequence earliness via greedy stopping policy."""
        _check_fitted(self.actor_critic_ is not None and self.classes_ is not None, "Strategy must be fitted before predict_early.")
        assert self.actor_critic_ is not None and self.classes_ is not None
        cache = self._harvest_for_inference(X)
        pred_cls, _, full_earliness = rl.evaluate_stopping_policy_greedy(cache, int(self.classes_.shape[0]), self.actor_critic_.greedy_actions, include_probe=True)
        return self.classes_[pred_cls], full_earliness

    def predict(self, X: Any) -> np.ndarray:
        """Predict decoded class labels using the RL stopping policy."""
        return self.predict_early(X)[0]

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return masked commit-head softmax probabilities at each sequence's stopping step."""
        _check_fitted(self.actor_critic_ is not None and self.classes_ is not None, "Strategy must be fitted before predict_proba.")
        assert self.actor_critic_ is not None and self.classes_ is not None
        n_classes = int(self.classes_.shape[0])
        cache = self._harvest_for_inference(X)
        _, tau_stop, _ = rl.evaluate_stopping_policy_greedy(cache, n_classes, self.actor_critic_.greedy_actions, include_probe=True)
        cur = np.rint(tau_stop * np.maximum(1, cache.t_eff - 1)).astype(np.int64)
        obs_stop, _ = cache.gather_obs(np.arange(cache.n_sequences, dtype=np.int64), cur, include_probe=True)
        commit_mask = np.zeros((cache.n_sequences, n_classes + 1), dtype=bool)
        commit_mask[:, :n_classes] = True
        return self.actor_critic_.action_probs(obs_stop, commit_mask)[:, :n_classes].astype(np.float64)

    def export_state(self) -> dict[str, Any]:
        """Export actor-critic weights and class metadata."""
        _check_fitted(self.actor_critic_ is not None and self.classes_ is not None, "Strategy is not fitted.")
        assert self.actor_critic_ is not None and self.classes_ is not None
        state = {**self.actor_critic_.export_weights_numpy(), "classes": self.classes_.copy()}
        if self.probe_w_ is not None and self.probe_b_ is not None:
            state.update(probe_w=self.probe_w_.copy(), probe_b=self.probe_b_.copy(), probe_beta=float(self.probe_beta_))
        return state

    def get_diagnostics(self) -> dict[str, Any]:
        """Return strategy fit diagnostics."""
        return dict(self._diagnostics)


class S1SMDPForecastingStrategy:
    """Adaptive SMDP horizon-selection forecasting via Action-Masked PPO (v14.3 §7.1.B)."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg = cfg
        self.scaler_, self.backend_, self.stepper_, self.projector_, self.plan_ = (None,) * 5
        self.ridge_, self.actor_critic_, self._last_state, self._last_z = (None,) * 4
        self._clip_low, self._clip_high = None, None
        self.horizons_: tuple[int, ...] = (1,)
        self.n_channels_: int = 0
        self._diagnostics: dict[str, Any] = {}

    def _clone_state(self, state: ReservoirState) -> ReservoirState:
        assert self.backend_ is not None
        return ReservoirState(x=self.backend_.to_tensor(np.ascontiguousarray(self.backend_.to_numpy(state.x), dtype=np.float32), "float32"))

    def _predict_clipped(self, z_bf: np.ndarray) -> np.ndarray:
        assert self.ridge_ is not None
        u_next = np.asarray(self.ridge_.predict_raw(z_bf), dtype=np.float64)
        return np.clip(u_next, self._clip_low, self._clip_high) if (self._clip_low is not None and self._clip_high is not None) else u_next

    def _step_and_project(self, state: ReservoirState, u_vec: np.ndarray) -> np.ndarray:
        assert self.stepper_ and self.projector_ and self.backend_ and self.plan_
        self.stepper_.step_frame(state, u_vec[:, None].astype(np.float32), k_sub=self.plan_.k_sub, sigma_noise=0.0)
        return self.backend_.to_numpy(self.projector_.project_with_backend(state.x, self.backend_))[:, 0]

    def _roll_and_capture(self, u_scaled: np.ndarray, washout: int) -> tuple[np.ndarray, np.ndarray, ReservoirState]:
        assert self.stepper_ and self.projector_ and self.backend_
        t_len = int(u_scaled.shape[1])
        t_post = t_len - washout
        state = self.stepper_.init_state(1)
        Z = np.empty((t_post, self.projector_.d_proj), dtype=np.float32)
        X_states = np.empty((self.stepper_.circuit.n_neurons, max(0, t_post - 1)), dtype=np.float32)
        for t in range(t_len):
            z_vec = self._step_and_project(state, u_scaled[:, t].astype(np.float32))
            if t >= washout:
                idx = t - washout
                Z[idx] = z_vec
                if idx < t_post - 1:
                    X_states[:, idx] = self.backend_.to_numpy(state.x)[:, 0]
        return Z, X_states, state

    def _roll_closed_loop(self, state: ReservoirState, z_cur: np.ndarray, horizon: int) -> np.ndarray:
        preds = np.empty((self.n_channels_, horizon), dtype=np.float64)
        z_f64 = z_cur.astype(np.float64, copy=True)
        for step in range(horizon):
            u_next = self._predict_clipped(z_f64[None, :])[0]
            preds[:, step] = u_next
            if step + 1 < horizon:
                z_f64 = self._step_and_project(state, u_next).astype(np.float64)
        return preds

    def _precompute_rollouts(self, Z_dec: np.ndarray, X_dec: np.ndarray, max_h: int) -> np.ndarray:
        assert self.stepper_ and self.projector_ and self.backend_ and self.plan_
        n_dec, bs = int(Z_dec.shape[0]), max(1, int(self.plan_.batch_size))
        preds = np.empty((n_dec, self.n_channels_, max_h), dtype=np.float64)
        for b0 in range(0, n_dec, bs):
            b1 = min(b0 + bs, n_dec)
            st = ReservoirState(x=self.backend_.to_tensor(np.ascontiguousarray(X_dec[:, b0:b1], dtype=np.float32), "float32"))
            z_cur = Z_dec[b0:b1].astype(np.float64)
            for h_idx in range(max_h):
                u_next = self._predict_clipped(z_cur)
                preds[b0:b1, :, h_idx] = u_next
                if h_idx + 1 < max_h:
                    self.stepper_.step_frame(st, np.ascontiguousarray(u_next.T, dtype=np.float32), k_sub=self.plan_.k_sub, sigma_noise=0.0)
                    z_cur = np.asarray(self.backend_.to_numpy(self.projector_.project_with_backend(st.x, self.backend_)).T, dtype=np.float64)
        return preds

    def fit(self, circuit: ExtractedCircuit, y: Any, X: Any | None, plan: ExecutionPlan, observers: tuple[TrainingObserver, ...] = ()) -> S1SMDPForecastingStrategy:
        """Fit 1-step primal ridge + SMDP Action-Masked PPO horizon selector."""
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
        ppo_seed = seeds.int_seed("ppo")
        oracle = _build_forecast_oracle(self.cfg, u_scaled, ppo_seed)
        assert_frozen_substrate(stepper.w_conn_view, name="W_conn")
        self.scaler_, self.backend_, self.stepper_, self.projector_, self.plan_, self.n_channels_ = scaler, backend, stepper, projector, plan, d_ch
        Z, X_states, last_state = self._roll_and_capture(u_scaled, washout)
        self._last_state, self._last_z = last_state, Z[-1].copy()
        self.ridge_ = rd.StreamingPrimalRidge(lambda0=self.cfg.readout.lambda0).fit(Z[:-1].astype(np.float64), u_scaled[:, washout + 1 :].T)
        mid, half = 0.5 * (u_scaled.min(axis=1) + u_scaled.max(axis=1)), np.maximum(0.5 * np.ptp(u_scaled, axis=1), 1e-6)
        self._clip_low, self._clip_high = mid - 1.5 * half, mid + 1.5 * half
        horizons = tuple(sorted({1, *(int(h) for h in self.cfg.strategy.smdp_horizons if int(h) >= 1)}))
        self.horizons_ = horizons
        precomp = self._precompute_rollouts(Z[:-1], X_states, max_h=max(horizons))
        env = rl.SMDPForecastBatchEnv(Z[:-1], precomp, oracle, horizons, washout, min(self.cfg.ppo.n_envs, max(4, (t_post - 1) // 2)), ppo_seed)
        actor_critic = rl.DualBackendActorCritic(env.obs_dim, len(horizons), self.cfg.ppo.hidden_dim, plan.backend, plan.device, ppo_seed + 1)
        ppo_cfg = self.cfg.ppo.model_copy(update={"gamma": float(self.cfg.strategy.gamma_f)})
        summary = rl.ActionMaskedPPO(actor_critic, ppo_cfg, backend=plan.backend, seed=ppo_seed + 2).train(env, total_steps=min(int(self.cfg.ppo.max_steps), max(128, 25 * (t_post - 1))), observers=observers)
        assert_frozen_substrate(stepper.w_conn_view, name="W_conn")
        self.actor_critic_ = actor_critic

        self._diagnostics = {
            "d_proj": int(projector.d_proj), "n_train_steps": int(t_post), "n_injected": int(encoder.spec.n_injected),
            "fallback_tier": int(encoder.spec.fallback_tier), "effective_lambda": float(self.ridge_.effective_lambda_),
            "smdp_horizons": list(horizons), "ppo_updates": int(summary["updates"]), "env_steps": int(summary["env_steps"]), "oracle_audit": oracle.audit_log,
        }
        _notify(observers, "on_fit_end", self._diagnostics)
        return self

    def predict(self, fh: Sequence[int], y_context: np.ndarray | None = None) -> np.ndarray:
        """Predict physical-scale closed-loop forecasts of shape (D, len(fh))."""
        _check_fitted(self.scaler_ is not None and self.ridge_ is not None and self._last_state is not None, "Strategy must be fitted first.")
        assert self.scaler_ and self.ridge_ and self._last_state and self._last_z is not None
        fh_arr = np.asarray(list(fh), dtype=np.int64)
        if fh_arr.size == 0 or int(fh_arr.min()) < 1:
            raise ValueError(f"Horizon fh must contain positive 1-based steps, got {fh_arr}.")
        if y_context is not None:
            ctx_scaled = np.asarray(self.scaler_.transform(_to_channel_time(y_context)), dtype=np.float64)
            Z_c, _, state_roll = self._roll_and_capture(ctx_scaled, washout=max(0, ctx_scaled.shape[1] - 1))
            z_cur = Z_c[-1]
        else:
            state_roll, z_cur = self._clone_state(self._last_state), self._last_z
        return np.asarray(self.scaler_.inverse_transform(self._roll_closed_loop(state_roll, z_cur, int(fh_arr.max()))[:, fh_arr - 1]), dtype=np.float64)

    def predict_adaptive(self, y_stream: np.ndarray) -> dict[str, np.ndarray]:
        """Run adaptive SMDP horizon-selection forecasting over physical stream y_stream (D, T)."""
        _check_fitted(self.scaler_ and self.ridge_ and self.actor_critic_ and self._last_state is not None, "Strategy must be fitted first.")
        assert self.scaler_ and self.ridge_ and self.actor_critic_ and self._last_state and self._last_z is not None
        y_dt = _to_channel_time(y_stream)
        _check_fitted(y_dt.shape[0] == self.n_channels_, f"Channel mismatch: expected {self.n_channels_}.")
        u_stream = np.asarray(self.scaler_.transform(y_dt), dtype=np.float64)
        t_stream, horizons_arr = int(u_stream.shape[1]), np.asarray(self.horizons_, dtype=np.int64)
        preds_scaled, selected_h = np.empty_like(u_stream), []
        state, z_cur, t = self._clone_state(self._last_state), self._last_z.astype(np.float32, copy=True), 0
        while t < t_stream:
            rem = t_stream - t
            obs = np.concatenate([z_cur, [np.float32(float(t) / float(max(1, t_stream - 1)))]])[None, :].astype(np.float32)
            mask = (horizons_arr <= rem)[None, :]
            if not np.any(mask):
                mask[0, 0] = True
            h_eff = min(int(horizons_arr[int(self.actor_critic_.greedy_actions(obs, mask)[0])]), rem)
            selected_h.append(h_eff)
            preds_scaled[:, t : t + h_eff] = self._roll_closed_loop(self._clone_state(state), z_cur, h_eff)
            for k in range(h_eff):
                z_cur = self._step_and_project(state, u_stream[:, t + k].astype(np.float32)).astype(np.float32)
            t += h_eff
        self._last_state, self._last_z = state, z_cur.copy()
        return {
            "predictions": np.asarray(self.scaler_.inverse_transform(preds_scaled), dtype=np.float64), "targets": y_dt,
            "selected_horizons": np.asarray(selected_h, dtype=np.int64),
            "observation_rate": np.array([float(len(selected_h)) / float(max(1, t_stream))], dtype=np.float64),
        }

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
        """Export fitted ridge and actor-critic weights."""
        _check_fitted(self.ridge_ is not None and self.actor_critic_ is not None, "Strategy is not fitted.")
        assert self.ridge_ is not None and self.actor_critic_ is not None
        return {"ridge_weights": self.ridge_.weights.copy(), "ridge_bias": self.ridge_.bias.copy(), **{f"ac_{k}": v for k, v in self.actor_critic_.export_weights_numpy().items()}, "smdp_horizons": np.asarray(self.horizons_, dtype=np.int64)}

    def get_diagnostics(self) -> dict[str, Any]:
        """Return strategy fit diagnostics."""
        return dict(self._diagnostics)
