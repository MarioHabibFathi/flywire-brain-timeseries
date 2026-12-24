"""Tier 2C Strategy 5: Input-Dependent Connectome Region Routing (v14.3 §7.6)."""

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
from biocrrl.strategies import _shared as sh
from biocrrl.strategies.isolated_region import RegionResolver, evaluate_isolated_region


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise BioCRRLError(msg)

def _require_readout_variant(cfg: BioCRRLConfig) -> None:
    """Refuse the community-tier variants, which would otherwise run as `readout` under another name."""
    if cfg.strategy.routing_variant != "readout":
        raise NotImplementedError(f"routing_variant={cfg.strategy.routing_variant!r} is not implemented; use 'readout'.")


class S5RoutingClassificationStrategy:
    """Cross-fitted regional OSNAP experts + Action-Masked PPO router (v14.3 §7.6)."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg, self.n_channels_, self._diagnostics = cfg, 0, {}
        self.classes_, self.stepper_, self.projector_, self.plan_, self.expert_bank_, self.actor_critic_, self._channel_is_mask = (None,) * 7
        self._region_resolver: RegionResolver | None = None

    def set_region_resolver(self, resolver: RegionResolver) -> None:
        """Inject region -> circuit extraction for the isolated-region control of the next fit."""
        self._region_resolver = resolver

    def fit(self, circuit: ExtractedCircuit, X: Any, y: np.ndarray, plan: ExecutionPlan, observers: tuple[TrainingObserver, ...] = ()) -> S5RoutingClassificationStrategy:
        """Cross-fit regional experts, train PPO router over sealed oracle, and audit 6 controls."""
        _require_readout_variant(self.cfg)
        sh._notify(observers, "on_fit_start", circuit, plan)
        classes, y_enc, _, items, ch_mask, n_ch = sh._prepare_classification_data(X, y, self.cfg, "S5")
        self._channel_is_mask, self.n_channels_, self.classes_, self.plan_ = ch_mask, n_ch, classes, plan
        n_classes = int(classes.shape[0])
        seeds, _, encoder, stepper, projector = sh._build_base_pipeline(self.cfg, circuit, n_ch, plan)
        assert_frozen_substrate(stepper.w_conn_view, name="W_conn")
        self.stepper_, self.projector_ = stepper, projector
        ppo_seed, permuted = seeds.int_seed("ppo"), self.cfg.strategy.permutation_control == "label_permute"
        # Everything below fits and scores y_fit. The oracle takes y_enc and applies the same seeded permutation itself.
        y_fit = rl.permute_labels(y_enc, ppo_seed) if permuted else y_enc
        split_plan = prep.resolve_s5_crossfit_splits(y_fit, seed=self.cfg.seed)
        omega = rd.compute_balanced_omega_weights(y_fit) if self.cfg.readout.class_weight == "balanced" else None
        bank = rl.RegionExpertBank(circuit, self.cfg.strategy.routing_candidates, taxonomy_path=self.cfg.connectome.taxonomy_path, d_expert=min(int(self.cfg.readout.d_proj), 256), k_proj=self.cfg.readout.k_proj, seed=seeds.int_seed("phi") + 17)
        cache = bank.fit_and_harvest_oof(stepper, projector, lambda: prep.iter_padded_batches(items, batch_size=plan.batch_size, shuffle=False, device="cpu"), len(items), y_fit, n_classes, split_plan.folds, lambda0=self.cfg.readout.lambda0, chunk_cols=plan.gram_chunk_cols, omega=omega, default_beta=self.cfg.readout.default_beta, k_sub=plan.k_sub)
        self.expert_bank_ = bank
        train_idx, val_idx, split_reason = prep.resolve_ppo_holdout_split(y_fit, seed=self.cfg.seed)
        oracle = rl.build_classification_oracle(y_enc, n_classes=n_classes, t_eff=cache.t_eff, r_max=self.cfg.strategy.r_max, c_switch=self.cfg.strategy.c_switch, c_size=self.cfg.strategy.c_size, alpha_step=self.cfg.strategy.alpha_step, permutation_control=self.cfg.strategy.permutation_control, seed=ppo_seed)
        env = rl.CachedRoutingBatchEnv(cache, oracle, bank.expert_size_fracs, allowed_seq_ids=train_idx, n_envs=min(self.cfg.ppo.n_envs, max(4, int(train_idx.size))), seed=ppo_seed + 1, route_every=self.cfg.strategy.route_every)
        ac = rl.DualBackendActorCritic(env.obs_dim, bank.n_experts, self.cfg.ppo.hidden_dim, plan.backend, plan.device, ppo_seed + 2)
        ppo = rl.ActionMaskedPPO(ac, self.cfg.ppo, backend=plan.backend, seed=ppo_seed + 3)

        eval_fn = None
        if val_idx is not None:
            assert cache.oof_log_probs is not None
            oof_lp = cache.oof_log_probs
            def _eval_val(model: rl.DualBackendActorCritic) -> float:
                ev = rl.evaluate_routing_policy_greedy(cache, model.greedy_actions, bank.expert_size_fracs, route_every=self.cfg.strategy.route_every, routing_variant=self.cfg.strategy.routing_variant)
                exps = [ev["selected_experts"][int(s)] for s in val_idx]
                lps = [oof_lp[cache.offsets[int(s)] + np.arange(cache.t_eff[int(s)]), exps[i], :] for i, s in enumerate(val_idx)]
                return float(np.mean(oracle.score_routing(val_idx, exps, lps, [bank.expert_size_fracs[e] for e in exps])))
            eval_fn = _eval_val

        summary = ppo.train(env, total_steps=max(1, min(int(self.cfg.ppo.max_steps), int(100 * np.sum(cache.t_eff[train_idx])))), eval_fn=eval_fn, patience_updates=self.cfg.ppo.patience_updates, observers=observers)
        assert_frozen_substrate(stepper.w_conn_view, name="W_conn")
        self.actor_critic_ = ac
        tr_eval = rl.evaluate_routing_policy_greedy(cache, ac.greedy_actions, bank.expert_size_fracs, route_every=self.cfg.strategy.route_every, routing_variant=self.cfg.strategy.routing_variant)
        resolver, self._region_resolver = self._region_resolver, None  # Used once: a fitted (saveable) strategy never holds it.
        isolated = evaluate_isolated_region(self.cfg, circuit, bank, resolver, items, y_fit, n_classes, split_plan.folds, omega, plan)
        controls = rl.evaluate_routing_controls(cache, y_fit, bank.expert_oof_accs, bank.expert_size_fracs, target_switch_rate=tr_eval["mean_switch_rate"], seed=self.cfg.seed, isolated_region_acc=isolated.accuracy)
        self._diagnostics = {
            "train_accuracy": float(np.mean(tr_eval["pred_classes"] == y_fit)), "train_accuracy_true_labels": float(np.mean(tr_eval["pred_classes"] == y_enc)),
            "label_reference": "permuted_training_labels" if permuted else "true_training_labels", "arnf": float(tr_eval["arnf"]), "trcf": float(tr_eval["trcf"]),
            "mean_switch_rate": float(tr_eval["mean_switch_rate"]), "expert_usage_fractions": tr_eval["expert_usage_fractions"].tolist(), "n_experts": int(bank.n_experts), "expert_names": [e.name for e in bank.experts],
            "controls": controls, "crossfit_mode": split_plan.mode, "split_reason": split_reason, "ppo_updates": int(summary["updates"]),
            "env_steps": int(summary["env_steps"]), "oracle_audit": oracle.audit_log, "n_injected": int(encoder.spec.n_injected),
            **isolated.diagnostics(),
        }
        sh._notify(observers, "on_fit_end", self._diagnostics)
        return self

    def _evaluate_X(self, X: Any) -> dict[str, Any]:
        _require(all(v is not None for v in (self.stepper_, self.projector_, self.plan_, self.expert_bank_, self.actor_critic_, self.classes_)), "S5RoutingClassificationStrategy must be fitted before inference.")
        assert self.stepper_ and self.projector_ and self.plan_ and self.expert_bank_ and self.actor_critic_
        X_imp, _ = prep.impute_missing_temporal(X, append_observed_mask=self.cfg.input.append_observed_mask)
        items = prep.normalize_input_collection(prep.znormalise_series(X_imp, channel_is_mask=self._channel_is_mask))
        _require(int(items[0].shape[0]) == self.n_channels_, f"Channel mismatch: expected {self.n_channels_}.")
        test_cache = self.expert_bank_.harvest_inference_cache(self.stepper_, self.projector_, lambda: prep.iter_padded_batches(items, batch_size=self.plan_.batch_size, shuffle=False, device="cpu"), len(items), k_sub=self.plan_.k_sub)
        return rl.evaluate_routing_policy_greedy(test_cache, self.actor_critic_.greedy_actions, self.expert_bank_.expert_size_fracs, route_every=self.cfg.strategy.route_every, routing_variant=self.cfg.strategy.routing_variant)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return softmax probabilities over sequence-averaged routed expert log-probs."""
        return sh._softmax(self._evaluate_X(X)["seq_log_probs"]).astype(np.float64)

    def predict(self, X: Any) -> np.ndarray:
        """Predict decoded class labels using the learned region router."""
        assert self.classes_ is not None
        return self.classes_[self._evaluate_X(X)["pred_classes"]]

    def predict_early(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return routed predictions and full-horizon tau = 1.0."""
        y_pred = self.predict(X)
        return y_pred, np.ones(len(y_pred), dtype=np.float32)

    def export_state(self) -> dict[str, Any]:
        """Export actor-critic weights, regional expert arrays, and class metadata."""
        _require(self.actor_critic_ is not None and self.expert_bank_ is not None and self.classes_ is not None, "Strategy is not fitted.")
        assert self.actor_critic_ and self.expert_bank_ and self.classes_ is not None
        return {**{f"ac_{k}": v for k, v in self.actor_critic_.export_weights_numpy().items()}, **self.expert_bank_.export_arrays(), "classes": self.classes_.copy()}

    def load_state(self, raw_state: dict[str, Any], *, circuit: ExtractedCircuit, plan: ExecutionPlan, tensors: dict[str, np.ndarray], metadata: dict[str, Any]) -> None:
        """Restore regional OSNAP experts and PPO router onto target backend."""
        infer_meta = metadata.get("inference_meta", {})
        n_ch = max(1, int(infer_meta.get("n_channels_", 0)))
        seeds, _, _, stepper, projector = sh._build_base_pipeline(self.cfg, circuit, n_ch, plan)
        self.plan_, self.n_channels_, self.stepper_, self.projector_ = plan, n_ch, stepper, projector
        self._channel_is_mask = tensors["__infer_channel_is_mask"].astype(bool) if "__infer_channel_is_mask" in tensors else None
        self.classes_, self._diagnostics = raw_state["classes"], dict(metadata.get("diagnostics_summary", {}))
        bank = rl.RegionExpertBank(circuit, self.cfg.strategy.routing_candidates, taxonomy_path=self.cfg.connectome.taxonomy_path, d_expert=min(int(self.cfg.readout.d_proj), 256), k_proj=self.cfg.readout.k_proj, seed=seeds.int_seed("phi") + 17)
        bank.load_arrays(raw_state, self._diagnostics, circuit)
        self.expert_bank_ = bank
        ac_keys = ("trunk_w", "trunk_b", "ln_weight", "ln_bias", "policy_w", "policy_b", "value_w", "value_b")
        ac_w = {k: raw_state[f"ac_{k}"] for k in ac_keys}
        ac = rl.DualBackendActorCritic(int(ac_w["trunk_w"].shape[1]), int(ac_w["policy_w"].shape[0]), int(ac_w["trunk_w"].shape[0]), plan.backend, plan.device, seeds.int_seed("ppo") + 2)
        ac.load_weights_numpy(ac_w)
        self.actor_critic_ = ac

    def get_diagnostics(self) -> dict[str, Any]:
        """Return strategy fit diagnostics including ARNF, TRCF, and 6 controls."""
        return dict(self._diagnostics)


class S5RoutingForecastingStrategy:
    """Size-penalized regional OSNAP + Primal Ridge expert routing for forecasting."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg, self.n_channels_, self._diagnostics = cfg, 0, {}
        self.scaler_, self.backend_, self.stepper_, self.plan_ = (None,) * 4
        self.region_experts_: list[tuple[str, np.ndarray, float, rd.StandardOSNAP, rd.StreamingPrimalRidge]] = []
        self.region_weights_, self._last_state, self._last_x, self._clip_low, self._clip_high = (None,) * 5

    def _require_fc(self) -> tuple[Any, Any, Any, Any, ReservoirState, np.ndarray]:
        _require(all(v is not None for v in (self.scaler_, self.backend_, self.stepper_, self.plan_, self._last_state, self._last_x, self.region_weights_)), "S5RoutingForecastingStrategy must be fitted first.")
        assert self.scaler_ and self.backend_ and self.stepper_ and self.plan_ and self._last_state and self._last_x is not None
        return self.scaler_, self.backend_, self.stepper_, self.plan_, self._last_state, self._last_x

    def _predict_1step(self, x_host_n: np.ndarray) -> np.ndarray:
        assert self.region_weights_ is not None
        x_col = x_host_n[:, None].astype(np.float32, copy=False)
        return sum(float(self.region_weights_[k]) * np.asarray(rk.predict_raw(np.asarray(pk.project_nb(x_col[ik]), dtype=np.float64).T), dtype=np.float64)[0] for k, (_, ik, _, pk, rk) in enumerate(self.region_experts_))  # type: ignore[return-value]

    def fit(self, circuit: ExtractedCircuit, y: Any, X: Any | None, plan: ExecutionPlan, observers: tuple[TrainingObserver, ...] = ()) -> S5RoutingForecastingStrategy:
        """Fit K regional forecasting experts and size-penalized validation routing weights."""
        del X
        _require_readout_variant(self.cfg)
        sh._notify(observers, "on_fit_start", circuit, plan)
        _, d_ch, t_len, washout, t_post, scaler, u_scaled = sh._prepare_forecast_series(y)
        seeds, backend, encoder, stepper, _ = sh._build_base_pipeline(self.cfg, circuit, d_ch, plan)
        assert_frozen_substrate(stepper.w_conn_view, name="W_conn")
        self.scaler_, self.backend_, self.stepper_, self.plan_, self.n_channels_ = scaler, backend, stepper, plan, d_ch
        part = rl.resolve_region_partition(circuit, self.cfg.strategy.routing_candidates, taxonomy_path=self.cfg.connectome.taxonomy_path)
        d_cap, phi_seed = min(int(self.cfg.readout.d_proj), 256), seeds.int_seed("phi") + 17
        projs = [rd.StandardOSNAP(int(idx.size), d_proj=min(d_cap, int(idx.size)), k_proj=self.cfg.readout.k_proj, seed=phi_seed + 101 * k) for k, (_, idx) in enumerate(part)]
        Z_exp, state = [np.empty((t_post, p.d_proj), dtype=np.float64) for p in projs], stepper.init_state(1)
        for t in range(t_len):
            stepper.step_frame(state, u_scaled[:, t : t + 1].astype(np.float32), k_sub=plan.k_sub, sigma_noise=0.0)
            if t >= washout:
                x_host = np.asarray(backend.to_numpy(state.x)[:, 0], dtype=np.float32)
                for k, (_, idx_k) in enumerate(part):
                    Z_exp[k][t - washout] = np.asarray(projs[k].project_nb(x_host[idx_k, None]), dtype=np.float64)[:, 0]
                if t == t_len - 1:
                    self._last_x = x_host.copy()
        self._last_state = state

        Y_1step, n_rows = u_scaled[:, washout + 1 :].T, int(t_post - 1)
        n_tr = max(2, int(0.8 * n_rows)) if n_rows >= 5 else n_rows
        val_scores, val_mses, self.region_experts_ = [], [], []
        for k, (name_k, idx_k) in enumerate(part):
            sf_k = float(idx_k.size) / float(circuit.n_neurons)
            mse_k = 0.0 if n_tr >= n_rows else float(np.mean((np.asarray(rd.StreamingPrimalRidge(lambda0=self.cfg.readout.lambda0).fit(Z_exp[k][:n_tr], Y_1step[:n_tr]).predict_raw(Z_exp[k][n_tr:n_rows]), dtype=np.float64) - Y_1step[n_tr:]) ** 2))
            ridge_k = rd.StreamingPrimalRidge(lambda0=self.cfg.readout.lambda0).fit(Z_exp[k][:-1], Y_1step)
            val_mses.append(mse_k)
            val_scores.append(mse_k + float(self.cfg.strategy.c_size) * sf_k)
            self.region_experts_.append((name_k, idx_k, sf_k, projs[k], ridge_k))

        scores_arr = np.asarray(val_scores, dtype=np.float64)
        self.region_weights_ = sh._softmax(-scores_arr / max(float(np.std(scores_arr)), 1e-3))
        mid, half = 0.5 * (u_scaled.min(axis=1) + u_scaled.max(axis=1)), np.maximum(0.5 * np.ptp(u_scaled, axis=1), 1e-6)
        self._clip_low, self._clip_high = mid - 1.5 * half, mid + 1.5 * half
        arnf = float(np.sum(self.region_weights_ * np.asarray([e[2] for e in self.region_experts_], dtype=np.float64)))
        self._diagnostics = {
            "n_experts": len(self.region_experts_), "expert_names": [e[0] for e in self.region_experts_], "region_weights": self.region_weights_.tolist(),
            "val_mses": val_mses, "arnf": arnf, "trcf": 1.0,
            "n_train_steps": int(t_post), "n_injected": int(encoder.spec.n_injected),
        }
        sh._notify(observers, "on_fit_end", self._diagnostics)
        return self

    def predict(self, fh: Sequence[int], y_context: np.ndarray | None = None) -> np.ndarray:
        """Predict physical-scale closed-loop forecasts of shape (D, len(fh))."""
        scaler, backend, stepper, plan, last_state, last_x = self._require_fc()
        fh_arr = np.asarray(list(fh), dtype=np.int64)
        _require(fh_arr.size > 0 and int(fh_arr.min()) >= 1, f"Horizon fh must contain positive steps, got {fh_arr}.")
        st_roll = stepper.init_state(1) if y_context is not None else ReservoirState(x=backend.to_tensor(backend.to_numpy(last_state.x), "float32"))
        if y_context is not None:
            ctx = np.asarray(scaler.transform(sh._to_channel_time(y_context)), dtype=np.float64)
            for t in range(ctx.shape[1]):
                stepper.step_frame(st_roll, ctx[:, t : t + 1].astype(np.float32), k_sub=plan.k_sub, sigma_noise=0.0)
        x_cur = np.asarray(backend.to_numpy(st_roll.x)[:, 0], dtype=np.float32) if y_context is not None else last_x.copy()
        max_h, preds_all = int(fh_arr.max()), np.empty((self.n_channels_, int(fh_arr.max())), dtype=np.float64)
        for h_idx in range(max_h):
            u_next = np.clip(self._predict_1step(x_cur), self._clip_low, self._clip_high)
            preds_all[:, h_idx] = u_next
            if h_idx + 1 < max_h:
                stepper.step_frame(st_roll, u_next[:, None].astype(np.float32), k_sub=plan.k_sub, sigma_noise=0.0)
                x_cur = np.asarray(backend.to_numpy(st_roll.x)[:, 0], dtype=np.float32)
        return np.asarray(scaler.inverse_transform(preds_all[:, fh_arr - 1]), dtype=np.float64)

    def predict_adaptive(self, y_stream: np.ndarray) -> dict[str, np.ndarray]:
        """Run prequential weighted-expert prediction over physical stream (D, T)."""
        scaler, backend, stepper, plan, last_state, last_x = self._require_fc()
        y_dt = sh._to_channel_time(y_stream)
        u_stream = np.asarray(scaler.transform(y_dt), dtype=np.float64)
        preds_scaled, x_cur = np.empty_like(u_stream), last_x.copy()
        for t in range(u_stream.shape[1]):
            preds_scaled[:, t] = self._predict_1step(x_cur)
            stepper.step_frame(last_state, u_stream[:, t : t + 1].astype(np.float32), k_sub=plan.k_sub, sigma_noise=0.0)
            x_cur = np.asarray(backend.to_numpy(last_state.x)[:, 0], dtype=np.float32)
        self._last_x = x_cur.copy()
        return {"predictions": np.asarray(scaler.inverse_transform(preds_scaled), dtype=np.float64), "targets": y_dt}

    def update_stream(self, y_new: np.ndarray, X_new: np.ndarray | None = None) -> dict[str, float]:
        """Update online state with newly observed streaming targets."""
        del X_new
        arr = np.asarray(y_new, dtype=np.float64)
        res = self.predict_adaptive(arr[:, np.newaxis] if (arr.ndim == 1 and self.n_channels_ > 1 and arr.shape[0] == self.n_channels_) else arr)
        err = res["predictions"] - res["targets"]
        return {"n_steps": float(res["targets"].shape[1]), "mse": float(np.mean(err * err)), "mae": float(np.mean(np.abs(err)))}

    def export_state(self) -> dict[str, Any]:
        """Export regional weights and per-expert ridge parameters."""
        _require(self.region_weights_ is not None and len(self.region_experts_) > 0, "Strategy is not fitted.")
        assert self.region_weights_ is not None
        out: dict[str, Any] = {"region_weights": self.region_weights_.copy()}
        for k, (_, idx_k, _, _, ridge_k) in enumerate(self.region_experts_):
            out[f"exp_{k}_indices"], out[f"exp_{k}_weights"], out[f"exp_{k}_bias"] = idx_k.copy(), ridge_k.weights.copy(), ridge_k.bias.copy()
        return out

    def load_state(self, raw_state: dict[str, Any], *, circuit: ExtractedCircuit, plan: ExecutionPlan, tensors: dict[str, np.ndarray], metadata: dict[str, Any]) -> None:
        """Restore regional OSNAP experts, ridge readouts, and reservoir state onto target backend."""
        infer_meta = metadata.get("inference_meta", {})
        n_ch = max(1, int(infer_meta.get("n_channels_", 0)))
        seeds, backend, _, stepper, _ = sh._build_base_pipeline(self.cfg, circuit, n_ch, plan)
        self.plan_, self.n_channels_, self.backend_, self.stepper_ = plan, n_ch, backend, stepper
        self._diagnostics = dict(metadata.get("diagnostics_summary", {}))
        if "__infer_scaler_mean" in tensors:
            sc = prep.ForecastStandardScaler()
            sc.mean_, sc.scale_, sc.std_ = (np.array(tensors[f"__infer_scaler_{n}"], dtype=np.float64, copy=True) for n in ("mean", "scale", "std"))
            sc.channel_is_mask_, sc.n_channels_ = np.array(tensors["__infer_scaler_channel_is_mask"], dtype=bool, copy=True), int(tensors["__infer_scaler_mean"].shape[0])
            self.scaler_ = sc
        self.region_weights_ = np.array(raw_state["region_weights"], dtype=np.float64, copy=True)
        names, phi_seed = list(self._diagnostics.get("expert_names", [])), seeds.int_seed("phi") + 17
        self.region_experts_ = []
        for k in range(int(self.region_weights_.shape[0])):
            idx_k, w_k, b_k = np.asarray(raw_state[f"exp_{k}_indices"], dtype=np.int32), np.asarray(raw_state[f"exp_{k}_weights"], dtype=np.float64), np.asarray(raw_state[f"exp_{k}_bias"], dtype=np.float64)
            proj_k = rd.StandardOSNAP(int(idx_k.size), d_proj=int(w_k.shape[1]), k_proj=self.cfg.readout.k_proj, seed=phi_seed + 101 * k)
            ridge_k = rd.StreamingPrimalRidge(lambda0=self.cfg.readout.lambda0)
            ridge_k.W_out_, ridge_k.b_out_, ridge_k.d_feat_, ridge_k.d_out_, ridge_k.n_samples = w_k.copy(), b_k.copy(), int(w_k.shape[1]), int(w_k.shape[0]), 1
            self.region_experts_.append((str(names[k]) if k < len(names) else f"region_{k}", idx_k, float(idx_k.size) / float(circuit.n_neurons), proj_k, ridge_k))
        if "__infer_last_state_x" in tensors:
            self._last_state = ReservoirState(**{nm: backend.to_tensor(np.ascontiguousarray(tensors[f"__infer_last_state_{nm}"], dtype=np.float32), "float32") for nm in ("x", "eligibility", "class_evidence") if f"__infer_last_state_{nm}" in tensors})
        if "__infer_last_x" in tensors:
            self._last_x = np.array(tensors["__infer_last_x"], dtype=np.float32, copy=True)
        for attr in ("_clip_low", "_clip_high"):
            if f"__infer{attr}" in tensors:
                setattr(self, attr, np.array(tensors[f"__infer{attr}"], dtype=np.float64, copy=True))

    def get_diagnostics(self) -> dict[str, Any]:
        """Return regional forecasting diagnostics."""
        return dict(self._diagnostics)
