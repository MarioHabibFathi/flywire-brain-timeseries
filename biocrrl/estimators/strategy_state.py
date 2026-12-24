"""Capture and restore of fitted strategy state for .biocrrl archives (Memento)."""

from __future__ import annotations

from typing import Any

import numpy as np

from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit, ReservoirState
from biocrrl.preprocessing import ForecastStandardScaler
from biocrrl.strategies import _shared as strategy_shared

_AC_KEYS: tuple[str, ...] = ("trunk_w", "trunk_b", "ln_weight", "ln_bias", "policy_w", "policy_b", "value_w", "value_b")


def _pack(tensors: dict[str, np.ndarray], bool_keys: list[str], key: str, arr: Any) -> None:
    np_arr = np.ascontiguousarray(np.asarray(arr))
    if np_arr.dtype == np.bool_:
        tensors[key] = np_arr.astype(np.uint8)
        bool_keys.append(key)
    else:
        tensors[key] = np_arr


def _collect_inference_extras(strategy: Any, tensors: dict[str, np.ndarray], bool_keys: list[str]) -> dict[str, Any]:
    meta: dict[str, Any] = {"n_channels_": int(getattr(strategy, "n_channels_", 0)), "stream_step": int(getattr(strategy, "_stream_step", 0))}
    if (ch_mask := getattr(strategy, "_channel_is_mask", None)) is not None:
        _pack(tensors, bool_keys, "__infer_channel_is_mask", np.asarray(ch_mask, dtype=bool))
    if (horizons := getattr(strategy, "horizons_", None)) is not None:
        meta["horizons_"] = [int(h) for h in horizons]
    for attr in ("_last_z", "_last_x", "_clip_low", "_clip_high"):
        if (val := getattr(strategy, attr, None)) is not None:
            _pack(tensors, bool_keys, f"__infer{attr}", np.asarray(val, dtype=np.float64))
    if (sc := getattr(strategy, "scaler_", None)) is not None and sc.mean_ is not None:
        for nm, arr in (("mean", sc.mean_), ("scale", sc.scale_), ("std", sc.std_), ("channel_is_mask", np.asarray(sc.channel_is_mask_, dtype=bool))):
            _pack(tensors, bool_keys, f"__infer_scaler_{nm}", arr)
    if (st := getattr(strategy, "_last_state", None)) is not None and (bk := getattr(strategy, "backend_", None)) is not None:
        for nm in ("x", "eligibility", "class_evidence"):
            if (buf := getattr(st, nm, None)) is not None:
                _pack(tensors, bool_keys, f"__infer_last_state_{nm}", bk.to_numpy(buf).astype(np.float32, copy=False))
    if (sv := getattr(strategy, "solver_", None)) is not None:
        _pack(tensors, bool_keys, "__infer_solver_weights", sv.weights)
        _pack(tensors, bool_keys, "__infer_solver_bias", sv.bias)
        meta["solver_meta"] = {"lambda0": float(sv.lambda0), "chunk_cols": int(sv.chunk_cols), "temperature": float(sv.temperature), "force_dual": bool(sv.force_dual), "effective_lambda_": float(sv.effective_lambda_)}
    if (rg := getattr(strategy, "ridge_", None)) is not None:
        _pack(tensors, bool_keys, "__infer_ridge_weights", rg.weights)
        _pack(tensors, bool_keys, "__infer_ridge_bias", rg.bias)
        meta["ridge_meta"] = {"lambda0": float(rg.lambda0), "fixed_lambda": rg.fixed_lambda, "temperature": float(rg.temperature), "effective_lambda_": float(rg.effective_lambda_ or 0.0), "n_samples": int(rg.n_samples)}
    if (rls := getattr(strategy, "rls_", None)) is not None:
        for k in ("R_prec", "P_cov", "S_cross", "theta", "mu_z0", "sigma_z0"):
            _pack(tensors, bool_keys, f"__infer_rls_{k}", getattr(rls.state, k).detach().cpu().numpy())
        meta["rls_meta"] = {"d_feat": int(rls.d_feat), "d_out": int(rls.d_out), "lambda_rls": float(rls.lambda_rls), "lambda_reg": float(rls.lambda_reg), "bias_reg": float(rls.bias_reg), "cholesky_refresh_interval": int(rls.cholesky_refresh_interval), "temperature": float(rls.temperature), "n_steps": int(rls.state.n_steps)}
    if (cow := getattr(strategy, "cow_synapses_", None)) is not None:
        _pack(tensors, bool_keys, "__infer_cow_plastic_values", cow.plastic_values_numpy())
        meta["cow_n_updates"], meta["cow_last_spectral_radius"] = int(cow.n_updates), float(cow.last_spectral_radius)
    if (eng := getattr(strategy, "plasticity_engine_", None)) is not None and (bk := getattr(strategy, "backend_", None)) is not None:
        ls = eng.learner_state
        _pack(tensors, bool_keys, "__infer_plasticity_x_bar_post", bk.to_numpy(ls.x_bar_post).astype(np.float32, copy=False))
        if ls.u_mean_target is not None:
            _pack(tensors, bool_keys, "__infer_plasticity_u_mean_target", ls.u_mean_target)
        meta["plasticity_meta"] = {"r_bar": float(ls.r_bar), "s_r": float(ls.s_r), "sigma_target_sq": float(ls.sigma_target_sq), "n_updates": int(ls.n_updates), "initialised": bool(ls.initialised)}
    return meta


def _restore_strategy_state(
    strategy: Any, cfg: BioCRRLConfig, circuit: ExtractedCircuit, plan: ExecutionPlan,
    raw_state: dict[str, Any], tensors: dict[str, np.ndarray], metadata: dict[str, Any],
) -> None:
    if hasattr(strategy, "load_state"):
        strategy.load_state(raw_state, circuit=circuit, plan=plan, tensors=tensors, metadata=metadata)
        return
    infer_meta = metadata.get("inference_meta", {})
    n_ch = max(1, int(infer_meta.get("n_channels_", 0)))
    is_plastic = hasattr(strategy, "cow_synapses_") or "plastic_values" in raw_state or "__infer_cow_plastic_values" in tensors
    if is_plastic:
        seeds, backend, encoder, stepper, cow, engine, projector, _, _ = strategy_shared._build_plastic_pipeline(cfg, circuit, n_ch, plan)
        if (p_vals := raw_state.get("plastic_values", tensors.get("__infer_cow_plastic_values"))) is not None:
            cow.load_plastic_values(p_vals)
        cow.n_updates = int(infer_meta.get("cow_n_updates", 0))
        cow.last_spectral_radius = float(infer_meta.get("cow_last_spectral_radius", circuit.spectral_radius_scaled))
    else:
        seeds, backend, encoder, stepper, projector = strategy_shared._build_base_pipeline(cfg, circuit, n_ch, plan)
        cow, engine = None, None
    subset = strategy_shared._resolve_output_subset(circuit, cfg, plan, encoder)

    for attr, val in (("plan_", plan), ("n_channels_", n_ch), ("backend_", backend), ("stepper_", stepper), ("projector_", projector), ("subset_", subset), ("cow_synapses_", cow)):
        if hasattr(strategy, attr):
            setattr(strategy, attr, val)
    if hasattr(strategy, "_channel_is_mask"):
        strategy._channel_is_mask = tensors["__infer_channel_is_mask"].astype(bool) if "__infer_channel_is_mask" in tensors else None
    if hasattr(strategy, "classes_") and "classes" in raw_state:
        strategy.classes_ = raw_state["classes"]
    if hasattr(strategy, "_diagnostics"):
        strategy._diagnostics = dict(metadata.get("diagnostics_summary", {}))
    if hasattr(strategy, "_stream_step"):
        strategy._stream_step = int(infer_meta.get("stream_step", 0))
    if hasattr(strategy, "horizons_") and "horizons_" in infer_meta:
        strategy.horizons_ = tuple(int(h) for h in infer_meta["horizons_"])

    if engine is not None and hasattr(strategy, "plasticity_engine_"):
        pm, ls = infer_meta.get("plasticity_meta", {}), engine.learner_state
        if "__infer_plasticity_x_bar_post" in tensors:
            ls.x_bar_post = backend.to_tensor(tensors["__infer_plasticity_x_bar_post"], "float32")
        if "__infer_plasticity_u_mean_target" in tensors:  # absent in archives saved before the target-variance fix
            ls.u_mean_target = np.array(tensors["__infer_plasticity_u_mean_target"], dtype=np.float64, copy=True)
        ls.r_bar, ls.s_r, ls.sigma_target_sq = float(pm.get("r_bar", 0.0)), float(pm.get("s_r", 1.0)), float(pm.get("sigma_target_sq", 1.0))
        ls.n_updates, ls.initialised = int(pm.get("n_updates", 0)), bool(pm.get("initialised", False))
        strategy.plasticity_engine_ = engine

    if hasattr(strategy, "solver_") and ("__infer_solver_weights" in tensors or "weights" in raw_state):
        sm = infer_meta.get("solver_meta", {})
        sv = strategy_shared.rd.ColumnChunkedDualRidge(float(sm.get("lambda0", cfg.readout.lambda0)), int(sm.get("chunk_cols", plan.gram_chunk_cols)), float(sm.get("temperature", raw_state.get("temperature", 1.0))), bool(sm.get("force_dual", False)))
        sv._weights = np.array(tensors.get("__infer_solver_weights", raw_state.get("weights")), dtype=np.float64, copy=True)
        sv._bias = np.array(tensors.get("__infer_solver_bias", raw_state.get("bias")), dtype=np.float64, copy=True)
        sv.effective_lambda_ = float(sm.get("effective_lambda_", raw_state.get("effective_lambda", 0.0)))
        strategy.solver_ = sv

    if hasattr(strategy, "actor_critic_"):
        pfx = "" if "trunk_w" in raw_state else ("ac_" if "ac_trunk_w" in raw_state else None)
        if pfx is not None and len(ac_w := {k: raw_state[f"{pfx}{k}"] for k in _AC_KEYS if f"{pfx}{k}" in raw_state}) == len(_AC_KEYS):
            ac = strategy_shared.rl.DualBackendActorCritic(int(ac_w["trunk_w"].shape[1]), int(ac_w["policy_w"].shape[0]), int(ac_w["trunk_w"].shape[0]), plan.backend, plan.device, seeds.int_seed("ppo") + 2)
            ac.load_weights_numpy(ac_w)
            strategy.actor_critic_ = ac

    for attr, key, dt in (("w_fb_", "w_fb", np.float32), ("probe_w_", "probe_w", np.float64), ("probe_b_", "probe_b", np.float64), ("w1_", "w1", np.float64), ("b1_", "b1", np.float64)):
        if hasattr(strategy, attr) and key in raw_state:
            setattr(strategy, attr, np.array(raw_state[key], dtype=dt, copy=True))
    if hasattr(strategy, "probe_beta_") and "probe_beta" in raw_state:
        strategy.probe_beta_ = float(raw_state["probe_beta"])

    if hasattr(strategy, "scaler_") and "__infer_scaler_mean" in tensors:
        sc = ForecastStandardScaler()
        sc.mean_, sc.scale_, sc.std_ = (np.array(tensors[f"__infer_scaler_{n}"], dtype=np.float64, copy=True) for n in ("mean", "scale", "std"))
        sc.channel_is_mask_, sc.n_channels_ = np.array(tensors["__infer_scaler_channel_is_mask"], dtype=bool, copy=True), int(tensors["__infer_scaler_mean"].shape[0])
        strategy.scaler_ = sc

    if hasattr(strategy, "ridge_") and "__infer_ridge_weights" in tensors:
        rm = infer_meta.get("ridge_meta", {})
        rg = strategy_shared.rd.StreamingPrimalRidge(float(rm.get("lambda0", cfg.readout.lambda0)), rm.get("fixed_lambda"), float(rm.get("temperature", 1.0)))
        rg.W_out_, rg.b_out_ = np.array(tensors["__infer_ridge_weights"], dtype=np.float64, copy=True), np.array(tensors["__infer_ridge_bias"], dtype=np.float64, copy=True)
        rg.effective_lambda_, rg.n_samples = float(rm.get("effective_lambda_", 0.0)), int(rm.get("n_samples", 1))
        rg.d_feat_, rg.d_out_ = int(rg.W_out_.shape[1]), int(rg.W_out_.shape[0])
        strategy.ridge_ = rg

    if hasattr(strategy, "rls_") and "__infer_rls_theta" in tensors:
        rm = infer_meta["rls_meta"]
        rls = strategy_shared.rd.PrecisionStabilisedRLS(int(rm["d_feat"]), int(rm["d_out"]), float(rm["lambda_rls"]), float(rm["lambda_reg"]), float(rm["bias_reg"]), int(rm["cholesky_refresh_interval"]), float(rm["temperature"]))
        for k, dst in (("R_prec", rls._R), ("P_cov", rls._P), ("S_cross", rls._S), ("theta", rls._theta), ("mu_z0", rls._mu_z0), ("sigma_z0", rls._sigma_z0)):
            np.copyto(dst, np.asarray(tensors[f"__infer_rls_{k}"], dtype=np.float64))
        rls.state.n_steps = int(rm["n_steps"])
        strategy.rls_ = rls

    if hasattr(strategy, "_last_state") and "__infer_last_state_x" in tensors:
        strategy._last_state = ReservoirState(**{nm: backend.to_tensor(np.ascontiguousarray(tensors[f"__infer_last_state_{nm}"], dtype=np.float32), "float32") for nm in ("x", "eligibility", "class_evidence") if f"__infer_last_state_{nm}" in tensors})
    for attr in ("_last_z", "_clip_low", "_clip_high"):
        if hasattr(strategy, attr) and f"__infer{attr}" in tensors:
            setattr(strategy, attr, np.array(tensors[f"__infer{attr}"], dtype=np.float64, copy=True))
