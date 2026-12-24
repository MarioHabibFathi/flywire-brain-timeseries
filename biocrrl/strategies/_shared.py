"""Internal Tier 2C shared helpers for the S1-S5 strategies."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch

import biocrrl.preprocessing as prep
import biocrrl.readouts as rd
import biocrrl.reservoir as res
from biocrrl import rl
from biocrrl.backends import BackendFactory
from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit, ReservoirState
from biocrrl.core.exceptions import BioCRRLError
from biocrrl.core.protocols import RewardOracle, TrainingObserver
from biocrrl.core.seeds import SeedRegistry
from biocrrl.reservoir.stepper import _POOL_MODE_MAP, _normalize_subset_indices

Normaliser = Callable[[Any, bool], tuple[list[np.ndarray], np.ndarray | None]]


def _notify(observers: tuple[TrainingObserver, ...], hook: str, *args: Any) -> None:
    for obs in observers:
        getattr(obs, hook)(*args)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def _to_channel_time(y: Any) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64)
    arr = arr[np.newaxis, :] if arr.ndim == 1 else arr
    if arr.ndim != 2 or min(arr.shape) < 1 or not np.isfinite(arr).all():
        raise ValueError(f"Forecast target must be finite 1D or 2D array, got shape {arr.shape}.")
    return arr


def _full_length_normalise(X: Any, append_observed_mask: bool) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Interpolate and z-normalise over the whole series, for strategies that read all of it."""
    X_imp, ch_mask = prep.impute_missing_temporal(X, append_observed_mask=append_observed_mask)
    return prep.normalize_input_collection(prep.znormalise_series(X_imp, channel_is_mask=ch_mask)), ch_mask


def _early_normaliser(cfg: BioCRRLConfig) -> Normaliser:
    """Input scaling for early stopping (S1, S3), chosen by cfg.input.early_norm_mode."""
    return prep.EARLY_NORMALISERS[cfg.input.early_norm_mode]


def _early_items(X: Any, cfg: BioCRRLConfig, n_channels: int) -> list[np.ndarray]:
    """Normalise prediction inputs for early stopping (S1, S3) and check the channel count."""
    items, _ = _early_normaliser(cfg)(X, cfg.input.append_observed_mask)
    if int(items[0].shape[0]) != n_channels:
        raise BioCRRLError(f"Channel mismatch: expected {n_channels}, got {items[0].shape[0]}.")
    return items


def _prepare_classification_data(
    X: Any, y: Any, cfg: BioCRRLConfig, label: str, normaliser: Normaliser = _full_length_normalise
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], np.ndarray | None, int]:
    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or y_arr.shape[0] < 1:
        raise ValueError(f"y must be non-empty 1D array, got shape {y_arr.shape}.")
    classes, y_enc = np.unique(y_arr, return_inverse=True)
    n_classes = int(classes.shape[0])
    if n_classes < 2:
        raise ValueError(f"{label} classification requires >= 2 classes, got {n_classes}.")
    Y_onehot = np.eye(n_classes, dtype=np.float64)[y_enc]
    items, ch_mask = normaliser(X, cfg.input.append_observed_mask)
    return classes, y_enc, Y_onehot, items, ch_mask, int(items[0].shape[0])


def _prepare_forecast_series(y: Any) -> tuple[np.ndarray, int, int, int, int, prep.ForecastStandardScaler, np.ndarray]:
    y_dt = _to_channel_time(y)
    d_ch, t_len = y_dt.shape
    washout = int(prep.compute_safe_washout(t_len))
    t_post = t_len - washout
    if t_post < 2:
        raise ValueError(f"Series length {t_len} too short after washout {washout}.")
    scaler = prep.ForecastStandardScaler().fit(y_dt)
    return y_dt, d_ch, t_len, washout, t_post, scaler, np.asarray(scaler.transform(y_dt), dtype=np.float64)


def _build_forecast_oracle(cfg: BioCRRLConfig, u_scaled: np.ndarray, seed: int) -> RewardOracle:
    """Seal the standardised (D, T) targets behind the configured permutation control."""
    st = cfg.strategy
    return rl.build_reward_oracle(
        forecast_targets_dt=u_scaled, sigma_train=1.0, gamma_f=st.gamma_f, c_obs=st.c_obs, r_max=st.r_max,
        permutation_control=st.permutation_control, seed=seed,
    )


def _score_online_step(oracle: RewardOracle, engine: res.ThreeFactorPlasticityEngine, t: int, y_t: np.ndarray, y_hat: np.ndarray) -> float:
    """Score the forecast of step t first, then let the engine learn the target statistics from y_t."""
    reward = float(oracle.score_online_forecast(t, y_hat, engine.learner_state.sigma_target_sq))
    engine.update_target_statistics(y_t)
    return reward


def _resolve_output_subset(circuit: ExtractedCircuit, cfg: BioCRRLConfig, plan: ExecutionPlan, encoder: res.InputEncoder) -> np.ndarray | None:
    """Neurons read by an unprojected readout for cfg.readout.population; None means all of them."""
    if plan.pooling_mode.startswith("projected_"):
        return None
    if cfg.readout.population == "output" and circuit.output_neuron_indices.numel() >= 10:
        return circuit.output_neuron_indices.detach().cpu().numpy().astype(np.int32)
    if cfg.readout.population == "non_sensory":
        cand = np.setdiff1d(np.arange(circuit.n_neurons, dtype=np.int32), encoder.spec.injected_indices)
        return cand if cand.size > 0 else None
    return None


def _build_base_pipeline(cfg: BioCRRLConfig, circuit: ExtractedCircuit, n_ch: int, plan: ExecutionPlan) -> tuple[SeedRegistry, Any, res.InputEncoder, res.ReservoirStepper, Any]:
    seeds = SeedRegistry(cfg.seed)
    backend = BackendFactory.create(plan.backend, device=plan.device)
    encoder = res.InputEncoder.build(circuit, n_ch, cfg.input, seeds)
    stepper = res.ReservoirStepper(circuit, encoder, backend, cfg.reservoir, seeds)
    p_set = cfg.plasticity.plastic_set if cfg.plasticity.plastic_set == "kc_mbon" else "none"
    projector = rd.ProjectionFactory.create(
        circuit.n_neurons, d_proj=cfg.readout.d_proj, k_proj=cfg.readout.k_proj,
        plastic_set=p_set, target_indices=circuit.kc_mbon_map.unique_post_neurons, seed=seeds.int_seed("phi"),
    )
    return seeds, backend, encoder, stepper, projector


def _build_plastic_pipeline(
    cfg: BioCRRLConfig, circuit: ExtractedCircuit, n_ch: int, plan: ExecutionPlan
) -> tuple[SeedRegistry, Any, res.InputEncoder, res.ReservoirStepper, res.CopyOnWriteSynapses, res.ThreeFactorPlasticityEngine, Any, str, bool]:
    seeds = SeedRegistry(cfg.seed)
    backend = BackendFactory.create(plan.backend, device=plan.device)
    encoder = res.InputEncoder.build(circuit, n_ch, cfg.input, seeds)
    stepper = res.ReservoirStepper(circuit, encoder, backend, cfg.reservoir, seeds)
    pmap, eff_set, fell_back = res.resolve_plastic_edge_map(circuit, cfg.plasticity.plastic_set)
    cow = res.CopyOnWriteSynapses(circuit, backend, stepper.w_conn_view, pmap, eff_set, seed=seeds.int_seed("plastic"))
    engine = res.ThreeFactorPlasticityEngine(circuit, backend, cow, cfg.plasticity)
    projector = rd.ProjectionFactory.create(
        circuit.n_neurons, d_proj=cfg.readout.d_proj, k_proj=cfg.readout.k_proj,
        plastic_set=("kc_mbon" if eff_set == "kc_mbon" else "none"), target_indices=pmap.unique_post_neurons, seed=seeds.int_seed("phi"),
    )
    return seeds, backend, encoder, stepper, cow, engine, projector, eff_set, fell_back


def _harvest_pooled_with_sparse(stepper: res.ReservoirStepper, items: list[np.ndarray], plan: ExecutionPlan, projector: Any, subset: np.ndarray | None, w_sparse: Any) -> np.ndarray:
    base_mode, is_proj = _POOL_MODE_MAP[plan.pooling_mode]
    subset_idx = _normalize_subset_indices(subset, stepper.circuit.n_neurons)
    n_feat = projector.d_proj if is_proj else (int(subset_idx.size) if subset_idx is not None else stepper.circuit.n_neurons)
    backend, chunks = stepper.backend, []
    ctx = torch.no_grad() if backend.name == "pytorch" else nullcontext()
    with ctx:
        for b in prep.iter_padded_batches(items, batch_size=plan.batch_size, shuffle=False, device="cpu"):
            acc = rd.SequencePoolAccumulator(n_feat, b.lengths, b.washouts, mode=base_mode, out_dtype=plan.host_feature_dtype)
            st = stepper.init_state(int(b.lengths.shape[0]))
            for t in range(int(b.u.shape[0])):
                stepper.step_frame(st, b.u[t].contiguous(), k_sub=plan.k_sub, sigma_noise=0.0, w_sparse_override=w_sparse)
                obs = projector.project_with_backend(st.x, backend) if is_proj else (backend.to_numpy(st.x)[subset_idx] if subset_idx is not None else st.x)
                acc.observe_step(t, obs)
            chunks.append(acc.finalize())
    return np.concatenate(chunks, axis=0)


def _harvest_cache_with_sparse(stepper: res.ReservoirStepper, projector: Any, items: list[np.ndarray], batch_size: int, k_sub: int, w_sparse: Any) -> rl.JaggedTrajectoryCache:
    m_seq, d_proj, backend = len(items), int(projector.d_proj), stepper.backend
    per_seq_z: list[np.ndarray | None] = [None] * m_seq
    lengths_all, washouts_all = np.zeros(m_seq, dtype=np.int32), np.zeros(m_seq, dtype=np.int32)
    ctx = torch.no_grad() if backend.name == "pytorch" else nullcontext()
    with ctx:
        for b in prep.iter_padded_batches(items, batch_size=batch_size, shuffle=False, device="cpu"):
            sids = b.seq_ids.detach().cpu().numpy().astype(np.int64)
            lens = b.lengths.detach().cpu().numpy().astype(np.int32)
            washs = b.washouts.detach().cpu().numpy().astype(np.int32)
            for idx_b, sid in enumerate(sids):
                lengths_all[sid], washouts_all[sid] = lens[idx_b], washs[idx_b]
                per_seq_z[sid] = np.empty((int(lens[idx_b] - washs[idx_b]), d_proj), dtype=np.float32)
            st = stepper.init_state(int(sids.size))
            for t in range(int(b.u.shape[0])):
                stepper.step_frame(st, b.u[t].contiguous(), k_sub=k_sub, sigma_noise=0.0, w_sparse_override=w_sparse)
                act = np.flatnonzero((t >= washs) & (t < lens))
                if act.size == 0:
                    continue
                z_np = np.asarray(backend.to_numpy(projector.project_with_backend(st.x, backend)), dtype=np.float32)
                for idx_b in act:
                    buf = per_seq_z[int(sids[idx_b])]
                    assert buf is not None
                    buf[t - int(washs[idx_b]), :] = z_np[:, idx_b]
    t_eff = (lengths_all - washouts_all).astype(np.int32)
    offsets = np.zeros(m_seq + 1, dtype=np.int64)
    np.cumsum(t_eff, dtype=np.int64, out=offsets[1:])
    bufs = [buf for buf in per_seq_z if buf is not None]
    z_flat = np.concatenate(bufs, axis=0) if bufs else np.empty((0, d_proj), dtype=np.float32)
    return rl.JaggedTrajectoryCache(z_flat, offsets, lengths_all, washouts_all, t_eff, d_proj, m_seq)


def _run_oof_cv_logits(
    X_feat: np.ndarray, Y_onehot: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]], omega: np.ndarray | None,
    lambda0: float, chunk_cols: int,
) -> np.ndarray:
    """Raw ridge outputs of every row, each from a readout that never saw that row."""
    oof = np.empty((X_feat.shape[0], Y_onehot.shape[1]), dtype=np.float64)
    for tr_idx, va_idx in folds:
        w_tr = None if omega is None else omega[tr_idx]
        oof[va_idx] = rd.ColumnChunkedDualRidge(lambda0=lambda0, chunk_cols=chunk_cols).fit(X_feat[tr_idx], Y_onehot[tr_idx], sample_weights=w_tr).predict_raw(X_feat[va_idx])
    return oof


def _fit_ridge_and_beta(
    X_feat: np.ndarray, Y_onehot: np.ndarray, y_enc: np.ndarray, omega: np.ndarray | None,
    split_plan: prep.SplitPlan, cfg: BioCRRLConfig, chunk_cols: int, *, use_cv: bool = False,
) -> tuple[rd.ColumnChunkedDualRidge, float]:
    """Fit the sequence readout and its temperature; with use_cv, pick lambda0 from the grid by OOF accuracy first."""
    ro, lam, oof = cfg.readout, float(cfg.readout.lambda0), None
    if use_cv and split_plan.n_splits > 0:
        best_acc = -1.0
        for cand in ro.lambda_grid:
            cand_oof = _run_oof_cv_logits(X_feat, Y_onehot, split_plan.folds, omega, float(cand), chunk_cols)
            acc = float(np.mean(np.argmax(cand_oof, axis=-1) == y_enc))
            if acc > best_acc:
                best_acc, lam, oof = acc, float(cand), cand_oof
    solver = rd.ColumnChunkedDualRidge(lambda0=lam, chunk_cols=chunk_cols).fit(X_feat, Y_onehot, sample_weights=omega)
    beta = float(ro.default_beta)
    if ro.calibrate_temperature and split_plan.n_splits > 0:
        oof = _run_oof_cv_logits(X_feat, Y_onehot, split_plan.folds, omega, lam, chunk_cols) if oof is None else oof
        beta = float(rd.TemperatureCalibrator(default_beta=ro.default_beta).fit(oof, y_enc))
    solver.set_temperature(beta)
    return solver, beta


def _init_plastic_stream_state(
    stepper: res.ReservoirStepper, backend: Any, projector: Any, cow: res.CopyOnWriteSynapses,
    engine: res.ThreeFactorPlasticityEngine, u_scaled: np.ndarray, washout: int, plan: ExecutionPlan, cfg: BioCRRLConfig,
) -> tuple[ReservoirState, np.ndarray]:
    state, w_view = stepper.init_state(1, n_plastic_edges=cow.n_plastic_edges), cow.sparse_view()
    for t in range(washout + 1):
        stepper.step_frame(state, u_scaled[:, t : t + 1].astype(np.float32), k_sub=plan.k_sub, sigma_noise=0.0, w_sparse_override=w_view)
        if t == washout:
            engine.accumulate_eligibility(state, tau_e=cfg.plasticity.tau_e, continuous_baseline=True)
    return state, backend.to_numpy(projector.project_with_backend(state.x, backend))[:, 0].astype(np.float64)


def _fit_forecast_readout(
    cfg: BioCRRLConfig, mode: str, Z: np.ndarray, u_scaled: np.ndarray, washout: int, t_post: int, d_proj: int, d_ch: int
) -> tuple[rd.StreamingPrimalRidge | None, rd.PrecisionStabilisedRLS | None]:
    """Fit the readout of one forecast mode on states Z[i], reached after reading frame washout + i.

    `direct` fits one head per horizon h on all t_post - h pairs available for it; `mimo` solves all
    horizons jointly on the t_post - H rows they share. Both give (H * D) outputs, horizon by horizon.
    """
    if mode in ("direct", "mimo"):
        h = int(cfg.task.horizon)
        n_rows = t_post - h
        if n_rows < 1:
            raise ValueError(f"t_post ({t_post}) must exceed horizon ({h}).")
        if mode == "direct":
            return rd.StreamingPrimalRidge.stack([
                rd.StreamingPrimalRidge(lambda0=cfg.readout.lambda0).fit(Z[: t_post - k], u_scaled[:, washout + k :].T)
                for k in range(1, h + 1)
            ]), None
        y_multi = np.stack([u_scaled[:, washout + i + 1 : washout + i + 1 + h].T.reshape(-1) for i in range(n_rows)])
        return rd.StreamingPrimalRidge(lambda0=cfg.readout.lambda0).fit(Z[:n_rows], y_multi), None
    if mode == "recursive":
        return rd.StreamingPrimalRidge(lambda0=cfg.readout.lambda0).fit(Z[:-1], u_scaled[:, washout + 1 :].T), None
    if mode == "adaptive":
        rls = rd.PrecisionStabilisedRLS(d_proj, d_ch, cfg.readout.lambda_rls, cfg.readout.lambda_reg)
        rls.fit_warmup_scaler(Z[: min(int(cfg.readout.rls_warmup_steps), len(Z))])
        rls.update_batch(Z[:-1], u_scaled[:, washout + 1 :].T)
        return None, rls
    raise ValueError(f"Unsupported forecast_mode: {mode!r}.")


def _predict_horizons(ridge: rd.StreamingPrimalRidge, z_cur: np.ndarray, fh: np.ndarray, horizon: int, n_channels: int) -> np.ndarray:
    """Read (D, len(fh)) forecasts from a direct or mimo readout trained up to `horizon`."""
    if int(fh.max()) > int(horizon):
        raise ValueError(f"Requested max horizon {int(fh.max())} > trained horizon {int(horizon)}.")
    flat = np.asarray(ridge.predict_raw(z_cur[None, :]), dtype=np.float64)[0]
    return flat.reshape(int(horizon), n_channels).T[:, fh - 1]


def _predict_one_step(ridge: rd.StreamingPrimalRidge, z_cur: np.ndarray, n_channels: int) -> np.ndarray:
    """1-step forecast (D,) from any forecast ridge: horizon 1 always comes first in the output."""
    return np.asarray(ridge.predict_raw(z_cur[None, :]), dtype=np.float64)[0][:n_channels]
