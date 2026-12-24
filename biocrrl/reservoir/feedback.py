"""Closed-loop class-evidence and predictive-coding feedback (v14.3 §7.4)."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch

from biocrrl.core.contracts import ExtractedCircuit, ReservoirState
from biocrrl.core.seeds import SeedRegistry
from biocrrl.readouts.pooling import SequencePoolAccumulator
from biocrrl.readouts.projection import ProjectionOperator
from biocrrl.reservoir.stepper import _POOL_MODE_MAP, ReservoirStepper, _normalize_subset_indices


def _to_int32_host(values: Any) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy()
    elif hasattr(values, "numpy") and not isinstance(values, np.ndarray):
        arr = np.asarray(values.numpy())
    else:
        arr = np.asarray(values)
    return np.asarray(arr, dtype=np.int32).reshape(-1)


def build_class_feedback_matrix(
    circuit: ExtractedCircuit,
    n_classes: int,
    gamma_fb: float,
    seeds: SeedRegistry,
) -> np.ndarray:
    """Build deterministic (N, C) float32 class-evidence feedback projection W_fb."""
    n_c = int(n_classes)
    if n_c <= 0:
        raise ValueError(f"n_classes must be positive, got {n_classes}.")
    w_fb = np.zeros((int(circuit.n_neurons), n_c), dtype=np.float32)
    if circuit.associative_indices is not None and circuit.associative_indices.numel() > 0:
        s_assoc = circuit.associative_indices.detach().cpu().numpy().astype(np.int64)
    else:
        s_assoc = np.arange(int(circuit.n_neurons), dtype=np.int64)

    rng = np.random.default_rng(seeds.int_seed("w_in") + 7919)
    v = rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), size=(s_assoc.size, n_c))
    scaled = v * (float(gamma_fb) / math.sqrt(float(n_c)))
    w_fb[s_assoc, :] = scaled.astype(np.float32)
    return w_fb


def compute_calibrated_evidence(logits_bc: np.ndarray, beta: float) -> np.ndarray:
    """Compute centered calibrated class-evidence matrix of shape (C, B) in float32."""
    logits = np.asarray(logits_bc, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] <= 0:
        raise ValueError(f"logits_bc must be 2D (B, C) with C > 0, got {logits.shape}.")
    n_c = logits.shape[1]
    scaled = float(beta) * logits
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    probs = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    return np.ascontiguousarray((probs - (1.0 / float(n_c))).T, dtype=np.float32)


def polyak_blend_weights(
    prev_w: np.ndarray,
    prev_b: np.ndarray,
    new_w: np.ndarray,
    new_b: np.ndarray,
    polyak_alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend readout weights and bias across feedback refinement rounds in float64."""
    a = float(polyak_alpha)
    w_blend = (1.0 - a) * np.asarray(prev_w, dtype=np.float64) + a * np.asarray(
        new_w, dtype=np.float64
    )
    b_blend = (1.0 - a) * np.asarray(prev_b, dtype=np.float64) + a * np.asarray(
        new_b, dtype=np.float64
    )
    return np.ascontiguousarray(w_blend, dtype=np.float64), np.ascontiguousarray(
        b_blend, dtype=np.float64
    )


def _compute_feedback_drive(w_fb_t: Any, evidence_cb: Any, backend_name: str) -> Any:
    if isinstance(w_fb_t, torch.Tensor):
        return torch.matmul(w_fb_t, evidence_cb)
    if backend_name == "tensorflow":
        import tensorflow as tf  # strictly lazy import

        return tf.matmul(w_fb_t, evidence_cb)
    return w_fb_t @ evidence_cb


def harvest_closed_loop_classification_batch(
    stepper: ReservoirStepper,
    batch_u_tdb: Any,
    lengths: Any,
    washouts: Any,
    projector: ProjectionOperator,
    w_fb_nc: np.ndarray,
    probe_w: np.ndarray,
    probe_b: np.ndarray,
    beta: float,
    *,
    pooling_mode: str = "projected_multiscale",
    neuron_subset: np.ndarray | None = None,
    k_sub: int = 1,
    out_dtype: str = "float32",
) -> np.ndarray:
    """Stream (T_max, D, B) classification batch with closed-loop class-evidence feedback."""
    if pooling_mode not in _POOL_MODE_MAP:
        raise ValueError(
            f"Unsupported pooling_mode {pooling_mode!r}; expected one of {sorted(_POOL_MODE_MAP)}."
        )
    base_mode, is_projected = _POOL_MODE_MAP[pooling_mode]
    subset_idx = _normalize_subset_indices(neuron_subset, stepper.circuit.n_neurons)
    if is_projected and subset_idx is not None:
        raise ValueError("neuron_subset cannot be combined with projected_* pooling.")

    shape = getattr(batch_u_tdb, "shape", None)
    if shape is None or len(shape) != 3:
        raise ValueError(f"batch_u_tdb must be 3D (T, D, B), got shape={shape!r}.")
    t_max, n_ch, batch_size = int(shape[0]), int(shape[1]), int(shape[2])
    if n_ch != stepper.encoder.spec.n_channels:
        raise ValueError(
            f"Input channel mismatch: expected {stepper.encoder.spec.n_channels}, got {n_ch}."
        )

    w_fb_np = np.asarray(w_fb_nc, dtype=np.float32)
    if w_fb_np.ndim != 2 or w_fb_np.shape[0] != stepper.circuit.n_neurons:
        raise ValueError(
            f"w_fb_nc must have shape ({stepper.circuit.n_neurons}, C), got {w_fb_np.shape}."
        )
    n_classes = int(w_fb_np.shape[1])
    probe_w_f64 = np.asarray(probe_w, dtype=np.float64)
    probe_b_f64 = np.asarray(probe_b, dtype=np.float64).reshape(-1)
    washouts_np = _to_int32_host(washouts)

    if is_projected:
        n_features = projector.d_proj
    elif subset_idx is not None:
        n_features = int(subset_idx.size)
    else:
        n_features = stepper.circuit.n_neurons

    acc = SequencePoolAccumulator(
        n_features=n_features,
        lengths=lengths,
        washouts=washouts_np,
        mode=base_mode,
        out_dtype=out_dtype,
    )
    backend = stepper.backend
    w_fb_t = backend.to_tensor(w_fb_np, "float32")
    state = stepper.init_state(batch_size, n_classes=n_classes)
    subset_torch: torch.Tensor | None = None

    ctx = torch.no_grad() if backend.name == "pytorch" else nullcontext()
    with ctx:
        for t in range(t_max):
            if isinstance(batch_u_tdb, torch.Tensor):
                u_t = batch_u_tdb[t].contiguous()
            elif isinstance(batch_u_tdb, np.ndarray):
                u_t = np.ascontiguousarray(batch_u_tdb[t], dtype=np.float32)
            else:
                u_t = batch_u_tdb[t]

            extra_drive_nb = _compute_feedback_drive(w_fb_t, state.class_evidence, backend.name)
            stepper.step_frame(
                state,
                u_t,
                k_sub=k_sub,
                sigma_noise=0.0,
                extra_drive_nb=extra_drive_nb,
            )

            z_proj_nb = projector.project_with_backend(state.x, backend)
            active = t >= washouts_np
            if np.any(active):
                z_t = backend.to_numpy(z_proj_nb).T.astype(np.float64, copy=False)
                logits_t = z_t @ probe_w_f64.T + probe_b_f64
                e_cb = compute_calibrated_evidence(logits_t, beta)
                if not np.all(active):
                    e_cb[:, ~active] = 0.0
                state.class_evidence = backend.to_tensor(e_cb, "float32")
            else:
                state.class_evidence = backend.zeros((n_classes, batch_size), "float32")

            if is_projected:
                obs_state = z_proj_nb
            elif subset_idx is not None:
                if isinstance(state.x, torch.Tensor):
                    if subset_torch is None:
                        subset_torch = torch.as_tensor(
                            subset_idx, dtype=torch.long, device=state.x.device
                        )
                    obs_state = state.x.index_select(0, subset_torch)
                else:
                    obs_state = backend.to_numpy(state.x)[subset_idx]
            else:
                obs_state = state.x

            acc.observe_step(t, obs_state)

    return acc.finalize()


def roll_closed_loop_forecast_series(
    stepper: ReservoirStepper,
    projector: ProjectionOperator,
    u_scaled_dt: np.ndarray,
    washout: int,
    w1_df: np.ndarray,
    b1_d: np.ndarray,
    gamma_fb: float,
    *,
    k_sub: int = 1,
    clip_low: np.ndarray | None = None,
    clip_high: np.ndarray | None = None,
) -> tuple[np.ndarray, ReservoirState]:
    """Roll (D, T) forecast series under damped predictive-coding closed-loop feedback."""
    u_arr = np.asarray(u_scaled_dt, dtype=np.float64)
    if u_arr.ndim != 2:
        raise ValueError(f"u_scaled_dt must be 2D (D, T), got shape {u_arr.shape}.")
    n_ch, t_total = int(u_arr.shape[0]), int(u_arr.shape[1])
    if n_ch != stepper.encoder.spec.n_channels:
        raise ValueError(
            f"Channel mismatch: expected {stepper.encoder.spec.n_channels}, got {n_ch}."
        )
    w_int = int(washout)
    if w_int < 0 or w_int >= t_total:
        raise ValueError(f"washout must satisfy 0 <= washout < T ({t_total}), got {washout}.")

    w1 = np.asarray(w1_df, dtype=np.float64)
    b1 = np.asarray(b1_d, dtype=np.float64).reshape(-1)
    g_fb = float(gamma_fb)

    state = stepper.init_state(1)
    z_post = np.empty((t_total - w_int, projector.d_proj), dtype=np.float64)
    u_hat = np.zeros(n_ch, dtype=np.float64)

    ctx = torch.no_grad() if stepper.backend.name == "pytorch" else nullcontext()
    with ctx:
        for t in range(t_total):
            u_eff = np.ascontiguousarray(
                (u_arr[:, t] - g_fb * u_hat).reshape(n_ch, 1), dtype=np.float32
            )
            stepper.step_frame(state, u_eff, k_sub=k_sub, sigma_noise=0.0)
            z_t = (
                stepper.backend.to_numpy(
                    projector.project_with_backend(state.x, stepper.backend)
                )
                .reshape(-1)
                .astype(np.float64, copy=False)
            )
            if t >= w_int:
                z_post[t - w_int] = z_t
            u_hat = w1 @ z_t + b1
            if clip_low is not None or clip_high is not None:
                u_hat = np.clip(u_hat, clip_low, clip_high)

    return z_post, state
