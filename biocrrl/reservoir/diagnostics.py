"""Echo-State Property, differential perturbation, latency, and SNR diagnostics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from biocrrl.core.contracts import ReservoirState
from biocrrl.reservoir.stepper import ReservoirStepper

# The arrival pass has no noise, so any activity is signal. On the full brain, states two or three
# synapses from the input settle near 1e-5; this only has to stay above float32 rounding.
_ARRIVAL_THRESHOLD = 1e-6


class _OnlineVariance:
    """O(N) streaming float64 Welford variance accumulator across time steps."""

    def __init__(self, n_neurons: int) -> None:
        self.count = 0
        self.mean = np.zeros(n_neurons, dtype=np.float64)
        self.m2 = np.zeros(n_neurons, dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        self.count += 1
        x64 = x.astype(np.float64, copy=False)
        delta = x64 - self.mean
        self.mean += delta / float(self.count)
        self.m2 += delta * (x64 - self.mean)

    def variance(self) -> np.ndarray:
        if self.count <= 1:
            return np.zeros_like(self.mean)
        return self.m2 / float(self.count)


def check_echo_state_property(
    stepper: ReservoirStepper,
    n_steps: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify noiseless Echo-State Property via paired unit-norm initial states."""
    n_neurons = stepper.circuit.n_neurons
    n_channels = stepper.encoder.spec.n_channels
    if n_neurons == 0:
        return {"esp_delta": 0.0, "esp_passed": True}

    rng = np.random.default_rng(int(seed))
    x0 = rng.standard_normal(n_neurons).astype(np.float64)
    x0 /= np.linalg.norm(x0) + 1e-12
    x1 = rng.standard_normal(n_neurons).astype(np.float64)
    x1 /= np.linalg.norm(x1) + 1e-12

    x_pair = np.ascontiguousarray(np.column_stack([x0, x1]), dtype=np.float32)
    state = ReservoirState(x=stepper.backend.to_tensor(x_pair, "float32"))
    u_seq = rng.uniform(
        -math.sqrt(3.0), math.sqrt(3.0), size=(max(1, int(n_steps)), n_channels)
    ).astype(np.float32)

    for t in range(u_seq.shape[0]):
        u_col = u_seq[t]
        u_db = np.ascontiguousarray(np.column_stack([u_col, u_col]), dtype=np.float32)
        stepper.step_frame(state, u_db, k_sub=1, sigma_noise=0.0)

    x_final = stepper.backend.to_numpy(state.x).astype(np.float64, copy=False)
    delta = float(
        np.linalg.norm(x_final[:, 0] - x_final[:, 1])
        / (np.linalg.norm(x_final[:, 0]) + 1e-12)
    )
    passed = bool(np.isfinite(delta) and delta < 1e-3)
    return {"esp_delta": delta, "esp_passed": passed}


def compute_perturbation_and_snr_diagnostics(
    stepper: ReservoirStepper,
    u_dt: np.ndarray,
    k_sub: int = 1,
    sigma_noise: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute noiseless arrival latency, evoked active/saturation fractions, and SNR (dB)."""
    u_arr = np.asarray(u_dt, dtype=np.float32)
    n_ch = stepper.encoder.spec.n_channels
    if u_arr.ndim == 1 and n_ch == 1:
        u_arr = u_arr.reshape(1, -1)
    if u_arr.ndim != 2 or u_arr.shape[0] != n_ch:
        raise ValueError(f"Expected u_dt shape ({n_ch}, T), got {u_arr.shape}.")
    t_steps = int(u_arr.shape[1])
    if t_steps <= 0:
        raise ValueError("u_dt must have T >= 1 time steps.")

    n_neurons = stepper.circuit.n_neurons
    p_np = np.asarray(stepper.circuit.primary_neuropils, dtype=str)
    unique_nps, inv = np.unique(p_np, return_inverse=True)
    np_counts = np.bincount(inv, minlength=len(unique_nps)).astype(np.float64)
    arrival_latency: dict[str, int | None] = {str(name): None for name in unique_nps}

    eff_noise = (
        float(stepper.reservoir_cfg.sigma_noise)
        if sigma_noise is None
        else float(sigma_noise)
    )
    zero_cost_delta = eff_noise == 0.0 and float(stepper.reservoir_cfg.bias) == 0.0

    var_delta = _OnlineVariance(n_neurons)
    var_noise = _OnlineVariance(n_neurons)
    active_fracs: list[float] = []
    sat_fracs: list[float] = []

    # Pass 1: noiseless sweep for exact unpolluted per-neuropil arrival latency
    state_clean = stepper.init_state(1)
    for t in range(t_steps):
        u_col = np.ascontiguousarray(u_arr[:, t : t + 1], dtype=np.float32)
        stepper.step_frame(state_clean, u_col, k_sub=k_sub, sigma_noise=0.0)
        x_clean = stepper.backend.to_numpy(state_clean.x)[:, 0]
        mean_abs_np = (
            np.bincount(inv, weights=np.abs(x_clean).astype(np.float64), minlength=len(unique_nps))
            / np_counts
        )
        for idx, np_name in enumerate(unique_nps):
            key = str(np_name)
            if arrival_latency[key] is None and float(mean_abs_np[idx]) > _ARRIVAL_THRESHOLD:
                arrival_latency[key] = t + 1

        if zero_cost_delta:
            abs_x = np.abs(x_clean)
            active_fracs.append(float(np.mean(abs_x > 1e-4)))
            sat_fracs.append(float(np.mean(abs_x > 0.95)))
            var_delta.update(x_clean)

    # Pass 2 (only when noise != 0 or bias != 0): paired [u_t, 0] pass with shared xi_t
    if not zero_cost_delta:
        rng = np.random.default_rng(int(seed))
        state_pair = stepper.init_state(2)
        u_zero = np.zeros(n_ch, dtype=np.float32)
        n_sub = max(1, int(k_sub))

        for t in range(t_steps):
            u_db = np.ascontiguousarray(
                np.column_stack([u_arr[:, t], u_zero]), dtype=np.float32
            )
            drive_nb = stepper.encoder.project_input(u_db, stepper.backend)
            for _ in range(n_sub):
                if eff_noise > 0.0:
                    xi_1 = (eff_noise * rng.standard_normal((n_neurons, 1))).astype(np.float32)
                    xi_2 = np.ascontiguousarray(
                        np.concatenate([xi_1, xi_1], axis=1), dtype=np.float32
                    )
                    noise_t = stepper.backend.to_tensor(xi_2, "float32")
                else:
                    noise_t = None
                state_pair.x = stepper.backend.reservoir_step(
                    stepper.w_conn_view,
                    state_pair.x,
                    drive_nb,
                    alpha=stepper.reservoir_cfg.alpha,
                    activation=stepper.reservoir_cfg.activation,
                    bias=stepper.reservoir_cfg.bias,
                    noise_nb=noise_t,
                )

            x_pair = stepper.backend.to_numpy(state_pair.x)
            x_u = x_pair[:, 0]
            x_0 = x_pair[:, 1]
            delta_x = np.abs(x_u - x_0)
            active_fracs.append(float(np.mean(delta_x > 1e-4)))
            sat_fracs.append(float(np.mean(np.abs(x_u) > 0.95)))
            var_delta.update(x_u - x_0)
            var_noise.update(x_0)

    sig_np = np.bincount(inv, weights=var_delta.variance(), minlength=len(unique_nps))
    noi_np = np.bincount(inv, weights=var_noise.variance(), minlength=len(unique_nps))
    snr_db: dict[str, float] = {
        str(name): float(10.0 * math.log10(max(float(sig_np[idx]), 1e-30) / (float(noi_np[idx]) + 1e-20)))
        for idx, name in enumerate(unique_nps)
    }

    return {
        "mean_active_signal_fraction": float(np.mean(active_fracs)),
        "max_active_signal_fraction": float(np.max(active_fracs)),
        "mean_saturation_fraction": float(np.mean(sat_fracs)),
        "arrival_latency_by_neuropil": arrival_latency,
        "snr_db_by_neuropil": snr_db,
    }
