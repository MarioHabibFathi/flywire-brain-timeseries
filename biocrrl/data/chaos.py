"""Chaotic dynamical-system benchmarks (Protocols A & B) via pure-NumPy RK4."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class ChaosProtocolADataset:
    """Stationary chaotic time-series split (70% train / 10% val / 20% test)."""

    system: str
    u_train: np.ndarray
    u_val: np.ndarray
    u_test: np.ndarray
    dt_sample: float
    lyapunov_max: float
    lyapunov_time_samples: float


@dataclass(frozen=True)
class ChaosProtocolBDataset:
    """Non-stationary drifting chaotic benchmark with stationary warmup & ref."""

    system: str
    u_warmup: np.ndarray
    u_ref: np.ndarray
    u_stream: np.ndarray
    drift_param_trace: np.ndarray
    dt_sample: float
    lyapunov_max: float


def _split_protocol_a(
    trajectory: np.ndarray, system: str, dt_sample: float, lyapunov_max: float
) -> ChaosProtocolADataset:
    """Split a (D, T) trajectory chronologically 70% / 10% / 20%."""
    total = trajectory.shape[1]
    n_tr, n_va = int(0.70 * total), int(0.10 * total)
    return ChaosProtocolADataset(
        system=system,
        u_train=trajectory[:, :n_tr].copy(),
        u_val=trajectory[:, n_tr : n_tr + n_va].copy(),
        u_test=trajectory[:, n_tr + n_va :].copy(),
        dt_sample=float(dt_sample),
        lyapunov_max=float(lyapunov_max),
        lyapunov_time_samples=float(1.0 / (lyapunov_max * dt_sample)),
    )


def _build_protocol_b(
    system: str,
    u_warmup: np.ndarray,
    u_stream: np.ndarray,
    drift_param_trace: np.ndarray,
    dt_sample: float,
    lyapunov_max: float,
) -> ChaosProtocolBDataset:
    n_ref = min(2_000, u_warmup.shape[1])
    return ChaosProtocolBDataset(
        system=system,
        u_warmup=u_warmup,
        u_ref=u_warmup[:, :n_ref].copy(),
        u_stream=u_stream,
        drift_param_trace=drift_param_trace,
        dt_sample=float(dt_sample),
        lyapunov_max=float(lyapunov_max),
    )


def _u_delayed_lagrange4(
    buf: np.ndarray, buf_len: int, step_cursor: int, delay_in_steps: float
) -> float:
    """4-point Lagrange cubic interpolation on circular delay buffer."""
    target_pos = float(step_cursor) - delay_in_steps
    idx_floor = int(np.floor(target_pos))
    p0 = min(idx_floor - 1, step_cursor - 3)
    x = target_pos - float(p0)

    v0, v1 = float(buf[p0 % buf_len]), float(buf[(p0 + 1) % buf_len])
    v2, v3 = float(buf[(p0 + 2) % buf_len]), float(buf[(p0 + 3) % buf_len])
    xm1, xm2, xm3 = x - 1.0, x - 2.0, x - 3.0
    return (
        (-xm1 * xm2 * xm3 / 6.0) * v0
        + (x * xm2 * xm3 / 2.0) * v1
        + (-x * xm1 * xm3 / 2.0) * v2
        + (x * xm1 * xm2 / 6.0) * v3
    )


def _mg_rk4_step(
    buf: np.ndarray,
    buf_len: int,
    cursor: int,
    delay_steps: float,
    beta: float,
    gamma: float,
    dt_cont: float,
) -> tuple[float, int]:
    """Advance Mackey-Glass DDE by one RK4 step dt_cont."""
    u_curr = float(buf[cursor % buf_len])
    u_del1 = _u_delayed_lagrange4(buf, buf_len, cursor, delay_steps)
    k1 = beta * u_del1 / (1.0 + u_del1**10) - gamma * u_curr

    u_del_mid = _u_delayed_lagrange4(buf, buf_len, cursor, delay_steps - 0.5)
    c_mid = beta * u_del_mid / (1.0 + u_del_mid**10)
    k2 = c_mid - gamma * (u_curr + 0.5 * dt_cont * k1)
    k3 = c_mid - gamma * (u_curr + 0.5 * dt_cont * k2)

    u_del4 = _u_delayed_lagrange4(buf, buf_len, cursor, delay_steps - 1.0)
    k4 = beta * u_del4 / (1.0 + u_del4**10) - gamma * (u_curr + dt_cont * k3)

    u_next = u_curr + (dt_cont / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    next_cursor = cursor + 1
    buf[next_cursor % buf_len] = u_next
    return u_next, next_cursor


def generate_mackey_glass(
    protocol: Literal["A", "B"] = "A",
    n_samples_a: int = 25_000,
    n_warmup_b: int = 5_000,
    n_stream_b: int = 20_000,
    n_transient: int = 1_000,
    beta: float = 0.2,
    gamma: float = 0.1,
    tau_stationary: float = 17.0,
    tau_max: float = 30.0,
    dt_cont: float = 0.1,
    subsample: int = 10,
    u_init: float = 1.2,
    tau_drift_range: tuple[float, float] = (17.0, 30.0),
) -> ChaosProtocolADataset | ChaosProtocolBDataset:
    """Generate Mackey-Glass DDE trajectory under Protocol A or Protocol B.

    Protocol B drifts tau(n) = mid + half * sin(2 pi n / 10^4) over tau_drift_range; the default (17, 30) gives the
    spec's 23.5 + 6.5 sin(...) (v14.3 §8.1.E). The history buffer is widened to the largest delay used.
    """
    if protocol not in ("A", "B"):
        raise ValueError(f"protocol must be 'A' or 'B', got {protocol!r}")
    lo, hi = (float(v) for v in tau_drift_range)
    if not 0.0 < lo <= hi:
        raise ValueError(f"tau_drift_range must satisfy 0 < low <= high, got {tau_drift_range}")
    tau_max = max(float(tau_max), float(tau_stationary), hi if protocol == "B" else 0.0)
    if tau_stationary > tau_max or tau_stationary < 0.0:
        raise ValueError(f"tau_stationary={tau_stationary} must be in [0, {tau_max}]")

    buf_len = int(np.ceil(tau_max / dt_cont)) + 4
    buf = np.full(buf_len, float(u_init), dtype=np.float64)
    cursor = 0
    delay_stat = tau_stationary / dt_cont
    dt_sample, lyapunov_max = dt_cont * subsample, 0.007

    def sample_block(n_samples: int, delay_trace: np.ndarray | None) -> np.ndarray:
        nonlocal cursor
        out = np.empty((1, n_samples), dtype=np.float64)
        for i in range(n_samples):
            d_steps = delay_stat if delay_trace is None else float(delay_trace[i]) / dt_cont
            u_val = 0.0
            for _ in range(subsample):
                u_val, cursor = _mg_rk4_step(buf, buf_len, cursor, d_steps, beta, gamma, dt_cont)
            out[0, i] = u_val
        return out

    for _ in range(n_transient * subsample):
        _, cursor = _mg_rk4_step(buf, buf_len, cursor, delay_stat, beta, gamma, dt_cont)

    if protocol == "A":
        return _split_protocol_a(sample_block(n_samples_a, None), "mackey_glass", dt_sample, lyapunov_max)

    u_warmup = sample_block(n_warmup_b, None)
    n_idx = np.arange(1, n_stream_b + 1, dtype=np.float64)
    tau_trace = 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.sin(2.0 * np.pi * n_idx / 10_000.0)
    if np.any(tau_trace > tau_max) or np.any(tau_trace < 0.0):
        raise ValueError("Drifting tau(n) exceeded [0, tau_max] buffer invariant")
    u_stream = sample_block(n_stream_b, tau_trace)
    return _build_protocol_b("mackey_glass", u_warmup, u_stream, tau_trace, dt_sample, lyapunov_max)


def _run_ode_protocol(
    system: str,
    protocol: Literal["A", "B"],
    u_init: np.ndarray,
    rhs_fn: Callable[[np.ndarray, float], np.ndarray],
    param_stationary: float,
    drift_fn: Callable[[np.ndarray], np.ndarray],
    counts: tuple[int, int, int, int],
    dt_cont: float,
    subsample: int,
    lyapunov_max: float,
) -> ChaosProtocolADataset | ChaosProtocolBDataset:
    """Shared RK4 driver for ODE benchmarks; counts=(n_a, n_warmup, n_stream, n_trans)."""
    if protocol not in ("A", "B"):
        raise ValueError(f"protocol must be 'A' or 'B', got {protocol!r}")
    n_samples_a, n_warmup_b, n_stream_b, n_transient = counts
    u = u_init.copy()
    dim = u.shape[0]
    dt_sample = dt_cont * subsample

    def rk4_step(state: np.ndarray, param: float) -> np.ndarray:
        k1 = rhs_fn(state, param)
        k2 = rhs_fn(state + 0.5 * dt_cont * k1, param)
        k3 = rhs_fn(state + 0.5 * dt_cont * k2, param)
        k4 = rhs_fn(state + dt_cont * k3, param)
        return state + (dt_cont / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def sample_ode(n_samples: int, p_trace: np.ndarray | None) -> np.ndarray:
        nonlocal u
        out = np.empty((dim, n_samples), dtype=np.float64)
        for i in range(n_samples):
            p_val = param_stationary if p_trace is None else float(p_trace[i])
            for _ in range(subsample):
                u = rk4_step(u, p_val)
            out[:, i] = u
        return out

    for _ in range(n_transient * subsample):
        u = rk4_step(u, param_stationary)

    if protocol == "A":
        return _split_protocol_a(sample_ode(n_samples_a, None), system, dt_sample, lyapunov_max)

    u_warmup = sample_ode(n_warmup_b, None)
    param_trace = drift_fn(np.arange(1, n_stream_b + 1, dtype=np.float64))
    u_stream = sample_ode(n_stream_b, param_trace)
    return _build_protocol_b(system, u_warmup, u_stream, param_trace, dt_sample, lyapunov_max)


def generate_lorenz63(
    protocol: Literal["A", "B"] = "A",
    n_samples_a: int = 25_000,
    n_warmup_b: int = 5_000,
    n_stream_b: int = 20_000,
    n_transient: int = 1_000,
    sigma: float = 10.0,
    beta: float = 8.0 / 3.0,
    rho_stationary: float = 28.0,
    dt_cont: float = 0.01,
    subsample: int = 2,
    rho_drift_range: tuple[float, float] = (24.0, 32.0),
) -> ChaosProtocolADataset | ChaosProtocolBDataset:
    """Generate 3D Lorenz-63 trajectory under Protocol A or Protocol B.

    Protocol B drifts rho(n) = mid + half * cos(2 pi n / 5000) over rho_drift_range; the default (24, 32) gives the
    spec's 28 + 4 cos(...) (v14.3 §8.1.E).
    """
    lo, hi = (float(v) for v in rho_drift_range)
    if lo > hi:
        raise ValueError(f"rho_drift_range must satisfy low <= high, got {rho_drift_range}")

    def rhs(u: np.ndarray, rho: float) -> np.ndarray:
        x, y, z = u[0], u[1], u[2]
        return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z], dtype=np.float64)

    return _run_ode_protocol(
        "lorenz63",
        protocol,
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
        rhs,
        rho_stationary,
        lambda n: 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.cos(2.0 * np.pi * n / 5_000.0),
        (n_samples_a, n_warmup_b, n_stream_b, n_transient),
        dt_cont,
        subsample,
        0.9056,
    )


def generate_lorenz96(
    protocol: Literal["A", "B"] = "A",
    dim: int = 8,
    n_samples_a: int = 25_000,
    n_warmup_b: int = 5_000,
    n_stream_b: int = 20_000,
    n_transient: int = 1_000,
    forcing_stationary: float = 8.0,
    dt_cont: float = 0.01,
    subsample: int = 5,
) -> ChaosProtocolADataset | ChaosProtocolBDataset:
    """Generate D-dimensional cyclic Lorenz-96 trajectory under Protocol A or B."""
    if dim < 4:
        raise ValueError(f"Lorenz-96 requires dim >= 4, got {dim}")
    u_init = np.full(dim, float(forcing_stationary), dtype=np.float64)
    u_init[0] += 0.01

    def rhs(u: np.ndarray, forcing: float) -> np.ndarray:
        return (np.roll(u, -1) - np.roll(u, 2)) * np.roll(u, 1) - u + forcing

    return _run_ode_protocol(
        "lorenz96",
        protocol,
        u_init,
        rhs,
        forcing_stationary,
        lambda n: 8.0 + 2.0 * np.sin(2.0 * np.pi * n / 5_000.0),
        (n_samples_a, n_warmup_b, n_stream_b, n_transient),
        dt_cont,
        subsample,
        1.67,
    )
