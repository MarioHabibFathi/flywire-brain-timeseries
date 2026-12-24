"""Non-destructive cloned forgetting probe observer (v14.3 §8.3, v14.4 §3.3)."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch

from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit
from biocrrl.readouts.primal_ridge import StreamingPrimalRidge
from biocrrl.readouts.projection import ProjectionOperator
from biocrrl.reservoir.plasticity import CopyOnWriteSynapses
from biocrrl.reservoir.stepper import ReservoirStepper


def _normalize_u_ref(u_ref: np.ndarray, n_channels: int) -> np.ndarray:
    arr = np.asarray(u_ref, dtype=np.float64)
    if arr.ndim == 1:
        if n_channels != 1:
            raise ValueError(f"Expected {n_channels} channels, got 1D u_ref.")
        arr = arr.reshape(1, -1)
    elif arr.ndim == 2:
        if arr.shape[0] == n_channels:
            pass
        elif arr.shape[1] == n_channels:
            arr = arr.T
        else:
            raise ValueError(
                f"u_ref shape {arr.shape} does not match n_channels={n_channels}."
            )
    else:
        raise ValueError(f"u_ref must be 1D or 2D, got shape {arr.shape}.")

    if arr.shape[1] < 20:
        raise ValueError(f"u_ref must have T_ref >= 20, got {arr.shape[1]}.")
    return np.ascontiguousarray(arr, dtype=np.float64)


class ForgettingProbeObserver:
    """Non-destructive cloned forgetting probe implementing TrainingObserver."""

    def __init__(
        self,
        u_ref: np.ndarray,
        stepper: ReservoirStepper,
        projector: ProjectionOperator,
        *,
        probe_every: int = 5000,
        washout_steps: int = 50,
        fit_end_step: int = 1000,
        lambda0: float = 1e-4,
        k_sub: int = 1,
        live_predict_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.u_ref = _normalize_u_ref(u_ref, stepper.encoder.spec.n_channels)
        self.stepper = stepper
        self.projector = projector
        self.probe_every = int(probe_every)
        self.washout_steps = int(washout_steps)
        self.fit_end_step = int(fit_end_step)
        self.lambda0 = float(lambda0)
        self.k_sub = max(1, int(k_sub))
        self.live_predict_fn = live_predict_fn
        self.history: list[dict[str, float]] = []
        self._theta_ref_0: tuple[np.ndarray, np.ndarray] | None = None
        self._r_mse_rep_0: float | None = None

    def evaluate_snapshot(
        self,
        step: int,
        cow_synapses: CopyOnWriteSynapses | None = None,
    ) -> dict[str, float]:
        """Evaluate R_MSE_rep, R_MSE_frozen, R_MSE_coupled on a detached CoW snapshot."""
        snapshot = cow_synapses.clone_snapshot() if cow_synapses is not None else None
        w_override = snapshot.sparse_view() if snapshot is not None else None
        probe_state = self.stepper.init_state(1)

        d_in, t_ref = int(self.u_ref.shape[0]), int(self.u_ref.shape[1])
        d_proj = int(self.projector.d_proj)
        z_all = np.empty((t_ref, d_proj), dtype=np.float64)

        backend = self.stepper.backend
        ctx = torch.no_grad() if backend.name == "pytorch" else nullcontext()
        with ctx:
            for t in range(t_ref):
                u_t = np.ascontiguousarray(self.u_ref[:, t].reshape(d_in, 1), dtype=np.float32)
                self.stepper.step_frame(
                    probe_state,
                    u_t,
                    k_sub=self.k_sub,
                    sigma_noise=0.0,
                    w_sparse_override=w_override,
                )
                z_t = backend.to_numpy(self.projector.project_with_backend(probe_state.x, backend))
                z_all[t] = z_t.reshape(-1).astype(np.float64, copy=False)

        if t_ref >= self.fit_end_step + 10:
            w = self.washout_steps
            split = self.fit_end_step
            coupled_start = min(500, split)
        else:
            w = min(self.washout_steps, t_ref // 5)
            split = w + max(4, (t_ref - w) // 2)
            coupled_start = w + max(1, (t_ref - w) // 4)

        probe = StreamingPrimalRidge(lambda0=self.lambda0)
        probe.fit(z_all[w : split - 1], self.u_ref[:, w + 1 : split].T)

        pred_rep = np.asarray(probe.predict_raw(z_all[split - 1 : t_ref - 1]), dtype=np.float64)
        y_rep = self.u_ref[:, split:t_ref].T
        r_mse_rep = float(np.mean((pred_rep - y_rep) ** 2))

        if self._theta_ref_0 is None:
            self._theta_ref_0 = (probe.weights.copy(), probe.bias.copy())
        w0, b0 = self._theta_ref_0
        pred_frozen = z_all[w : t_ref - 1] @ w0.T + b0
        y_frozen = self.u_ref[:, w + 1 : t_ref].T
        r_mse_frozen = float(np.mean((pred_frozen - y_frozen) ** 2))

        if self.live_predict_fn is not None:
            pred_coupled = np.asarray(
                self.live_predict_fn(z_all[coupled_start - 1 : t_ref - 1]),
                dtype=np.float64,
            )
            if pred_coupled.ndim == 1:
                pred_coupled = pred_coupled.reshape(-1, 1)
            y_coupled = self.u_ref[:, coupled_start:t_ref].T
            r_mse_coupled = float(np.mean((pred_coupled - y_coupled) ** 2))
        else:
            r_mse_coupled = float("nan")

        if self._r_mse_rep_0 is None:
            self._r_mse_rep_0 = r_mse_rep
        rel_forgetting = (r_mse_rep - self._r_mse_rep_0) / max(self._r_mse_rep_0, 1e-12)

        record = {
            "step": float(step),
            "r_mse_rep": r_mse_rep,
            "r_mse_frozen": r_mse_frozen,
            "r_mse_coupled": r_mse_coupled,
            "rel_forgetting": float(rel_forgetting),
        }
        self.history.append(record)
        return record

    def on_fit_start(self, circuit: ExtractedCircuit, plan: ExecutionPlan) -> None:
        """Handle fit start event (no-op for probe observer)."""

    def on_fallback_triggered(self, reason: str, plan: ExecutionPlan) -> None:
        """Handle hardware fallback event (no-op for probe observer)."""

    def on_step_end(
        self,
        step: int,
        metrics: dict[str, float],
        cow_synapses: Any = None,
    ) -> None:
        """Trigger cloned forgetting probe at step 0 and every probe_every steps."""
        if step == 0 or (self.probe_every > 0 and step % self.probe_every == 0):
            self.evaluate_snapshot(step, cow_synapses=cow_synapses)

    def on_rollout_end(self, rollout: int, metrics: dict[str, float]) -> None:
        """Handle rollout end event (no-op for probe observer)."""

    def on_fit_end(self, diagnostics: dict[str, Any]) -> None:
        """Handle fit end event (no-op for probe observer)."""
