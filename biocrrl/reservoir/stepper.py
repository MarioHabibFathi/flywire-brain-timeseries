"""Backend-agnostic leaky-integrator reservoir stepper and streaming pooler."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import numpy as np
import torch

from biocrrl.connectome.cache import ConnectomeCache, get_default_cache
from biocrrl.core.assertions import assert_frozen_substrate, assert_nb_state
from biocrrl.core.config import ReservoirConfig
from biocrrl.core.contracts import ExtractedCircuit, ReservoirState
from biocrrl.core.protocols import ComputeBackend
from biocrrl.core.seeds import SeedRegistry
from biocrrl.readouts.pooling import PoolMode, SequencePoolAccumulator
from biocrrl.readouts.projection import ProjectionOperator
from biocrrl.reservoir.input_encoder import InputEncoder

_POOL_MODE_MAP: dict[str, tuple[PoolMode, bool]] = {
    "multiscale": ("multiscale", False),
    "mean": ("mean", False),
    "terminal": ("terminal", False),
    "projected_multiscale": ("multiscale", True),
    "projected_mean": ("mean", True),
    "projected_terminal": ("terminal", True),
}


def _normalize_subset_indices(
    neuron_subset: np.ndarray | torch.Tensor | None,
    n_neurons: int,
) -> np.ndarray | None:
    if neuron_subset is None:
        return None
    if isinstance(neuron_subset, torch.Tensor):
        arr = neuron_subset.detach().cpu().numpy()
    else:
        arr = np.asarray(neuron_subset)
    idx = np.asarray(arr, dtype=np.int64).reshape(-1)
    if idx.size == 0:
        raise ValueError("neuron_subset must be non-empty when provided.")
    if int(idx.min()) < 0 or int(idx.max()) >= n_neurons:
        raise ValueError(f"neuron_subset indices must lie in [0, {n_neurons}).")
    return idx


class ReservoirStepper:
    """Backend-agnostic O(N * B) streaming leaky-integrator reservoir stepper."""

    def __init__(
        self,
        circuit: ExtractedCircuit,
        encoder: InputEncoder,
        backend: ComputeBackend,
        reservoir_cfg: ReservoirConfig,
        seeds: SeedRegistry,
        cache: ConnectomeCache | None = None,
    ) -> None:
        if encoder.spec.n_neurons != circuit.n_neurons:
            raise ValueError(
                f"InputEncoder n_neurons ({encoder.spec.n_neurons}) != "
                f"circuit n_neurons ({circuit.n_neurons})."
            )
        self.circuit = circuit
        self.encoder = encoder
        self.backend = backend
        self.reservoir_cfg = reservoir_cfg
        self.seeds = seeds
        resolved_cache = cache if cache is not None else get_default_cache()
        self.w_conn_view = resolved_cache.get_backend_sparse_view(circuit, backend)
        assert_frozen_substrate(self.w_conn_view, name="W_conn")

    def init_state(
        self,
        batch_size: int,
        n_plastic_edges: int = 0,
        n_classes: int = 0,
    ) -> ReservoirState:
        """Allocate zeroed fast per-sequence state with (N, B) neuron-major layout."""
        b = int(batch_size)
        if b <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        x = self.backend.zeros((self.circuit.n_neurons, b), "float32")
        eligibility = (
            self.backend.zeros((int(n_plastic_edges), b), "float32")
            if int(n_plastic_edges) > 0
            else None
        )
        class_evidence = (
            self.backend.zeros((int(n_classes), b), "float32")
            if int(n_classes) > 0
            else None
        )
        return ReservoirState(x=x, eligibility=eligibility, class_evidence=class_evidence)

    def step_frame(
        self,
        state: ReservoirState,
        u_db: Any,
        k_sub: int = 1,
        sigma_noise: float | None = None,
        extra_drive_nb: Any | None = None,
        w_sparse_override: Any | None = None,
        noise_rng: np.random.Generator | None = None,
    ) -> ReservoirState:
        """Advance reservoir state across k_sub micro-steps holding u_db constant."""
        assert_nb_state(state.x, self.circuit.n_neurons, name="state.x")
        batch_size = int(state.x.shape[1])

        drive_nb = self.encoder.project_input(u_db, self.backend)
        if extra_drive_nb is not None:
            extra_t = self.backend.to_tensor(extra_drive_nb, dtype="float32")
            assert_nb_state(
                extra_t,
                self.circuit.n_neurons,
                batch_size=batch_size,
                name="extra_drive_nb",
            )
            drive_nb = drive_nb + extra_t

        w_mat = self.w_conn_view if w_sparse_override is None else w_sparse_override
        assert_frozen_substrate(w_mat, name="w_sparse")
        eff_noise = (
            float(self.reservoir_cfg.sigma_noise)
            if sigma_noise is None
            else float(sigma_noise)
        )
        n_sub = max(1, int(k_sub))

        for _ in range(n_sub):
            if eff_noise > 0.0 and noise_rng is not None:
                noise_np = (
                    eff_noise * noise_rng.standard_normal((self.circuit.n_neurons, batch_size))
                ).astype(np.float32)
                state.x = self.backend.reservoir_step(
                    w_mat,
                    state.x,
                    drive_nb,
                    alpha=self.reservoir_cfg.alpha,
                    activation=self.reservoir_cfg.activation,
                    bias=self.reservoir_cfg.bias,
                    noise_nb=self.backend.to_tensor(noise_np, "float32"),
                )
            else:
                state.x = self.backend.reservoir_step(
                    w_mat,
                    state.x,
                    drive_nb,
                    alpha=self.reservoir_cfg.alpha,
                    activation=self.reservoir_cfg.activation,
                    bias=self.reservoir_cfg.bias,
                    noise_std=eff_noise,
                )
        return state

    def harvest_batch_pooled(
        self,
        batch_u_tdb: Any,
        lengths: Any,
        washouts: Any,
        pooling_mode: str = "multiscale",
        k_sub: int = 1,
        sigma_noise: float = 0.0,
        projector: ProjectionOperator | None = None,
        neuron_subset: np.ndarray | torch.Tensor | None = None,
        out_dtype: str = "float32",
        noise_rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Stream a (T_max, D, B) batch in O(N * B) VRAM into pooled host features."""
        if pooling_mode not in _POOL_MODE_MAP:
            raise ValueError(
                f"Unsupported pooling_mode {pooling_mode!r}; "
                f"expected one of {sorted(_POOL_MODE_MAP)}."
            )
        base_mode, is_projected = _POOL_MODE_MAP[pooling_mode]
        if is_projected and projector is None:
            raise ValueError(f"projector is required for pooling_mode={pooling_mode!r}.")

        subset_idx = _normalize_subset_indices(neuron_subset, self.circuit.n_neurons)
        if is_projected and subset_idx is not None:
            raise ValueError("neuron_subset cannot be combined with projected_* pooling.")

        shape = getattr(batch_u_tdb, "shape", None)
        if shape is None or len(shape) != 3:
            raise ValueError(f"batch_u_tdb must be 3D (T, D, B), got shape={shape!r}.")
        t_max, n_ch, batch_size = int(shape[0]), int(shape[1]), int(shape[2])
        if n_ch != self.encoder.spec.n_channels:
            raise ValueError(
                f"Input channel mismatch: expected {self.encoder.spec.n_channels}, got {n_ch}."
            )

        if is_projected:
            assert projector is not None
            n_features = projector.d_proj
        elif subset_idx is not None:
            n_features = int(subset_idx.size)
        else:
            n_features = self.circuit.n_neurons

        acc = SequencePoolAccumulator(
            n_features=n_features,
            lengths=lengths,
            washouts=washouts,
            mode=base_mode,
            out_dtype=out_dtype,
        )
        state = self.init_state(batch_size)
        subset_torch: torch.Tensor | None = None

        ctx = torch.no_grad() if self.backend.name == "pytorch" else nullcontext()
        with ctx:
            for t in range(t_max):
                if isinstance(batch_u_tdb, torch.Tensor):
                    u_t = batch_u_tdb[t].contiguous()
                elif isinstance(batch_u_tdb, np.ndarray):
                    u_t = np.ascontiguousarray(batch_u_tdb[t], dtype=np.float32)
                else:
                    u_t = batch_u_tdb[t]

                self.step_frame(
                    state,
                    u_t,
                    k_sub=k_sub,
                    sigma_noise=sigma_noise,
                    noise_rng=noise_rng,
                )
                if is_projected:
                    assert projector is not None
                    obs_state = projector.project_with_backend(state.x, self.backend)
                elif subset_idx is not None:
                    if isinstance(state.x, torch.Tensor):
                        if subset_torch is None:
                            subset_torch = torch.as_tensor(
                                subset_idx, dtype=torch.long, device=state.x.device
                            )
                        obs_state = state.x.index_select(0, subset_torch)
                    else:
                        obs_state = self.backend.to_numpy(state.x)[subset_idx]
                else:
                    obs_state = state.x

                acc.observe_step(t, obs_state)

        return acc.finalize()
