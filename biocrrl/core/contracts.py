"""Immutable structural substrates, fast sequence states, and persistent learner states."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch


def _zero_buffer(buf: Any, done_mask: Any | None) -> Any:
    """Reset a (M, B) state buffer fully or for masked batch columns."""
    if done_mask is None:
        if hasattr(buf, "zero_"):
            buf.zero_()
            return buf
        if isinstance(buf, np.ndarray):
            buf.fill(0)
            return buf
        return buf * 0

    if isinstance(buf, torch.Tensor):
        mask = (
            done_mask.to(device=buf.device, dtype=torch.bool)
            if isinstance(done_mask, torch.Tensor)
            else torch.as_tensor(done_mask, dtype=torch.bool, device=buf.device)
        )
        if mask.ndim == 0:
            if bool(mask.item()):
                buf.zero_()
        else:
            buf[:, mask.reshape(-1)] = 0
        return buf

    if isinstance(buf, np.ndarray):
        mask = np.asarray(done_mask, dtype=bool)
        if mask.ndim == 0:
            if bool(mask):
                buf.fill(0)
        else:
            buf[:, mask.reshape(-1)] = 0
        return buf

    # Immutable backend tensor (e.g. tf.Tensor) without importing tensorflow at Tier 0.
    if isinstance(done_mask, (bool, np.bool_)):
        return buf * 0 if done_mask else buf
    np_dtype = getattr(getattr(buf, "dtype", None), "as_numpy_dtype", np.float32)
    mask_arr = np.asarray(done_mask, dtype=bool)
    if mask_arr.ndim == 0:
        return buf * 0 if bool(mask_arr) else buf
    keep = (1 - mask_arr.astype(np_dtype)).reshape(1, -1)
    return buf * keep


@dataclass(frozen=True)
class PlasticEdgeIndexMap:
    """Copy-on-write CSR index mapping for plastic KC->MBON synapses."""

    csr_val_idx: torch.Tensor
    post_row_idx: torch.Tensor
    pre_col_idx: torch.Tensor
    unique_post_neurons: torch.Tensor
    w_static_row_norm_sq: torch.Tensor
    compartment_ids: torch.Tensor | None = None


@dataclass(frozen=True)
class ExtractedCircuit:
    """Immutable CPU-pinned flyweight circuit substrate extracted from FlyWire."""

    cache_key: str
    selection_query: str
    canonical_layer: Literal[1, 2, 3, 4, 5]
    member_of_layers: tuple[int, ...]
    neuropils: tuple[str, ...]
    n_neurons: int
    n_edges: int
    root_ids: np.ndarray
    primary_neuropils: np.ndarray
    dale_signs: torch.Tensor
    sensory_indices: dict[str, torch.Tensor]
    output_neuron_indices: torch.Tensor
    kc_mbon_map: PlasticEdgeIndexMap
    w_init_csr_cpu: torch.Tensor
    w_0_row_norms: torch.Tensor
    spectral_radius_raw: float
    spectral_radius_scaled: float
    esp_delta: float
    esp_passed: bool
    associative_indices: torch.Tensor | None = None
    dan_indices: dict[str, torch.Tensor] | None = None
    manifest_hash: str = ""
    # |sigma_u| * log(1 + C_uv) in CSR order. Kept only when weight_norm rescales rows, because the
    # biological magnitudes can then no longer be recovered from w_init_csr_cpu.
    raw_edge_magnitudes: np.ndarray | None = None
    # Leak rate the echo-state check (esp_delta, esp_passed) was run with; None when unknown or not run.
    esp_alpha: float | None = None


@dataclass(frozen=True)
class PaddedSequenceBatch:
    """Padded time-major neuron-batch input container with effective lengths."""

    u: torch.Tensor
    lengths: torch.Tensor
    washouts: torch.Tensor
    seq_ids: torch.Tensor

    @property
    def t_eff(self) -> torch.Tensor:
        """Return effective sequence lengths excluding washout steps."""
        return self.lengths - self.washouts


@dataclass
class ReservoirState:
    """Fast per-sequence reservoir state with neuron-major (N, B) layout."""

    x: Any
    eligibility: Any | None = None
    class_evidence: Any | None = None

    def reset_sequence(self, done_mask: Any | None = None) -> None:
        """Zero fast sequence buffers across all or selected batch elements."""
        self.x = _zero_buffer(self.x, done_mask)
        if self.eligibility is not None:
            self.eligibility = _zero_buffer(self.eligibility, done_mask)
        if self.class_evidence is not None:
            self.class_evidence = _zero_buffer(self.class_evidence, done_mask)


@dataclass
class PlasticityLearnerState:
    """Persistent across-sequence learner state for three-factor plasticity."""

    x_bar_post: Any
    r_bar: float = 0.0
    s_r: float = 1.0
    sigma_target_sq: float = 1.0
    n_updates: int = 0
    initialised: bool = False
    u_mean_target: np.ndarray | None = None


@dataclass
class RLSLearnerState:
    """Persistent across-sequence float64 learner state for online RLS readout."""

    R_prec: torch.Tensor
    P_cov: torch.Tensor
    S_cross: torch.Tensor
    theta: torch.Tensor
    mu_z0: torch.Tensor
    sigma_z0: torch.Tensor
    n_steps: int = 0


@dataclass(frozen=True)
class ResourceEstimate:
    """Estimated VRAM and host RAM footprint in megabytes."""

    vram_mb: float
    ram_mb: float
    breakdown: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionPlan:
    """Resolved runtime execution plan for a circuit and dataset budget."""

    backend: Literal["pytorch", "tensorflow"]
    device: str
    batch_size: int
    k_sub: int
    host_feature_dtype: Literal["float32", "float16"]
    pooling_mode: Literal[
        "multiscale",
        "mean",
        "terminal",
        "projected_multiscale",
        "projected_mean",
        "projected_terminal",
    ]
    gram_chunk_cols: int = 2048
    estimated_vram_mb: float = 0.0
    estimated_ram_mb: float = 0.0
    fallbacks_triggered: tuple[str, ...] = field(default_factory=tuple)
