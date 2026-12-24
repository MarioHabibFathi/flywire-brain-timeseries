"""Sensory input encoding, 4-tier fallback cascade, and fan-in normalization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from biocrrl.core.assertions import assert_nb_state
from biocrrl.core.config import InputConfig
from biocrrl.core.contracts import ExtractedCircuit
from biocrrl.core.protocols import ComputeBackend
from biocrrl.core.seeds import SeedRegistry


@dataclass(frozen=True)
class EncodedInputSpec:
    """Immutable specification of encoded input projection W_in (N, D)."""

    n_neurons: int
    n_channels: int
    w_in_scipy: sp.csr_matrix
    injected_indices: np.ndarray
    n_injected: int
    n_inj_min: int
    resolved_mode: str
    resolved_sensory_pool: str
    fallback_tier: int
    channel_fan_in: np.ndarray

    @property
    def w_in_dense(self) -> np.ndarray:
        """Materialize dense float32 (N, D) array when D <= 256."""
        if self.n_channels > 256:
            raise ValueError(
                f"w_in_dense is restricted to n_channels <= 256, got {self.n_channels}."
            )
        return self.w_in_scipy.toarray().astype(np.float32, copy=False)


def _get_pool(
    circuit: ExtractedCircuit,
    pool_key: str,
    sensory_set: str,
    n_inj_min: int,
) -> np.ndarray:
    """Retrieve sorted unique local neuron indices for a sensory pool."""
    if sensory_set == "afferent" and f"{pool_key}_afferent" in circuit.sensory_indices:
        aff = circuit.sensory_indices[f"{pool_key}_afferent"].detach().cpu().numpy()
        if aff.size >= n_inj_min:
            return np.unique(aff.astype(np.int32))
    base = circuit.sensory_indices.get(pool_key)
    if base is None:
        return np.empty(0, dtype=np.int32)
    return np.unique(base.detach().cpu().numpy().astype(np.int32))


def _union_pools(
    circuit: ExtractedCircuit,
    keys: tuple[str, ...],
    sensory_set: str,
    n_inj_min: int,
) -> np.ndarray:
    """Return sorted unique union across multiple sensory pools."""
    parts = [
        _get_pool(circuit, k, sensory_set, n_inj_min)
        for k in keys
    ]
    non_empty = [p for p in parts if p.size > 0]
    if not non_empty:
        return np.empty(0, dtype=np.int32)
    return np.unique(np.concatenate(non_empty)).astype(np.int32)


def _resolve_sensory_pool(
    circuit: ExtractedCircuit,
    n_channels: int,
    input_cfg: InputConfig,
    n_inj_min: int,
) -> tuple[np.ndarray, str, int]:
    """Resolve sensory target pool via 4-tier N_inj_min fallback cascade."""
    s_set = input_cfg.sensory_set
    m_map = input_cfg.modality_map

    if n_channels == 1:
        if m_map in ("auto", "olfactory", "partitioned"):
            primary_name, primary_idx = "olfactory", _get_pool(circuit, "olfactory", s_set, n_inj_min)
        elif m_map == "mechanosensory":
            primary_name, primary_idx = "mechanosensory", _get_pool(circuit, "mechanosensory", s_set, n_inj_min)
        elif m_map == "visual":
            primary_name, primary_idx = "visual", _get_pool(circuit, "visual", s_set, n_inj_min)
        elif m_map == "explicit" and input_cfg.explicit_map:
            target_key = dict(input_cfg.explicit_map).get(0, "olfactory")
            primary_name = target_key
            primary_idx = (
                _union_pools(circuit, ("olfactory", "mechanosensory", "visual"), s_set, n_inj_min)
                if target_key == "combined_periphery"
                else _get_pool(circuit, target_key, s_set, n_inj_min)
            )
        else:
            keys = (
                ("olfactory", "mechanosensory", "visual")
                if input_cfg.include_visual_in_shared
                else ("olfactory", "mechanosensory")
            )
            primary_name = "shared"
            primary_idx = _union_pools(circuit, keys, s_set, n_inj_min)
    else:
        if m_map in ("olfactory", "mechanosensory", "visual"):
            primary_name = m_map
            primary_idx = _get_pool(circuit, m_map, s_set, n_inj_min)
        else:
            keys = (
                ("olfactory", "mechanosensory", "visual")
                if input_cfg.include_visual_in_shared
                else ("olfactory", "mechanosensory")
            )
            primary_name = "shared"
            primary_idx = _union_pools(circuit, keys, s_set, n_inj_min)

    if primary_idx.size >= n_inj_min:
        return primary_idx, primary_name, 0

    # Tier 1: native peripheral sensory modalities (preferring visual_afferent on OL when >= n_inj_min)
    tier1_candidates: list[tuple[str, np.ndarray]] = []
    vis_aff = circuit.sensory_indices.get("visual_afferent")
    if vis_aff is not None and vis_aff.numel() >= n_inj_min and s_set == "afferent":
        vis_idx = np.unique(vis_aff.detach().cpu().numpy().astype(np.int32))
    else:
        vis_idx = _get_pool(circuit, "visual", s_set, n_inj_min)
    tier1_candidates.append(("visual", vis_idx))
    tier1_candidates.append(("mechanosensory", _get_pool(circuit, "mechanosensory", s_set, n_inj_min)))
    tier1_candidates.append(("olfactory", _get_pool(circuit, "olfactory", s_set, n_inj_min)))
    tier1_candidates.append(
        (
            "combined_periphery",
            _union_pools(circuit, ("olfactory", "mechanosensory", "visual"), s_set, n_inj_min),
        )
    )
    for name, idx in tier1_candidates:
        if idx.size >= n_inj_min:
            return idx, name, 1

    # Tier 2: bilateral relay neuropils (BU_L/R + LAL_L/R)
    relay_idx = _get_pool(circuit, "relay", s_set, n_inj_min)
    if relay_idx.size >= n_inj_min:
        return relay_idx, "relay", 2

    # Tier 3: uniform Mode C across all N_S neurons
    return np.arange(circuit.n_neurons, dtype=np.int32), "all_uniform", 3


def _build_channel_targets(
    circuit: ExtractedCircuit,
    pool_idx: np.ndarray,
    n_channels: int,
    input_cfg: InputConfig,
    n_inj_min: int,
) -> list[np.ndarray]:
    """Build per-channel target neuron index arrays S_d for d = 0..D-1."""
    if input_cfg.modality_map == "partitioned":
        if pool_idx.size >= n_channels:
            return [blk.astype(np.int32, copy=False) for blk in np.array_split(pool_idx, n_channels)]
        return [
            np.array([pool_idx[d % pool_idx.size]], dtype=np.int32)
            for d in range(n_channels)
        ]

    if input_cfg.modality_map == "explicit" and input_cfg.explicit_map:
        exp_map = dict(input_cfg.explicit_map)
        targets: list[np.ndarray] = []
        for d in range(n_channels):
            key = exp_map.get(d, "")
            if key == "combined_periphery":
                t_d = _union_pools(
                    circuit, ("olfactory", "mechanosensory", "visual"), input_cfg.sensory_set, n_inj_min
                )
            elif key:
                t_d = _get_pool(circuit, key, input_cfg.sensory_set, n_inj_min)
            else:
                t_d = np.empty(0, dtype=np.int32)
            targets.append(t_d if t_d.size > 0 else pool_idx)
        return targets

    return [pool_idx for _ in range(n_channels)]


def _finalize_csr(
    rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, n_neurons: int, n_channels: int
) -> sp.csr_matrix:
    """Assemble canonical sorted int32/float32 CSR matrix."""
    csr = sp.coo_matrix((vals, (rows, cols)), shape=(n_neurons, n_channels), dtype=np.float32).tocsr()
    csr.eliminate_zeros()
    csr.sort_indices()
    csr.indptr = np.ascontiguousarray(csr.indptr, dtype=np.int32)
    csr.indices = np.ascontiguousarray(csr.indices, dtype=np.int32)
    csr.data = np.ascontiguousarray(csr.data, dtype=np.float32)
    return csr


class InputEncoder:
    """Sensory input projection operator caching per-backend sparse views."""

    def __init__(self, spec: EncodedInputSpec) -> None:
        self.spec = spec
        self._backend_views: dict[tuple[str, str], Any] = {}

    def _get_backend_view(self, backend: ComputeBackend) -> Any:
        key = (backend.name, backend.device_name)
        view = self._backend_views.get(key)
        if view is None:
            w = self.spec.w_in_scipy
            view = backend.build_sparse_csr(
                w.indptr,
                w.indices,
                w.data,
                (self.spec.n_neurons, self.spec.n_channels),
            )
            if len(self._backend_views) >= 2:
                self._backend_views.clear()
            self._backend_views[key] = view
        return view

    def project_input(self, u_db: Any, backend: ComputeBackend) -> Any:
        """Project contiguous (D, B) input frame into contiguous (N, B) neural drive."""
        assert_nb_state(u_db, self.spec.n_channels, name="u_db")
        view = self._get_backend_view(backend)
        return backend.spmm(view, u_db)

    @classmethod
    def build(
        cls,
        circuit: ExtractedCircuit,
        n_channels: int,
        input_cfg: InputConfig,
        seeds: SeedRegistry,
    ) -> InputEncoder:
        """Construct an InputEncoder with 4-tier sensory resolution and fan-in scaling."""
        n_s = int(circuit.n_neurons)
        d_ch = int(n_channels)
        if n_s <= 0 or d_ch <= 0:
            raise ValueError(f"n_neurons ({n_s}) and n_channels ({d_ch}) must be positive.")

        n_inj_min = min(n_s, max(20, math.ceil(0.01 * n_s)))
        rng = seeds.numpy_rng("w_in")
        gamma_in = float(input_cfg.gamma_in)

        if input_cfg.mode == "C":
            resolved_mode, resolved_pool, fallback_tier = "C", "all_uniform", 0
            n_sens_ref = n_s
        elif input_cfg.mode == "C_energy_matched":
            pool_idx, resolved_pool, fallback_tier = _resolve_sensory_pool(
                circuit, d_ch, input_cfg, n_inj_min
            )
            resolved_mode = "C_energy_matched"
            n_sens_ref = int(pool_idx.size) if pool_idx.size > 0 else n_s
        else:
            pool_idx, resolved_pool, fallback_tier = _resolve_sensory_pool(
                circuit, d_ch, input_cfg, n_inj_min
            )
            if fallback_tier == 3:
                resolved_mode, resolved_pool = "C", "all_uniform"
                n_sens_ref = n_s
            else:
                resolved_mode = input_cfg.mode
                n_sens_ref = int(pool_idx.size)

        if resolved_mode in ("C", "C_energy_matched"):
            fan_in = np.full(n_s, d_ch, dtype=np.int32)
            scale = (
                gamma_in / math.sqrt(float(d_ch))
                if resolved_mode == "C"
                else gamma_in * math.sqrt(float(n_sens_ref) / float(n_s * d_ch))
            )
            w_dense = (scale * rng.standard_normal((n_s, d_ch))).astype(np.float32)
            w_in_scipy = sp.csr_matrix(w_dense, shape=(n_s, d_ch), dtype=np.float32)
            w_in_scipy.eliminate_zeros()
            w_in_scipy.sort_indices()
            w_in_scipy.indptr = np.ascontiguousarray(w_in_scipy.indptr, dtype=np.int32)
            w_in_scipy.indices = np.ascontiguousarray(w_in_scipy.indices, dtype=np.int32)
            w_in_scipy.data = np.ascontiguousarray(w_in_scipy.data, dtype=np.float32)
            injected_indices = np.arange(n_s, dtype=np.int32)
        else:
            channel_targets = _build_channel_targets(
                circuit, pool_idx, d_ch, input_cfg, n_inj_min
            )
            fan_in = np.zeros(n_s, dtype=np.int32)
            for s_d in channel_targets:
                fan_in[s_d] += 1

            row_parts: list[np.ndarray] = []
            col_parts: list[np.ndarray] = []
            val_parts: list[np.ndarray] = []
            sqrt3 = math.sqrt(3.0)
            p_inj = float(input_cfg.p_inject)

            for d, s_d in enumerate(channel_targets):
                if s_d.size == 0:
                    continue
                v = rng.uniform(-sqrt3, sqrt3, size=s_d.size)
                if resolved_mode == "A":
                    rows_d = s_d
                    w_d = (gamma_in / np.sqrt(fan_in[rows_d].astype(np.float64))) * v
                else:
                    mask = rng.random(s_d.size) < p_inj
                    if not np.any(mask):
                        mask[int(rng.integers(0, s_d.size))] = True
                    rows_d = s_d[mask]
                    denom = np.sqrt(fan_in[rows_d].astype(np.float64) * max(p_inj, 1e-12))
                    w_d = (gamma_in / denom) * v[mask]
                row_parts.append(rows_d.astype(np.int32, copy=False))
                col_parts.append(np.full(rows_d.size, d, dtype=np.int32))
                val_parts.append(w_d.astype(np.float32, copy=False))

            all_rows = np.concatenate(row_parts) if row_parts else np.empty(0, dtype=np.int32)
            all_cols = np.concatenate(col_parts) if col_parts else np.empty(0, dtype=np.int32)
            all_vals = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.float32)
            w_in_scipy = _finalize_csr(all_rows, all_cols, all_vals, n_s, d_ch)
            injected_indices = np.unique(all_rows).astype(np.int32)

        spec = EncodedInputSpec(
            n_neurons=n_s,
            n_channels=d_ch,
            w_in_scipy=w_in_scipy,
            injected_indices=injected_indices,
            n_injected=int(injected_indices.size),
            n_inj_min=n_inj_min,
            resolved_mode=resolved_mode,
            resolved_sensory_pool=resolved_pool,
            fallback_tier=fallback_tier,
            channel_fan_in=fan_in,
        )
        return cls(spec)
