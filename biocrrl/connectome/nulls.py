"""Null graph generators (ER, directed Watts-Strogatz, Maslov-Sneppen)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import scipy.sparse
import torch

from biocrrl.connectome._ms_numba import rewire_maslov_sneppen
from biocrrl.connectome.scaling import quick_esp_check_cpu, scale_connectome_weights
from biocrrl.core.assertions import assert_csr_int32
from biocrrl.core.contracts import ExtractedCircuit, PlasticEdgeIndexMap

# The cache checks again with the configured leak rate when it differs (see ConnectomeCache._for_alpha).
_ESP_ALPHA = 0.2


def _sample_er_edges(
    n: int, m: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Sample exact m distinct simple directed edges (u -> v, u != v)."""
    if m == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    total_pairs = n * (n - 1)
    if m > total_pairs:
        raise ValueError(f"Cannot sample {m} simple directed edges on {n} vertices.")

    if total_pairs <= 2_000_000:
        flat = rng.choice(total_pairs, size=m, replace=False).astype(np.int64, copy=False)
    else:
        collected = np.empty(0, dtype=np.int64)
        while collected.size < m:
            need = m - collected.size
            draw_n = int(need * 1.15) + 1024
            cand = rng.integers(0, total_pairs, size=draw_n, dtype=np.int64)
            if collected.size == 0:
                collected = np.unique(cand)
            else:
                collected = np.unique(np.concatenate([collected, cand]))
        rng.shuffle(collected)
        flat = collected[:m]

    post_row = (flat // (n - 1)).astype(np.int32)
    rem = (flat % (n - 1)).astype(np.int32)
    pre_col = np.where(rem >= post_row, rem + 1, rem).astype(np.int32)
    return pre_col, post_row


def _sample_ws_edges(
    n: int, m: int, ws_p: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact-|E| directed Watts-Strogatz ring lattice and rewire."""
    if m == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    if n < 2 or m > n * (n - 1):
        raise ValueError(f"Cannot build WS graph with {m} simple edges on {n} vertices.")

    k0 = m // n
    r = m - n * k0
    deg = np.full(n, k0, dtype=np.int32)
    if r > 0:
        deg[rng.choice(n, size=r, replace=False)] += 1

    pre_col = np.repeat(np.arange(n, dtype=np.int32), deg)
    edge_starts = np.zeros(n, dtype=np.int64)
    if n > 1:
        np.cumsum(deg[:-1], out=edge_starts[1:])
    idx_in_deg = np.arange(m, dtype=np.int64) - np.repeat(edge_starts, deg) + 1
    post_row = ((pre_col.astype(np.int64) + idx_in_deg) % n).astype(np.int32)

    if ws_p > 0.0 and k0 < n - 1:
        rewire_mask = rng.random(m) < ws_p
        rewire_idx = np.flatnonzero(rewire_mask)
        if rewire_idx.size > 0:
            u_active = np.unique(pre_col[rewire_idx])
            cand_pool = rng.integers(
                0, n, size=rewire_idx.size * 2 + 256, dtype=np.int32
            ).tolist()
            pool_pos = 0
            pool_len = len(cand_pool)

            for u in u_active.tolist():
                s = int(edge_starts[u])
                e = s + int(deg[u])
                if (e - s) >= n - 1:
                    continue
                row_targets = post_row[s:e].tolist()
                targets_u = set(row_targets)
                for offset in np.flatnonzero(rewire_mask[s:e]).tolist():
                    old_v = row_targets[offset]
                    while True:
                        if pool_pos >= pool_len:
                            cand_pool = rng.integers(0, n, size=1024, dtype=np.int32).tolist()
                            pool_pos = 0
                            pool_len = len(cand_pool)
                        v_new = cand_pool[pool_pos]
                        pool_pos += 1
                        if v_new != u and v_new not in targets_u:
                            targets_u.remove(old_v)
                            targets_u.add(v_new)
                            post_row[s + offset] = v_new
                            break

    return pre_col, post_row


def _biological_edge_values(base: ExtractedCircuit, weight_norm: str) -> np.ndarray:
    """Signed edge values before normalisation and spectral scaling, in CSR order.

    Null models move these values to new rows and normalise afterwards, so starting from rows that are
    already normalised would divide by the wrong row sums.
    """
    val = base.w_init_csr_cpu.values().numpy().astype(np.float64)
    if weight_norm == "none":
        scaled, raw = base.spectral_radius_scaled, base.spectral_radius_raw
        return val * (raw / scaled) if (scaled > 1e-12 and raw > 1e-12) else val
    if base.raw_edge_magnitudes is None:
        raise ValueError(f"Null models under weight_norm={weight_norm!r} need base_circuit.raw_edge_magnitudes; extract it again.")
    return np.sign(val) * base.raw_edge_magnitudes.astype(np.float64)


class NullGraphFactory:
    """Factory producing ER, WS, and Maslov-Sneppen null ExtractedCircuit graphs."""

    @staticmethod
    def generate(
        base_circuit: ExtractedCircuit,
        kind: Literal["er", "ws", "ms"],
        seed: int = 42,
        weight_norm: Literal["none", "in_strength"] = "none",
        rho_target: float = 1.0,
        swaps_per_edge: int = 10,
        ws_p: float = 0.1,
        cache_key: str | None = None,
        run_esp: bool = False,
    ) -> ExtractedCircuit:
        """Generate a null-model circuit preserving exact (N, E) and sensory mapping."""
        n = int(base_circuit.n_neurons)
        m = int(base_circuit.n_edges)
        crow = base_circuit.w_init_csr_cpu.crow_indices().numpy()
        col = base_circuit.w_init_csr_cpu.col_indices().numpy()
        edge_values = _biological_edge_values(base_circuit, weight_norm)
        emp_mags = np.abs(edge_values)
        rng = np.random.default_rng(seed)

        if kind == "er":
            pre_col, post_row = _sample_er_edges(n, m, rng)
            dale_np = rng.permutation(base_circuit.dale_signs.numpy())
            mags = emp_mags[rng.integers(0, m, size=m)] if m > 0 else np.empty(0, dtype=np.float64)
            raw_vals = dale_np[pre_col].astype(np.float64) * mags
        elif kind == "ws":
            pre_col, post_row = _sample_ws_edges(n, m, ws_p=ws_p, rng=rng)
            dale_np = rng.permutation(base_circuit.dale_signs.numpy())
            mags = emp_mags[rng.integers(0, m, size=m)] if m > 0 else np.empty(0, dtype=np.float64)
            raw_vals = dale_np[pre_col].astype(np.float64) * mags
        elif kind == "ms":
            post_orig = np.repeat(np.arange(n, dtype=np.int32), np.diff(crow))
            pre_orig = col.astype(np.int32, copy=True)
            pre_col, post_row, raw_vals, _ = rewire_maslov_sneppen(
                pre_orig, post_orig, edge_values, swaps_per_edge=swaps_per_edge, seed=seed
            )
            dale_np = base_circuit.dale_signs.numpy().copy()
        else:
            raise ValueError(f"Unsupported null graph kind: {kind!r}")

        w_raw_csr = scipy.sparse.csr_matrix(
            (raw_vals, (post_row, pre_col)), shape=(n, n), dtype=np.float64
        )
        w_raw_csr.sort_indices()
        w_scaled_csr, rho_raw, rho_scaled, _ = scale_connectome_weights(
            w_raw_csr, weight_norm=weight_norm, rho_target=rho_target, seed=seed
        )
        w_scaled_csr.sort_indices()
        esp_delta, esp_passed = (
            quick_esp_check_cpu(w_scaled_csr, alpha=_ESP_ALPHA, n_steps=500, seed=seed)
            if run_esp
            else (0.0, True)
        )

        w_init_csr_cpu = torch.sparse_csr_tensor(
            torch.from_numpy(w_scaled_csr.indptr.astype(np.int32, copy=False)),
            torch.from_numpy(w_scaled_csr.indices.astype(np.int32, copy=False)),
            torch.from_numpy(w_scaled_csr.data.astype(np.float32, copy=False)),
            size=(n, n),
        )
        assert_csr_int32(w_init_csr_cpu, name="w_init_csr_cpu")

        total_row_sq = w_scaled_csr.power(2).sum(axis=1).A1.astype(np.float64)
        w_0_row_norms = torch.from_numpy(np.sqrt(np.maximum(total_row_sq, 0.0)).astype(np.float32))
        empty_i64 = torch.empty(0, dtype=torch.int64)
        empty_i32 = torch.empty(0, dtype=torch.int32)
        kc_mbon_map = PlasticEdgeIndexMap(
            csr_val_idx=empty_i64,
            post_row_idx=empty_i32,
            pre_col_idx=empty_i32.clone(),
            unique_post_neurons=empty_i32.clone(),
            w_static_row_norm_sq=torch.from_numpy(total_row_sq.astype(np.float32)),
        )

        return ExtractedCircuit(
            cache_key=cache_key if cache_key is not None else f"{base_circuit.cache_key}_{kind}_{seed}",
            selection_query=base_circuit.selection_query,
            canonical_layer=base_circuit.canonical_layer,
            member_of_layers=base_circuit.member_of_layers,
            neuropils=base_circuit.neuropils,
            n_neurons=n,
            n_edges=int(w_scaled_csr.nnz),
            root_ids=base_circuit.root_ids.copy(),
            primary_neuropils=base_circuit.primary_neuropils.copy(),
            dale_signs=torch.from_numpy(dale_np.astype(np.float32, copy=False)),
            sensory_indices={k: v.clone() for k, v in base_circuit.sensory_indices.items()},
            output_neuron_indices=base_circuit.output_neuron_indices.clone(),
            kc_mbon_map=kc_mbon_map,
            w_init_csr_cpu=w_init_csr_cpu,
            w_0_row_norms=w_0_row_norms,
            spectral_radius_raw=float(rho_raw),
            spectral_radius_scaled=float(rho_scaled),
            esp_delta=float(esp_delta),
            esp_passed=bool(esp_passed),
            associative_indices=(
                base_circuit.associative_indices.clone()
                if base_circuit.associative_indices is not None
                else None
            ),
            dan_indices=(
                {k: v.clone() for k, v in base_circuit.dan_indices.items()}
                if base_circuit.dan_indices is not None
                else None
            ),
            manifest_hash=base_circuit.manifest_hash,
            esp_alpha=_ESP_ALPHA if run_esp else None,
        )
