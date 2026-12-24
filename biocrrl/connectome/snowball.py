"""Connected undirected-BFS snowball subcircuit sampler."""

from __future__ import annotations

from typing import Literal

import numpy as np
import scipy.sparse
import torch
from scipy.sparse.csgraph import connected_components

from biocrrl.connectome.scaling import quick_esp_check_cpu, scale_connectome_weights
from biocrrl.core.assertions import assert_csr_int32
from biocrrl.core.contracts import ExtractedCircuit, PlasticEdgeIndexMap
from biocrrl.core.exceptions import SelectionValidationError

# The cache checks again with the configured leak rate when it differs (see ConnectomeCache._for_alpha).
_ESP_ALPHA = 0.2


def _bfs_snowball(
    indptr: np.ndarray,
    indices: np.ndarray,
    n_full: int,
    seed_vertex: int,
    target_n: int,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Expand undirected BFS from seed_vertex with shuffled frontiers."""
    visited_mask = np.zeros(n_full, dtype=bool)
    visited_mask[seed_vertex] = True
    visited: list[int] = [seed_vertex]
    frontier = np.array([seed_vertex], dtype=np.int32)

    while len(visited) < target_n and frontier.size > 0:
        next_parts: list[np.ndarray] = []
        for u in frontier.tolist():
            nbrs = indices[indptr[u] : indptr[u + 1]]
            if nbrs.size > 0:
                unseen = nbrs[~visited_mask[nbrs]]
                if unseen.size > 0:
                    visited_mask[unseen] = True
                    next_parts.append(unseen)
        if not next_parts:
            break
        next_frontier = np.concatenate(next_parts)
        rng.shuffle(next_frontier)
        need = target_n - len(visited)
        if next_frontier.size >= need:
            visited.extend(next_frontier[:need].tolist())
            break
        visited.extend(next_frontier.tolist())
        frontier = next_frontier

    if len(visited) < target_n:
        return None
    return np.sort(np.asarray(visited[:target_n], dtype=np.int32))


def _remap_indices(selected: np.ndarray, idx_tensor: torch.Tensor) -> torch.Tensor:
    """Map sorted global indices into local 0..len(selected)-1 positions."""
    arr = idx_tensor.detach().cpu().numpy().astype(np.int32, copy=False)
    n_sel = selected.size
    if arr.size == 0 or n_sel == 0:
        return torch.empty(0, dtype=torch.int32)
    pos = np.searchsorted(selected, arr)
    valid = (pos < n_sel) & (selected[np.minimum(pos, n_sel - 1)] == arr)
    return torch.from_numpy(pos[valid].astype(np.int32))


def _remap_kc_mbon_map(
    old_map: PlasticEdgeIndexMap,
    selected: np.ndarray,
    w_scaled_csr: scipy.sparse.csr_matrix,
) -> tuple[PlasticEdgeIndexMap, torch.Tensor]:
    """Remap surviving plastic KC->MBON edges into the sampled CSR matrix."""
    total_row_sq = w_scaled_csr.power(2).sum(axis=1).A1.astype(np.float64)
    w_0_row_norms = torch.from_numpy(np.sqrt(np.maximum(total_row_sq, 0.0)).astype(np.float32))
    empty_i64 = torch.empty(0, dtype=torch.int64)
    empty_i32 = torch.empty(0, dtype=torch.int32)

    def _empty_map() -> PlasticEdgeIndexMap:
        return PlasticEdgeIndexMap(
            csr_val_idx=empty_i64,
            post_row_idx=empty_i32,
            pre_col_idx=empty_i32.clone(),
            unique_post_neurons=empty_i32.clone(),
            w_static_row_norm_sq=torch.from_numpy(total_row_sq.astype(np.float32)),
        )

    if old_map.csr_val_idx.numel() == 0:
        return _empty_map(), w_0_row_norms

    old_post = old_map.post_row_idx.detach().cpu().numpy().astype(np.int32, copy=False)
    old_pre = old_map.pre_col_idx.detach().cpu().numpy().astype(np.int32, copy=False)
    n_sel = selected.size
    post_pos = np.searchsorted(selected, old_post)
    pre_pos = np.searchsorted(selected, old_pre)
    in_sub = (
        (post_pos < n_sel)
        & (pre_pos < n_sel)
        & (selected[np.minimum(post_pos, n_sel - 1)] == old_post)
        & (selected[np.minimum(pre_pos, n_sel - 1)] == old_pre)
    )
    if not bool(in_sub.any()):
        return _empty_map(), w_0_row_norms

    indptr, col_idx = w_scaled_csr.indptr, w_scaled_csr.indices
    csr_hits: list[int] = []
    post_hits: list[int] = []
    pre_hits: list[int] = []
    comp_hits: list[int] = []
    old_comp = (
        old_map.compartment_ids.detach().cpu().numpy()[in_sub].tolist()
        if old_map.compartment_ids is not None
        else None
    )

    for idx_i, (v_new, u_new) in enumerate(
        zip(post_pos[in_sub].astype(np.int32).tolist(), pre_pos[in_sub].astype(np.int32).tolist())
    ):
        s, e = int(indptr[v_new]), int(indptr[v_new + 1])
        if s < e:
            row_cols = col_idx[s:e]
            pos = int(np.searchsorted(row_cols, u_new))
            if pos < (e - s) and int(row_cols[pos]) == u_new:
                csr_hits.append(s + pos)
                post_hits.append(v_new)
                pre_hits.append(u_new)
                if old_comp is not None:
                    comp_hits.append(int(old_comp[idx_i]))

    if not csr_hits:
        return _empty_map(), w_0_row_norms

    csr_arr = np.asarray(csr_hits, dtype=np.int64)
    order = np.argsort(csr_arr)
    csr_arr = csr_arr[order]
    post_arr = np.asarray(post_hits, dtype=np.int32)[order]
    pre_arr = np.asarray(pre_hits, dtype=np.int32)[order]
    plastic_sq = np.zeros(n_sel, dtype=np.float64)
    plastic_vals = w_scaled_csr.data[csr_arr].astype(np.float64)
    np.add.at(plastic_sq, post_arr, plastic_vals * plastic_vals)

    comp_tensor = (
        torch.from_numpy(np.asarray(comp_hits, dtype=np.int32)[order])
        if old_comp is not None
        else None
    )
    plastic_map = PlasticEdgeIndexMap(
        csr_val_idx=torch.from_numpy(csr_arr),
        post_row_idx=torch.from_numpy(post_arr),
        pre_col_idx=torch.from_numpy(pre_arr),
        unique_post_neurons=torch.from_numpy(np.unique(post_arr).astype(np.int32)),
        w_static_row_norm_sq=torch.from_numpy(np.maximum(total_row_sq - plastic_sq, 0.0).astype(np.float32)),
        compartment_ids=comp_tensor,
    )
    return plastic_map, w_0_row_norms


def sample_connected_snowball(
    full_circuit: ExtractedCircuit,
    target_n: int,
    seed: int = 42,
    weight_norm: Literal["none", "in_strength"] = "none",
    rho_target: float = 1.0,
    cache_key: str | None = None,
    run_esp: bool = False,
) -> ExtractedCircuit:
    """Sample a connected snowball subcircuit of exact size target_n from full_circuit."""
    n_full = int(full_circuit.n_neurons)
    if target_n < 1 or target_n > n_full:
        raise ValueError(f"target_n must be in [1, {n_full}], got {target_n}.")
    if target_n >= n_full:
        raise SelectionValidationError(
            "null_model='snowball' requires a proper subcircuit smaller than ALL; on the full brain it reproduces "
            "the real connectome."
        )

    crow = full_circuit.w_init_csr_cpu.crow_indices().numpy()
    col = full_circuit.w_init_csr_cpu.col_indices().numpy()
    val = full_circuit.w_init_csr_cpu.values().numpy().astype(np.float64)
    raw_scale = (
        full_circuit.spectral_radius_raw / full_circuit.spectral_radius_scaled
        if (full_circuit.spectral_radius_scaled > 1e-12 and full_circuit.spectral_radius_raw > 1e-12)
        else 1.0
    )
    w_orig_unscaled = scipy.sparse.csr_matrix(
        (val * raw_scale, col, crow), shape=(n_full, n_full), dtype=np.float64
    )
    w_abs = w_orig_unscaled.copy()
    w_abs.data = np.abs(w_abs.data)
    w_undir = (w_abs + w_abs.T).tocsr()
    w_undir.sort_indices()

    rng = np.random.default_rng(seed)
    indptr, indices = w_undir.indptr, w_undir.indices
    selected: np.ndarray | None = None
    for s0 in rng.integers(0, n_full, size=min(32, n_full)).tolist():
        selected = _bfs_snowball(indptr, indices, n_full, int(s0), target_n, rng)
        if selected is not None:
            break

    if selected is None:
        _, labels = connected_components(w_undir, directed=False, return_labels=True)
        comp_ids, counts = np.unique(labels, return_counts=True)
        best_idx = int(np.argmax(counts))
        if int(counts[best_idx]) < target_n:
            raise SelectionValidationError(
                f"Largest undirected component has {int(counts[best_idx])} neurons < target_n={target_n}."
            )
        comp_nodes = np.flatnonzero(labels == comp_ids[best_idx])
        s0 = int(comp_nodes[int(rng.integers(0, comp_nodes.size))])
        selected = _bfs_snowball(indptr, indices, n_full, s0, target_n, rng)
        if selected is None:
            raise SelectionValidationError(
                f"Snowball BFS failed to collect {target_n} connected neurons."
            )

    w_sub_raw = w_orig_unscaled[selected, :][:, selected].tocsr()
    w_sub_raw.sort_indices()
    w_scaled_csr, rho_raw, rho_scaled, _ = scale_connectome_weights(
        w_sub_raw, weight_norm=weight_norm, rho_target=rho_target, seed=seed
    )
    w_scaled_csr.sort_indices()
    esp_delta, esp_passed = (
        quick_esp_check_cpu(w_scaled_csr, alpha=_ESP_ALPHA, n_steps=500, seed=seed) if run_esp else (0.0, True)
    )

    w_init_csr_cpu = torch.sparse_csr_tensor(
        torch.from_numpy(w_scaled_csr.indptr.astype(np.int32, copy=False)),
        torch.from_numpy(w_scaled_csr.indices.astype(np.int32, copy=False)),
        torch.from_numpy(w_scaled_csr.data.astype(np.float32, copy=False)),
        size=(target_n, target_n),
    )
    assert_csr_int32(w_init_csr_cpu, name="w_init_csr_cpu")

    kc_mbon_map, w_0_row_norms = _remap_kc_mbon_map(
        full_circuit.kc_mbon_map, selected, w_scaled_csr
    )
    sel_t = torch.from_numpy(selected.astype(np.int64))

    return ExtractedCircuit(
        cache_key=(
            cache_key
            if cache_key is not None
            else f"{full_circuit.cache_key}_snowball_{target_n}_{seed}"
        ),
        selection_query=full_circuit.selection_query,
        canonical_layer=full_circuit.canonical_layer,
        member_of_layers=full_circuit.member_of_layers,
        neuropils=full_circuit.neuropils,
        n_neurons=target_n,
        n_edges=int(w_scaled_csr.nnz),
        root_ids=full_circuit.root_ids[selected].copy(),
        primary_neuropils=full_circuit.primary_neuropils[selected].copy(),
        dale_signs=full_circuit.dale_signs[sel_t].clone(),
        sensory_indices={k: _remap_indices(selected, v) for k, v in full_circuit.sensory_indices.items()},
        output_neuron_indices=_remap_indices(selected, full_circuit.output_neuron_indices),
        kc_mbon_map=kc_mbon_map,
        w_init_csr_cpu=w_init_csr_cpu,
        w_0_row_norms=w_0_row_norms,
        spectral_radius_raw=float(rho_raw),
        spectral_radius_scaled=float(rho_scaled),
        esp_delta=float(esp_delta),
        esp_passed=bool(esp_passed),
        associative_indices=(
            _remap_indices(selected, full_circuit.associative_indices)
            if full_circuit.associative_indices is not None
            else None
        ),
        dan_indices=(
            {k: _remap_indices(selected, v) for k, v in full_circuit.dan_indices.items()}
            if full_circuit.dan_indices is not None
            else None
        ),
        manifest_hash=full_circuit.manifest_hash,
        esp_alpha=_ESP_ALPHA if run_esp else None,
    )
