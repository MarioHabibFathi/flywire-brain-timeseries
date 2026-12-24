"""FlyWire subcircuit extraction, Dale sign assignment, and KC->MBON mapping."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

import numpy as np
import scipy.sparse
import torch

from biocrrl.connectome.ingest import FlyWireRawStore
from biocrrl.connectome.parser import ResolvedSelection
from biocrrl.connectome.scaling import quick_esp_check_cpu, scale_connectome_weights
from biocrrl.connectome.taxonomy import TaxonomyRegistry
from biocrrl.core.assertions import assert_csr_int32
from biocrrl.core.config import ConnectomeConfig, ReservoirConfig
from biocrrl.core.contracts import ExtractedCircuit, PlasticEdgeIndexMap
from biocrrl.core.exceptions import SelectionValidationError

CX_OUTPUT_PREFIXES: tuple[str, ...] = (
    "PFL", "FC1", "FC2", "FC3", "FR1", "FR2", "FS1", "FS2", "FS3", "FS4", "ExR",
)


def _aggregate_directed_edges(
    pre_idx: np.ndarray, post_idx: np.ndarray, syn_count: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum synapse counts per directed (pre, post) pair via sorted 64-bit keys."""
    noself = pre_idx != post_idx
    if not bool(noself.all()):
        pre_idx, post_idx, syn_count = pre_idx[noself], post_idx[noself], syn_count[noself]
    if pre_idx.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)

    keys = (pre_idx.astype(np.int64) << 32) | (post_idx.astype(np.int64) & 0xFFFFFFFF)
    order = np.argsort(keys, kind="quicksort")
    keys_s = keys[order]
    diff = np.empty(keys_s.size, dtype=bool)
    diff[0] = True
    diff[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(diff)
    syn_sum = np.add.reduceat(syn_count[order].astype(np.int64, copy=False), starts)
    u_keys = keys_s[starts]
    return (u_keys >> 32).astype(np.int32), (u_keys & 0xFFFFFFFF).astype(np.int32), syn_sum


def _map_global_to_local(active_global_idx: np.ndarray, query_idx: np.ndarray) -> np.ndarray:
    """Map global neuron indices into sorted local 0..N-1 indices."""
    n = active_global_idx.size
    if query_idx.size == 0 or n == 0:
        return np.empty(0, dtype=np.int32)
    pos = np.searchsorted(active_global_idx, query_idx)
    valid = (pos < n) & (active_global_idx[np.minimum(pos, n - 1)] == query_idx)
    return pos[valid].astype(np.int32)


def _extract_sensory_indices(
    store: FlyWireRawStore,
    taxonomy: TaxonomyRegistry,
    selected_nps: set[str],
    active_global_idx: np.ndarray,
    sc: np.ndarray,
    cc: np.ndarray,
) -> dict[str, torch.Tensor]:
    """Compute pool-level and afferent-restricted sensory neuron local indices."""
    pool_specs = (
        ("olfactory", taxonomy.sensory_periphery["olfactory"]),
        ("mechanosensory", taxonomy.sensory_periphery["mechanosensory"]),
        ("visual", taxonomy.sensory_periphery["visual"]),
        ("relay", taxonomy.sensory_periphery["relay_fallback"]),
    )
    n_np = len(taxonomy.neuropils)
    noself = store.edge_pre_idx != store.edge_post_idx
    out: dict[str, torch.Tensor] = {}
    local_pools: dict[str, np.ndarray] = {}

    for pool_name, pool_nps in pool_specs:
        inter = selected_nps.intersection(pool_nps)
        local_arr = np.empty(0, dtype=np.int32)
        if inter:
            lut = np.zeros(n_np, dtype=bool)
            lut[[taxonomy.neuropil_to_id[n] for n in inter]] = True
            em = noself & lut[store.edge_neuropil_id]
            if bool(em.any()):
                touched = np.unique(np.concatenate([store.edge_pre_idx[em], store.edge_post_idx[em]]))
                local_arr = _map_global_to_local(active_global_idx, touched)
        local_pools[pool_name] = local_arr
        out[pool_name] = torch.from_numpy(local_arr)

    aff_specs = (
        ("olfactory_afferent", "olfactory", ("olfactory",)),
        ("mechanosensory_afferent", "mechanosensory", ("mechanosensory",)),
        ("visual_afferent", "visual", ("visual", "optic_lobes")),
    )
    for aff_name, base_pool, allowed_cc in aff_specs:
        base_idx = local_pools[base_pool]
        if base_idx.size == 0:
            out[aff_name] = torch.empty(0, dtype=torch.int32)
        else:
            mask = np.isin(sc[base_idx], ("sensory", "sensory_ascending")) & np.isin(cc[base_idx], allowed_cc)
            out[aff_name] = torch.from_numpy(base_idx[mask].astype(np.int32))
    return out


def _extract_output_and_dan(
    sc: np.ndarray, cc: np.ndarray, ct: np.ndarray, p_np: np.ndarray, taxonomy: TaxonomyRegistry
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute output, associative, and dopaminergic (PAM/PPL1/PPL2) local indices."""
    cx_mask = cc == "CX"
    cx_out = np.zeros(sc.size, dtype=bool)
    if bool(cx_mask.any()):
        cx_ct = ct[cx_mask].astype(str)
        cx_match = np.zeros(cx_ct.size, dtype=bool)
        for prefix in CX_OUTPUT_PREFIXES:
            cx_match |= np.char.startswith(cx_ct, prefix)
        cx_out[cx_mask] = cx_match
    output_indices = torch.from_numpy(np.flatnonzero((cc == "MBON") | cx_out | (sc == "descending")).astype(np.int32))
    assoc_indices = torch.from_numpy(np.flatnonzero(np.isin(p_np, tuple(taxonomy.associative_neuropils))).astype(np.int32))

    all_dan = np.flatnonzero(cc == "DAN").astype(np.int32)
    if all_dan.size == 0:
        empty = torch.empty(0, dtype=torch.int32)
        dan_indices = {"PAM": empty, "PPL1": empty.clone(), "PPL2": empty.clone(), "all_dan": empty.clone()}
    else:
        dan_ct = ct[all_dan].astype(str)
        dan_indices = {
            "PAM": torch.from_numpy(all_dan[np.char.startswith(dan_ct, "PAM")]),
            "PPL1": torch.from_numpy(all_dan[np.char.startswith(dan_ct, "PPL1")]),
            "PPL2": torch.from_numpy(all_dan[np.char.startswith(dan_ct, "PPL2")]),
            "all_dan": torch.from_numpy(all_dan),
        }
    return output_indices, assoc_indices, dan_indices


def _build_kc_mbon_map(
    store: FlyWireRawStore,
    taxonomy: TaxonomyRegistry,
    selected_nps: set[str],
    dale_all: np.ndarray,
    active_global_idx: np.ndarray,
    w_scaled_csr: scipy.sparse.csr_matrix,
    theta_syn: int,
) -> tuple[PlasticEdgeIndexMap, torch.Tensor]:
    """Identify plastic KC->MBON CSR entries across selected MB neuropils."""
    total_row_sq = w_scaled_csr.power(2).sum(axis=1).A1.astype(np.float64)
    w_0_row_norms = torch.from_numpy(np.sqrt(np.maximum(total_row_sq, 0.0)).astype(np.float32))
    empty_i64, empty_i32 = torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int32)

    def _empty_map() -> PlasticEdgeIndexMap:
        return PlasticEdgeIndexMap(
            empty_i64, empty_i32, empty_i32.clone(), empty_i32.clone(),
            torch.from_numpy(total_row_sq.astype(np.float32)),
        )

    mb_inter = selected_nps.intersection(taxonomy.mb_neuropils)
    if not mb_inter:
        return _empty_map(), w_0_row_norms

    mb_lut = np.zeros(len(taxonomy.neuropils), dtype=bool)
    mb_lut[[taxonomy.neuropil_to_id[n] for n in mb_inter]] = True
    em = (
        (store.edge_pre_idx != store.edge_post_idx)
        & mb_lut[store.edge_neuropil_id]
        & (store.cell_class == "Kenyon_Cell")[store.edge_pre_idx]
        & (store.cell_class == "MBON")[store.edge_post_idx]
        & (dale_all[store.edge_pre_idx] != 0.0)
    )
    pre_mb, post_mb, syn_mb = _aggregate_directed_edges(
        store.edge_pre_idx[em], store.edge_post_idx[em], store.edge_syn_count[em]
    )
    keep = syn_mb >= theta_syn
    pre_mb, post_mb = pre_mb[keep], post_mb[keep]

    n_act = active_global_idx.size
    pre_pos = np.searchsorted(active_global_idx, pre_mb)
    post_pos = np.searchsorted(active_global_idx, post_mb)
    in_act = (
        (pre_pos < n_act) & (post_pos < n_act)
        & (active_global_idx[np.minimum(pre_pos, n_act - 1)] == pre_mb)
        & (active_global_idx[np.minimum(post_pos, n_act - 1)] == post_mb)
    )
    indptr, col_idx = w_scaled_csr.indptr, w_scaled_csr.indices
    csr_hits, post_hits, pre_hits = [], [], []
    for v, u in zip(post_pos[in_act].astype(np.int32).tolist(), pre_pos[in_act].astype(np.int32).tolist()):
        s, e = int(indptr[v]), int(indptr[v + 1])
        if s < e:
            row_cols = col_idx[s:e]
            pos = int(np.searchsorted(row_cols, u))
            if pos < (e - s) and int(row_cols[pos]) == u:
                csr_hits.append(s + pos)
                post_hits.append(v)
                pre_hits.append(u)

    if not csr_hits:
        return _empty_map(), w_0_row_norms

    csr_arr = np.asarray(csr_hits, dtype=np.int64)
    order = np.argsort(csr_arr)
    csr_arr = csr_arr[order]
    post_arr = np.asarray(post_hits, dtype=np.int32)[order]
    pre_arr = np.asarray(pre_hits, dtype=np.int32)[order]
    plastic_sq = np.zeros(n_act, dtype=np.float64)
    plastic_vals = w_scaled_csr.data[csr_arr].astype(np.float64)
    np.add.at(plastic_sq, post_arr, plastic_vals * plastic_vals)
    plastic_map = PlasticEdgeIndexMap(
        csr_val_idx=torch.from_numpy(csr_arr),
        post_row_idx=torch.from_numpy(post_arr),
        pre_col_idx=torch.from_numpy(pre_arr),
        unique_post_neurons=torch.from_numpy(np.unique(post_arr).astype(np.int32)),
        w_static_row_norm_sq=torch.from_numpy(np.maximum(total_row_sq - plastic_sq, 0.0).astype(np.float32)),
    )
    return plastic_map, w_0_row_norms


def _resolve_manifest_hash(manifest: dict[str, Any]) -> str:
    for key in ("manifest_hash", "sha256", "connections_sha256"):
        if manifest.get(key):
            return str(manifest[key])
    return hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


class SubcircuitBuilder:
    """Build immutable CPU-pinned ExtractedCircuit instances from FlyWire data."""

    def build(
        self,
        store: FlyWireRawStore,
        taxonomy: TaxonomyRegistry,
        resolved: ResolvedSelection,
        connectome_cfg: ConnectomeConfig,
        reservoir_cfg: ReservoirConfig,
        cache_key: str,
        membership: Literal["synapse", "neuron"] = "synapse",
        seed: int = 42,
        run_esp: bool = True,
    ) -> ExtractedCircuit:
        """Extract, prune, scale, and annotate a FlyWire subcircuit."""
        dale_all = store.resolve_dale_signs(connectome_cfg.nt_signs, connectome_cfg.exclude_modulatory)
        selected_nps = set(resolved.neuropils)

        if membership == "synapse":
            in_s = np.zeros(len(taxonomy.neuropils), dtype=bool)
            in_s[[taxonomy.neuropil_to_id[n] for n in resolved.neuropils]] = True
            edge_mask = in_s[store.edge_neuropil_id] & (dale_all[store.edge_pre_idx] != 0.0)
        elif membership == "neuron":
            v_mask = np.isin(store.primary_neuropil, resolved.neuropils) & (dale_all != 0.0)
            edge_mask = v_mask[store.edge_pre_idx] & v_mask[store.edge_post_idx]
        else:
            raise SelectionValidationError(f"Unsupported membership rule: {membership!r}")

        pre_u, post_u, syn_sum = _aggregate_directed_edges(
            store.edge_pre_idx[edge_mask], store.edge_post_idx[edge_mask], store.edge_syn_count[edge_mask]
        )
        keep = syn_sum >= connectome_cfg.theta_syn
        kept_pre, kept_post, kept_syn = pre_u[keep], post_u[keep], syn_sum[keep]

        if connectome_cfg.synaptic_dropout > 0.0 and kept_syn.size > 0:
            keep_drop = np.random.default_rng(seed).random(kept_syn.size) >= connectome_cfg.synaptic_dropout
            kept_pre, kept_post, kept_syn = kept_pre[keep_drop], kept_post[keep_drop], kept_syn[keep_drop]
        if kept_syn.size == 0:
            raise SelectionValidationError(f"Selection {resolved.query!r} produced an empty graph after pruning.")

        active_idx = np.unique(np.concatenate([kept_pre, kept_post]))
        n_neurons = int(active_idx.size)
        local_pre = np.searchsorted(active_idx, kept_pre).astype(np.int32)
        local_post = np.searchsorted(active_idx, kept_post).astype(np.int32)
        local_dale = dale_all[active_idx].astype(np.float32)

        w_raw_vals = local_dale[local_pre].astype(np.float64) * np.log1p(kept_syn.astype(np.float64))
        w_raw_csr = scipy.sparse.csr_matrix((w_raw_vals, (local_post, local_pre)), shape=(n_neurons, n_neurons), dtype=np.float64)
        w_raw_csr.sort_indices()
        w_scaled_csr, rho_raw, rho_scaled, _ = scale_connectome_weights(
            w_raw_csr, weight_norm=connectome_cfg.weight_norm, rho_target=reservoir_cfg.rho_target, seed=seed
        )
        w_scaled_csr.sort_indices()
        raw_magnitudes = None if connectome_cfg.weight_norm == "none" else np.abs(w_raw_csr.data).astype(np.float32)
        esp_delta, esp_passed = (
            quick_esp_check_cpu(w_scaled_csr, alpha=reservoir_cfg.alpha, n_steps=500, seed=seed)
            if run_esp else (0.0, True)
        )

        w_init_csr_cpu = torch.sparse_csr_tensor(
            torch.from_numpy(w_scaled_csr.indptr.astype(np.int32, copy=False)),
            torch.from_numpy(w_scaled_csr.indices.astype(np.int32, copy=False)),
            torch.from_numpy(w_scaled_csr.data.astype(np.float32, copy=False)),
            size=(n_neurons, n_neurons),
        )
        assert_csr_int32(w_init_csr_cpu, name="w_init_csr_cpu")

        sc, cc, ct, p_np = (
            store.super_class[active_idx], store.cell_class[active_idx],
            store.cell_type[active_idx], store.primary_neuropil[active_idx],
        )
        sensory_indices = _extract_sensory_indices(store, taxonomy, selected_nps, active_idx, sc, cc)
        output_indices, assoc_indices, dan_indices = _extract_output_and_dan(sc, cc, ct, p_np, taxonomy)
        kc_mbon_map, w_0_row_norms = _build_kc_mbon_map(
            store, taxonomy, selected_nps, dale_all, active_idx, w_scaled_csr, connectome_cfg.theta_syn
        )

        return ExtractedCircuit(
            cache_key=cache_key, selection_query=resolved.query, canonical_layer=resolved.canonical_layer,
            member_of_layers=tuple(resolved.member_of_layers), neuropils=tuple(resolved.neuropils),
            n_neurons=n_neurons, n_edges=int(w_scaled_csr.nnz),
            root_ids=store.all_root_ids[active_idx].astype(np.int64, copy=False),
            primary_neuropils=p_np.astype(str), dale_signs=torch.from_numpy(local_dale),
            sensory_indices=sensory_indices, output_neuron_indices=output_indices,
            kc_mbon_map=kc_mbon_map, w_init_csr_cpu=w_init_csr_cpu, w_0_row_norms=w_0_row_norms,
            spectral_radius_raw=float(rho_raw), spectral_radius_scaled=float(rho_scaled),
            esp_delta=float(esp_delta), esp_passed=bool(esp_passed),
            associative_indices=assoc_indices, dan_indices=dan_indices,
            manifest_hash=_resolve_manifest_hash(store.manifest), raw_edge_magnitudes=raw_magnitudes,
            esp_alpha=float(reservoir_cfg.alpha) if run_esp else None,
        )
