"""Tests for FlyWire taxonomy, selection parser, scaling, extraction, and cache."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse

from biocrrl.backends import BackendFactory
from biocrrl.connectome import (
    ConnectomeCache,
    SelectionParser,
    SubcircuitBuilder,
    TaxonomyRegistry,
    apply_weight_normalisation,
    compute_spectral_radius_safe,
    step_normalised_power_iteration,
)
from biocrrl.core import BioCRRLConfig, SelectionValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def d_tmp_cache_dir() -> Path:
    base = REPO_ROOT / ".tmp" / f"test_cache_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_taxonomy_and_selection_parser_invariants() -> None:
    """Verify 79 disjoint neuropils, 11 super-regions, 2047 L4 sets, and errors."""
    taxonomy = TaxonomyRegistry(REPO_ROOT / "configs" / "taxonomy" / "default.yaml")
    assert len(taxonomy.neuropils) == 79
    assert len(taxonomy.super_regions) == 11
    all_sr_nps = [np_name for nps in taxonomy.super_regions.values() for np_name in nps]
    assert len(all_sr_nps) == 79
    assert len(set(all_sr_nps)) == 79

    parser = SelectionParser(taxonomy)

    gng = parser.parse("GNG")
    assert gng.canonical_layer == 1
    assert tuple(gng.neuropils) == ("GNG",)

    gnath = parser.parse("GNATH")
    assert gnath.canonical_layer == 2
    assert len(gnath.neuropils) == 5
    assert set(gng.neuropils) != set(gnath.neuropils)

    al_amm = parser.parse("AL_AMM")
    assert al_amm.canonical_layer == 2
    assert len(al_amm.neuropils) == 4

    cx_mb = parser.parse("CX+MB")
    assert cx_mb.canonical_layer == 4
    assert len(cx_mb.neuropils) == 12

    all_minus_ol = parser.parse("ALL-OL")
    assert all_minus_ol.canonical_layer == 4
    assert len(all_minus_ol.neuropils) == 69

    mixed = parser.parse("CX+LAL_L+LAL_R")
    assert mixed.canonical_layer == 3
    assert len(mixed.neuropils) == 6

    full = parser.parse("ALL")
    assert full.canonical_layer == 5
    assert len(full.neuropils) == 79
    assert tuple(full.member_of_layers) == (3, 4, 5)

    l4_all = parser.enumerate_layer4_selections()
    assert len(l4_all) == 2047
    distinct_sets = {frozenset(sel.neuropils) for sel in l4_all}
    assert len(distinct_sets) == 2047

    with pytest.raises(SelectionValidationError):
        parser.parse("UNKNOWN_NP")
    with pytest.raises(SelectionValidationError):
        parser.parse("CX-CX")


def test_scaling_numerical_safeguards() -> None:
    """Verify power-iteration overflow immunity, zero-row norm safety, and DAG fallback."""
    # Large spectral radius (rho = 300.0) without float64 power overflow
    n = 16
    rng = np.random.default_rng(7)
    dense = rng.uniform(0.5, 1.5, size=(n, n))
    np.fill_diagonal(dense, 0.0)
    cur_rho = float(np.max(np.abs(np.linalg.eigvals(dense))))
    mat_large = scipy.sparse.csr_matrix(dense * (300.0 / cur_rho), dtype=np.float64)
    rho_est = step_normalised_power_iteration(mat_large, n_steps=200, seed=7)
    assert np.isfinite(rho_est)
    assert abs(rho_est - 300.0) / 300.0 < 1e-2

    # Zero in-strength row (pure source afferent row) produces zero NaNs
    w_source = scipy.sparse.csr_matrix(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, -1.0],
                [0.0, 3.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    w_normed = apply_weight_normalisation(w_source, weight_norm="in_strength")
    assert np.all(np.isfinite(w_normed.data))
    assert w_normed.getrow(0).nnz == 0

    # Acyclic DAG (rho == 0) falls back cleanly to sigma_max scaling
    w_dag = scipy.sparse.csr_matrix(
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.0],
            ],
            dtype=np.float64,
        )
    )
    rho_dag, _, _ = compute_spectral_radius_safe(w_dag, seed=42)
    assert rho_dag == pytest.approx(0.0, abs=1e-9)
    from biocrrl.connectome import scale_connectome_weights

    w_dag_scaled, _, rho_after, _ = scale_connectome_weights(
        w_dag, weight_norm="none", rho_target=1.0, seed=42
    )
    assert np.all(np.isfinite(w_dag_scaled.data))
    assert np.isfinite(rho_after)
    smax = float(np.linalg.svd(w_dag_scaled.toarray(), compute_uv=False)[0])
    assert smax == pytest.approx(1.0, rel=1e-3)


def test_real_flywire_all_and_monotonicity_and_cache(d_tmp_cache_dir: Path) -> None:
    """Validate real FlyWire 783 extraction counts, monotonicity, disk & device caches."""
    cache = ConnectomeCache(cache_dir=d_tmp_cache_dir, max_cpu_entries=8, max_device_slots=2)

    cfg_all = BioCRRLConfig.from_flat_params(
        selection="ALL",
        membership="synapse",
        theta_syn=3,
        weight_norm="none",
        rho_target=1.0,
        seed=42,
    )
    circuit_all = cache.get_circuit(cfg_all, run_esp=True)

    assert circuit_all.n_neurons == 136_482
    assert circuit_all.n_edges == 4_916_231
    assert len(circuit_all.kc_mbon_map.csr_val_idx) == 29_631
    assert circuit_all.spectral_radius_raw > 100.0
    assert abs(circuit_all.spectral_radius_scaled - 1.0) < 1e-3

    # Verify zero self-loops and zero isolated neurons
    crow = circuit_all.w_init_csr_cpu.crow_indices().numpy()
    col = circuit_all.w_init_csr_cpu.col_indices().numpy()
    val = circuit_all.w_init_csr_cpu.values().numpy()
    w_scipy = scipy.sparse.csr_matrix(
        (val.astype(np.float64), col, crow),
        shape=(circuit_all.n_neurons, circuit_all.n_neurons),
    )
    assert np.all(w_scipy.diagonal() == 0.0)
    in_deg = np.diff(crow)
    out_deg = np.bincount(col, minlength=circuit_all.n_neurons)
    assert np.all((in_deg + out_deg) > 0)

    # Verify ARPACK spectral radius ~ 1.0 on scaled matrix
    vals_eigs = scipy.sparse.linalg.eigs(w_scipy, k=1, which="LM", return_eigenvectors=False)
    assert abs(float(np.abs(vals_eigs[0])) - 1.0) < 1e-3

    # Verify LO/LOP excluded from sensory periphery and output neurons non-empty
    assert circuit_all.output_neuron_indices.numel() > 0
    taxonomy = TaxonomyRegistry(REPO_ROOT / "configs" / "taxonomy" / "default.yaml")
    deep_optic = {"LO_L", "LO_R", "LOP_L", "LOP_R"}
    for pool in ("olfactory", "mechanosensory", "visual", "relay"):
        assert pool in circuit_all.sensory_indices
    for sp_nps in taxonomy.sensory_periphery.values():
        assert deep_optic.isdisjoint(set(sp_nps))
    c_deep = cache.get_circuit(
        BioCRRLConfig.from_flat_params(selection="LO_L+LO_R+LOP_L+LOP_R", seed=42),
        run_esp=False,
    )
    assert all(idx.numel() == 0 for idx in c_deep.sensory_indices.values())

    # Verify disk .npz/.json reload preserves int64 root_ids bijection with allow_pickle=False
    json_path = d_tmp_cache_dir / f"{circuit_all.cache_key}.json"
    npz_path = d_tmp_cache_dir / f"{circuit_all.cache_key}.npz"
    assert json_path.exists() and npz_path.exists()
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(meta["root_ids"]) == 136_482
    with np.load(npz_path, allow_pickle=False) as zf:
        assert zf["root_ids"].dtype == np.int64
    cache_reloaded = ConnectomeCache(cache_dir=d_tmp_cache_dir, max_cpu_entries=8, max_device_slots=2)
    circuit_reloaded = cache_reloaded.get_circuit(cfg_all, run_esp=True)
    assert np.array_equal(circuit_reloaded.root_ids, circuit_all.root_ids)
    assert circuit_reloaded.n_edges == circuit_all.n_edges

    # Verify synapse union monotonicity: E(EB) U E(PB) <= E(EB+PB) & Dale sign consistency
    def _edge_root_set(c) -> set[tuple[int, int]]:
        r = c.root_ids
        c_crow = c.w_init_csr_cpu.crow_indices().numpy()
        c_col = c.w_init_csr_cpu.col_indices().numpy()
        rows = np.repeat(np.arange(c.n_neurons, dtype=np.int32), np.diff(c_crow))
        return set(zip(r[c_col].tolist(), r[rows].tolist()))

    c_eb = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="EB", seed=42), run_esp=False)
    c_pb = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="PB", seed=42), run_esp=False)
    c_ebpb = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="EB+PB", seed=42), run_esp=False)
    assert (_edge_root_set(c_eb) | _edge_root_set(c_pb)).issubset(_edge_root_set(c_ebpb))

    # Global Dale sign consistency between EB and ALL
    all_pos = np.searchsorted(circuit_all.root_ids, c_eb.root_ids)
    assert np.array_equal(circuit_all.root_ids[all_pos], c_eb.root_ids)
    assert np.array_equal(
        circuit_all.dale_signs.numpy()[all_pos],
        c_eb.dale_signs.numpy(),
    )

    # Verify bounded device-slot LRU eviction and PyTorch/TF SpMM parity on NO (L1)
    c_no = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="NO", seed=42), run_esp=False)
    pt_backend = BackendFactory.create("pytorch", device="cpu")
    tf_backend = BackendFactory.create("tensorflow", device="cpu")

    v_pt_no = cache.get_backend_sparse_view(c_no, pt_backend)
    v_tf_no = cache.get_backend_sparse_view(c_no, tf_backend)
    assert len(cache._device_views) == 2

    # Adding a 3rd view evicts the oldest slot (max_device_slots=2)
    _ = cache.get_backend_sparse_view(c_eb, pt_backend)
    assert len(cache._device_views) == 2

    rng = np.random.default_rng(123)
    x_np = rng.standard_normal((c_no.n_neurons, 4), dtype=np.float32)
    y_pt = pt_backend.to_numpy(pt_backend.spmm(v_pt_no, pt_backend.to_tensor(x_np, "float32")))
    y_tf = tf_backend.to_numpy(tf_backend.spmm(v_tf_no, tf_backend.to_tensor(x_np, "float32")))
    assert y_pt.shape == (c_no.n_neurons, 4)
    assert y_tf.shape == (c_no.n_neurons, 4)
    assert float(np.max(np.abs(y_pt - y_tf))) < 1e-5
    assert SubcircuitBuilder is not None
