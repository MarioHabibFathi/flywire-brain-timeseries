"""Tests for Tier 2A InputEncoder, ReservoirStepper, diagnostics, nulls, snowball, and CUDA VRAM."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import connected_components

from biocrrl.backends import BackendFactory
from biocrrl.connectome import ConnectomeCache, NullGraphFactory, sample_connected_snowball
from biocrrl.core import BioCRRLConfig, InputConfig, ReservoirConfig, SeedRegistry
from biocrrl.preprocessing import compute_safe_washout
from biocrrl.readouts import ProjectionFactory
from biocrrl.reservoir import (
    InputEncoder,
    ReservoirStepper,
    check_echo_state_property,
    compute_perturbation_and_snr_diagnostics,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def d_tmp_cache_dir() -> Path:
    base = REPO_ROOT / ".tmp" / f"test_dyn_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_input_encoder_modes_fanin_and_4tier_cascade(d_tmp_cache_dir: Path) -> None:
    """Verify modes A/B/C/C_energy_matched, partitioned vs shared fan-in, and 4-tier cascade."""
    cache = ConnectomeCache(cache_dir=d_tmp_cache_dir, max_cpu_entries=8, max_device_slots=2)
    seeds = SeedRegistry(42)

    c_all = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="ALL", seed=42), run_esp=False)
    c_ol = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="OL", seed=42), run_esp=False)
    c_relay = cache.get_circuit(
        BioCRRLConfig.from_flat_params(selection="LAL_L+LAL_R+BU_L+BU_R", seed=42), run_esp=False
    )
    c_no = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="NO", seed=42), run_esp=False)

    # 4-tier sensory fallback cascade on D=1
    enc_all = InputEncoder.build(c_all, 1, InputConfig(mode="A", modality_map="auto"), seeds)
    assert enc_all.spec.fallback_tier == 0
    assert enc_all.spec.resolved_mode == "A"
    assert enc_all.spec.resolved_sensory_pool == "olfactory"
    assert enc_all.spec.n_injected >= enc_all.spec.n_inj_min

    enc_ol = InputEncoder.build(c_ol, 1, InputConfig(mode="A", modality_map="auto"), seeds)
    assert enc_ol.spec.fallback_tier == 1
    assert enc_ol.spec.resolved_mode == "A"
    assert enc_ol.spec.resolved_sensory_pool == "visual"
    assert enc_ol.spec.n_injected >= enc_ol.spec.n_inj_min

    enc_relay = InputEncoder.build(c_relay, 1, InputConfig(mode="A", modality_map="auto"), seeds)
    assert enc_relay.spec.fallback_tier == 2
    assert enc_relay.spec.resolved_mode == "A"
    assert enc_relay.spec.resolved_sensory_pool == "relay"
    assert enc_relay.spec.n_injected >= enc_relay.spec.n_inj_min

    enc_no = InputEncoder.build(c_no, 1, InputConfig(mode="A", modality_map="auto"), seeds)
    assert enc_no.spec.fallback_tier == 3
    assert enc_no.spec.resolved_mode == "C"
    assert enc_no.spec.resolved_sensory_pool == "all_uniform"
    assert enc_no.spec.n_injected == c_no.n_neurons

    # Multivariate D=8 partitioned (D_i == 1) vs shared (D_i == 8) on AL_AMM
    c_al = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="AL_AMM", seed=42), run_esp=False)
    enc_part = InputEncoder.build(
        c_al, 8, InputConfig(mode="A", modality_map="partitioned", gamma_in=0.5), seeds
    )
    enc_shared = InputEncoder.build(
        c_al, 8, InputConfig(mode="A", modality_map="shared", gamma_in=0.5), seeds
    )
    part_nz = enc_part.spec.channel_fan_in[enc_part.spec.channel_fan_in > 0]
    shared_nz = enc_shared.spec.channel_fan_in[enc_shared.spec.channel_fan_in > 0]
    assert np.all(part_nz == 1)
    assert np.all(shared_nz == 8)
    assert enc_part.spec.w_in_dense.shape == (c_al.n_neurons, 8)

    # Energy parity across A, B, and C_energy_matched
    enc_b = InputEncoder.build(
        c_al, 8, InputConfig(mode="B", modality_map="shared", gamma_in=0.5, p_inject=0.2), seeds
    )
    enc_cem = InputEncoder.build(
        c_al, 8, InputConfig(mode="C_energy_matched", modality_map="shared", gamma_in=0.5), seeds
    )
    e_a = float(np.sum(enc_shared.spec.w_in_scipy.data ** 2))
    e_b = float(np.sum(enc_b.spec.w_in_scipy.data ** 2))
    e_cem = float(np.sum(enc_cem.spec.w_in_scipy.data ** 2))
    assert enc_b.spec.w_in_scipy.nnz < enc_shared.spec.w_in_scipy.nnz
    assert abs(e_cem - e_a) / max(e_a, 1e-12) < 0.15
    assert abs(e_b - e_a) / max(e_a, 1e-12) < 0.25

    enc_c = InputEncoder.build(c_al, 4, InputConfig(mode="C", gamma_in=0.1), seeds)
    assert enc_c.spec.resolved_mode == "C"
    assert enc_c.spec.w_in_scipy.shape == (c_al.n_neurons, 4)


def test_reservoir_stepper_pytorch_tensorflow_parity_on_cx(d_tmp_cache_dir: Path) -> None:
    """Assert < 1e-5 pooled feature parity across PyTorch and TensorFlow on FlyWire CX."""
    cache = ConnectomeCache(cache_dir=d_tmp_cache_dir, max_cpu_entries=8, max_device_slots=4)
    c_cx = cache.get_circuit(
        BioCRRLConfig.from_flat_params(selection="CX", weight_norm="in_strength", seed=42),
        run_esp=False,
    )
    seeds = SeedRegistry(42)
    encoder = InputEncoder.build(c_cx, 3, InputConfig(mode="C", gamma_in=0.2), seeds)

    pt_backend = BackendFactory.create("pytorch", device="cpu")
    tf_backend = BackendFactory.create("tensorflow", device="cpu")

    lengths = np.array([1, 3, 8, 24], dtype=np.int32)
    washouts = compute_safe_washout(lengths)
    rng = np.random.default_rng(7)
    u_tdb = rng.standard_normal((24, 3, 4)).astype(np.float32)

    proj = ProjectionFactory.create(c_cx.n_neurons, d_proj=128, k_proj=4, seed=42)
    subset = np.arange(min(32, c_cx.n_neurons), dtype=np.int32)

    for activation in ("tanh", "rate"):
        for k_sub in (1, 3):
            res_cfg = ReservoirConfig(alpha=0.2, activation=activation, sigma_noise=0.0)
            s_pt = ReservoirStepper(c_cx, encoder, pt_backend, res_cfg, seeds, cache=cache)
            s_tf = ReservoirStepper(c_cx, encoder, tf_backend, res_cfg, seeds, cache=cache)

            for p_mode, opt_proj, opt_sub in (
                ("multiscale", None, None),
                ("projected_multiscale", proj, None),
                ("mean", None, subset),
            ):
                feat_pt = s_pt.harvest_batch_pooled(
                    u_tdb, lengths, washouts, pooling_mode=p_mode, k_sub=k_sub,
                    sigma_noise=0.0, projector=opt_proj, neuron_subset=opt_sub,
                )
                feat_tf = s_tf.harvest_batch_pooled(
                    u_tdb, lengths, washouts, pooling_mode=p_mode, k_sub=k_sub,
                    sigma_noise=0.0, projector=opt_proj, neuron_subset=opt_sub,
                )
                assert feat_pt.shape == feat_tf.shape
                assert float(np.max(np.abs(feat_pt - feat_tf))) < 1e-5


def test_esp_and_perturbation_snr_diagnostics(d_tmp_cache_dir: Path) -> None:
    """Verify noiseless ESP check and differential perturbation + SNR diagnostics."""
    cache = ConnectomeCache(cache_dir=d_tmp_cache_dir, max_cpu_entries=8, max_device_slots=2)
    c_al_mb = cache.get_circuit(
        BioCRRLConfig.from_flat_params(selection="AL_AMM+MB", weight_norm="in_strength", seed=42),
        run_esp=False,
    )
    seeds = SeedRegistry(42)
    encoder = InputEncoder.build(c_al_mb, 1, InputConfig(mode="A", gamma_in=0.5), seeds)
    backend = BackendFactory.create("pytorch", device="cpu")
    res_cfg = ReservoirConfig(alpha=0.2, activation="tanh", sigma_noise=1e-5)
    stepper = ReservoirStepper(c_al_mb, encoder, backend, res_cfg, seeds, cache=cache)

    esp_res = check_echo_state_property(stepper, n_steps=500, seed=42)
    assert esp_res["esp_passed"] is True
    assert esp_res["esp_delta"] < 1e-3

    u_dt = np.ones((1, 40), dtype=np.float32)
    diag = compute_perturbation_and_snr_diagnostics(stepper, u_dt, k_sub=1, sigma_noise=1e-5, seed=42)
    assert diag["mean_active_signal_fraction"] > 0.0
    assert diag["max_active_signal_fraction"] >= diag["mean_active_signal_fraction"]
    assert 0.0 <= diag["mean_saturation_fraction"] <= 1.0

    latencies = diag["arrival_latency_by_neuropil"]
    snrs = diag["snr_db_by_neuropil"]
    assert any(v is not None and 1 <= v <= 40 for v in latencies.values())
    assert latencies.get("AL_L") == 1 or latencies.get("AL_R") == 1
    assert any(np.isfinite(val) and val > 10.0 for val in snrs.values())


def test_nulls_and_connected_snowball_invariants(d_tmp_cache_dir: Path) -> None:
    """Verify ER/WS/MS nulls (exact MS degree & out-strength) and connected snowball BFS."""
    cache = ConnectomeCache(cache_dir=d_tmp_cache_dir, max_cpu_entries=8, max_device_slots=2)
    c_no = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="NO", seed=42), run_esp=False)

    def _csr_stats(cir) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        crow = cir.w_init_csr_cpu.crow_indices().numpy()
        col = cir.w_init_csr_cpu.col_indices().numpy()
        val = cir.w_init_csr_cpu.values().numpy().astype(np.float64)
        in_deg = np.diff(crow)
        out_deg = np.bincount(col, minlength=cir.n_neurons)
        out_sum = np.bincount(col, weights=val, minlength=cir.n_neurons)
        return in_deg, out_deg, out_sum

    in_base, out_base, out_sum_base = _csr_stats(c_no)
    base_scale = (
        c_no.spectral_radius_raw / c_no.spectral_radius_scaled
        if c_no.spectral_radius_scaled > 1e-12
        else 1.0
    )

    for kind in ("er", "ws", "ms"):
        null_c = NullGraphFactory.generate(c_no, kind=kind, seed=7, run_esp=False)
        assert null_c.n_neurons == c_no.n_neurons
        assert null_c.n_edges == c_no.n_edges
        assert set(null_c.sensory_indices.keys()) == set(c_no.sensory_indices.keys())
        for k in c_no.sensory_indices:
            assert torch.equal(null_c.sensory_indices[k], c_no.sensory_indices[k])

        if kind == "ms":
            in_ms, out_ms, out_sum_ms = _csr_stats(null_c)
            np.testing.assert_array_equal(in_ms, in_base)
            np.testing.assert_array_equal(out_ms, out_base)
            assert torch.equal(null_c.dale_signs, c_no.dale_signs)
            ms_scale = (
                null_c.spectral_radius_raw / null_c.spectral_radius_scaled
                if null_c.spectral_radius_scaled > 1e-12
                else 1.0
            )
            np.testing.assert_allclose(
                out_sum_ms * ms_scale, out_sum_base * base_scale, rtol=1e-4, atol=1e-5
            )

    c_cx = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="CX", seed=42), run_esp=False)
    sb = sample_connected_snowball(c_cx, target_n=200, seed=42, run_esp=False)
    assert sb.n_neurons == 200
    w_sb = sp.csr_matrix(
        (
            sb.w_init_csr_cpu.values().numpy(),
            sb.w_init_csr_cpu.col_indices().numpy(),
            sb.w_init_csr_cpu.crow_indices().numpy(),
        ),
        shape=(sb.n_neurons, sb.n_neurons),
    )
    n_comp, _ = connected_components(w_sb, directed=False, return_labels=True)
    assert n_comp == 1


def test_full_brain_cuda_peak_vram_under_budget(d_tmp_cache_dir: Path) -> None:
    """Enforce < 1.5 GB peak VRAM gate on full-brain ALL (136k neurons, 4.9M edges, B=32)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available for RTX 2070 VRAM gate.")

    cache = ConnectomeCache(cache_dir=d_tmp_cache_dir, max_cpu_entries=4, max_device_slots=2)
    c_all = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="ALL", seed=42), run_esp=False)
    seeds = SeedRegistry(42)
    encoder = InputEncoder.build(c_all, 1, InputConfig(mode="A", gamma_in=0.5), seeds)
    cuda_backend = BackendFactory.create("pytorch", device="cuda")
    res_cfg = ReservoirConfig(alpha=0.2, activation="tanh", sigma_noise=0.0)
    stepper = ReservoirStepper(c_all, encoder, cuda_backend, res_cfg, seeds, cache=cache)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    lengths = np.full(32, 30, dtype=np.int32)
    washouts = compute_safe_washout(lengths)
    u_tdb = torch.randn((30, 1, 32), dtype=torch.float32, device="cuda")
    feat = stepper.harvest_batch_pooled(
        u_tdb, lengths, washouts, pooling_mode="multiscale", k_sub=1, sigma_noise=0.0
    )
    torch.cuda.synchronize()
    peak_gb = float(torch.cuda.max_memory_allocated()) / float(1024**3)
    assert feat.shape == (32, 4 * c_all.n_neurons)
    assert peak_gb < 1.5, f"Peak CUDA VRAM {peak_gb:.3f} GB exceeded 1.5 GB gate."
