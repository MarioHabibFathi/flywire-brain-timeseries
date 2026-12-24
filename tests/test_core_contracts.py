"""Unit tests for Tier 0 contracts, config, taxonomy, seeds, hardware, and assertions."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from pydantic import ValidationError

from biocrrl.core.assertions import (
    assert_csr_int32,
    assert_fp64_psd,
    assert_frozen_substrate,
    assert_nb_state,
    assert_readout_orientation,
)
from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import (
    ExecutionPlan,
    ExtractedCircuit,
    PlasticEdgeIndexMap,
    PlasticityLearnerState,
    ReservoirState,
    RLSLearnerState,
)
from biocrrl.core.exceptions import BioCRRLError, ResourceBudgetError, RLIntegrityError
from biocrrl.core.hardware import HardwareFallbackChain, MemoryEstimator, resolve_k_sub
from biocrrl.core.seeds import NAMED_SEED_STREAMS, SeedRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent


def _dummy_circuit(n_neurons: int = 16, n_edges: int = 32) -> ExtractedCircuit:
    crow = torch.zeros(n_neurons + 1, dtype=torch.int32)
    col = torch.zeros(n_edges, dtype=torch.int32)
    val = torch.ones(n_edges, dtype=torch.float32)
    w_csr = torch.sparse_csr_tensor(crow, col, val, size=(n_neurons, n_neurons))
    kc_map = PlasticEdgeIndexMap(
        csr_val_idx=torch.arange(4, dtype=torch.int64),
        post_row_idx=torch.arange(4, dtype=torch.int64),
        pre_col_idx=torch.arange(4, dtype=torch.int64),
        unique_post_neurons=torch.arange(4, dtype=torch.int64),
        w_static_row_norm_sq=torch.ones(4, dtype=torch.float32),
    )
    return ExtractedCircuit(
        cache_key="test_key",
        selection_query="super_region:MB",
        canonical_layer=3,
        member_of_layers=(3,),
        neuropils=("MB_CA_L",),
        n_neurons=n_neurons,
        n_edges=n_edges,
        root_ids=np.arange(n_neurons, dtype=np.int64),
        primary_neuropils=np.array(["MB_CA_L"] * n_neurons),
        dale_signs=torch.ones(n_neurons, dtype=torch.float32),
        sensory_indices={"olfactory": torch.arange(2, dtype=torch.int64)},
        output_neuron_indices=torch.arange(2, dtype=torch.int64),
        kc_mbon_map=kc_map,
        w_init_csr_cpu=w_csr,
        w_0_row_norms=torch.ones(n_neurons, dtype=torch.float32),
        spectral_radius_raw=1.0,
        spectral_radius_scaled=1.0,
        esp_delta=0.1,
        esp_passed=True,
    )


def test_canonical_config_defaults_and_immutability() -> None:
    """Verify canonical v14.3/v14.4 defaults, frozen schemas, sha256, and flat params."""
    cfg = BioCRRLConfig()
    assert cfg.backend == "pytorch"
    assert cfg.tracking == ()
    assert cfg.connectome.weight_norm == "none"
    assert cfg.connectome.nt_signs.glutamate == -1
    assert cfg.connectome.nt_signs.dopamine == 1
    assert cfg.connectome.exclude_modulatory is False
    assert cfg.selection.query == "ALL"
    assert cfg.selection.membership == "synapse"
    assert cfg.reservoir.k_sub == "auto"
    assert cfg.reservoir.activation == "tanh"
    assert cfg.reservoir.sigma_noise == 1e-5
    assert cfg.input.mode == "A"
    assert cfg.input.gamma_in == 0.1
    assert cfg.ppo.gamma == 1.0
    assert cfg.strategy.name == "static_ridge"
    assert cfg.strategy.c_size == 0.05
    assert cfg.strategy.c_switch == 0.05
    assert cfg.tracking_config.tensorboard_dir.lower().startswith("d:/")
    assert "d:/" in cfg.tracking_config.mlflow_tracking_uri.lower()
    assert "d:/" in cfg.tracking_config.mlflow_artifact_location.lower()

    with pytest.raises((ValidationError, TypeError, AttributeError)):
        cfg.seed = 99  # type: ignore[misc]

    cfg_same = BioCRRLConfig()
    cfg_flat = BioCRRLConfig.from_flat_params(
        backend="pytorch",
        strategy="routing",
        input_mode="C_energy_matched",
        weight_norm="in_strength",
        population="output",
        membership="neuron",
        gamma_in=0.25,
        ppo_gamma=0.99,
        c_size=0.1,
        tracking="mlflow",
    )
    assert cfg.sha256() == cfg_same.sha256()
    assert cfg.sha256() != cfg_flat.sha256()
    assert cfg_flat.strategy.name == "s5_routing"
    assert cfg_flat.input.mode == "C_energy_matched"
    assert cfg_flat.connectome.weight_norm == "in_strength"
    assert cfg_flat.readout.population == "output"
    assert cfg_flat.selection.membership == "neuron"
    assert cfg_flat.input.gamma_in == 0.25
    assert cfg_flat.ppo.gamma == 0.99
    assert cfg_flat.strategy.c_size == 0.1
    assert cfg_flat.tracking == ("mlflow",)

    circuit = _dummy_circuit()
    with pytest.raises(FrozenInstanceError):
        circuit.n_neurons = 999  # type: ignore[misc]

    plan = ExecutionPlan(
        backend="pytorch",
        device="cpu",
        batch_size=32,
        k_sub=1,
        host_feature_dtype="float32",
        pooling_mode="multiscale",
    )
    with pytest.raises(FrozenInstanceError):
        plan.batch_size = 16  # type: ignore[misc]


def test_taxonomy_yaml_partition_invariants() -> None:
    """Verify exact 11 super-regions, 79 disjoint neuropils, and sensory exclusions."""
    raw = yaml.safe_load((REPO_ROOT / "configs" / "taxonomy" / "default.yaml").read_text("utf-8"))
    super_regions: dict[str, list[str]] = raw["super_regions"]
    assert len(super_regions) == 11
    assert "GNATH" in super_regions
    assert "GNG" in super_regions["GNATH"]
    assert "AL_AMM" in super_regions

    all_neuropils = [np_name for members in super_regions.values() for np_name in members]
    assert len(all_neuropils) == 79
    assert len(set(all_neuropils)) == 79
    assert set(super_regions.keys()).isdisjoint(set(all_neuropils))

    periphery = raw["sensory_periphery"]
    active_sensory = set(periphery["olfactory"] + periphery["mechanosensory"] + periphery["visual"])
    assert {"LO_L", "LO_R", "LOP_L", "LOP_R"}.isdisjoint(active_sensory)


def test_law3_state_separation() -> None:
    """Verify fast ReservoirState resets cleanly while learner states have no reset."""
    assert not hasattr(PlasticityLearnerState, "reset_sequence")
    assert not hasattr(RLSLearnerState, "reset_sequence")

    state = ReservoirState(
        x=torch.ones((5, 3), dtype=torch.float32),
        eligibility=torch.ones((4, 3), dtype=torch.float32),
        class_evidence=torch.ones((2, 3), dtype=torch.float32),
    )
    state.reset_sequence(done_mask=torch.tensor([True, False, True]))
    assert torch.all(state.x[:, 0] == 0.0)
    assert torch.all(state.x[:, 1] == 1.0)
    assert torch.all(state.x[:, 2] == 0.0)
    assert torch.all(state.eligibility[:, 0] == 0.0)
    assert torch.all(state.eligibility[:, 1] == 1.0)
    assert torch.all(state.class_evidence[:, 2] == 0.0)

    state.reset_sequence()
    assert torch.all(state.x == 0.0)
    assert torch.all(state.eligibility == 0.0)
    assert torch.all(state.class_evidence == 0.0)


def test_seed_registry_order_independence_and_forks() -> None:
    """Verify all 8 named streams are order-independent, isolated, and fork-safe."""
    reg_a = SeedRegistry(42)
    reg_b = SeedRegistry(42)

    # Access streams in reverse order on reg_b.
    draws_b = {s: reg_b.numpy_rng(s).random(4) for s in reversed(NAMED_SEED_STREAMS)}
    draws_a = {s: reg_a.numpy_rng(s).random(4) for s in NAMED_SEED_STREAMS}
    for stream in NAMED_SEED_STREAMS:
        np.testing.assert_array_equal(draws_a[stream], draws_b[stream])
        s_int = reg_a.int_seed(stream)
        assert 1 <= s_int <= (2**31 - 1)
        assert s_int == reg_b.int_seed(stream)
        t_a = torch.rand(4, generator=reg_a.torch_generator(stream))
        t_b = torch.rand(4, generator=reg_b.torch_generator(stream))
        assert torch.equal(t_a, t_b)

    # Distinct streams produce distinct outputs.
    assert not np.array_equal(draws_a["w_in"], draws_a["phi"])

    # Forks are order-independent and distinct from parent and sibling forks.
    f1_first = reg_a.fork(1)
    f0_second = reg_a.fork(0)
    f0_first = reg_b.fork(0)
    np.testing.assert_array_equal(
        f0_first.numpy_rng("nulls").random(4),
        f0_second.numpy_rng("nulls").random(4),
    )
    assert not np.array_equal(
        f0_first.numpy_rng("nulls").random(4),
        f1_first.numpy_rng("nulls").random(4),
    )
    assert not np.array_equal(
        f0_first.numpy_rng("nulls").random(4),
        draws_a["nulls"],
    )


def test_memory_estimator_and_fallback_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify full-brain analytical estimate and ordered 5-step fallback chain."""
    est = MemoryEstimator.estimate(
        n_neurons=136_482,
        n_edges=4_916_231,
        batch_size=64,
        d_proj=512,
        k_proj=4,
        n_samples=100,
    )
    assert 35.0 < est.breakdown["w_conn_mb"] < 42.0
    assert 3.8 < est.breakdown["phi_mb"] < 4.6

    assert resolve_k_sub("auto", 30.0) == 3
    assert resolve_k_sub("auto", 50.0) == 1
    assert resolve_k_sub(4, 10.0) == 4

    class _Recorder:
        def __init__(self) -> None:
            self.events: list[str] = []

        def on_fallback_triggered(self, reason: str, plan: ExecutionPlan) -> None:
            self.events.append(f"{reason}:{plan.device}:{plan.batch_size}")

    # Tight VRAM triggers batch halving then CPU fallback.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cfg = BioCRRLConfig()
    rec = _Recorder()
    chain = HardwareFallbackChain()
    plan_vram = chain.resolve(
        cfg,
        n_neurons=136_482,
        n_edges=4_916_231,
        n_samples=16,
        vram_gb=0.05,
        ram_gb=64.0,
        observers=[rec],
    )
    assert plan_vram.batch_size == 4
    assert plan_vram.device == "cpu"
    assert "halve_batch_size" in plan_vram.fallbacks_triggered
    assert plan_vram.fallbacks_triggered[-1] == "cpu_sparse_fallback"
    assert len(rec.events) == len(plan_vram.fallbacks_triggered)

    # Tight RAM triggers fp16, multiscale->mean, and projected_pooling.
    plan_ram = chain.resolve(
        cfg,
        n_neurons=20_000,
        n_edges=100_000,
        n_samples=500,
        vram_gb=24.0,
        ram_gb=0.02,
    )
    assert plan_ram.host_feature_dtype == "float16"
    assert plan_ram.pooling_mode == "projected_mean"
    assert plan_ram.fallbacks_triggered == (
        "fp16_host_features",
        "multiscale_to_mean_pooling",
        "projected_pooling",
    )

    cfg_term = BioCRRLConfig.from_flat_params(pooling="terminal")
    plan_term = chain.resolve(
        cfg_term,
        n_neurons=20_000,
        n_edges=100_000,
        n_samples=500,
        vram_gb=24.0,
        ram_gb=0.02,
    )
    assert plan_term.pooling_mode == "projected_terminal"

    with pytest.raises(ResourceBudgetError):
        chain.resolve(
            cfg,
            n_neurons=136_482,
            n_edges=4_916_231,
            vram_gb=0.01,
            ram_gb=64.0,
            enable_fallbacks=False,
        )


def test_boundary_assertions() -> None:
    """Verify CSR, (N, B) state, readout orientation, float64 PSD, and frozen checks."""
    crow = torch.tensor([0, 1, 2], dtype=torch.int32)
    col = torch.tensor([0, 1], dtype=torch.int32)
    val = torch.tensor([1.0, 2.0], dtype=torch.float32)
    csr = torch.sparse_csr_tensor(crow, col, val, size=(2, 2))
    assert_csr_int32(csr)

    csr_i64 = torch.sparse_csr_tensor(crow.to(torch.int64), col.to(torch.int64), val, size=(2, 2))
    with pytest.raises(BioCRRLError):
        assert_csr_int32(csr_i64)

    x_nb = torch.zeros((8, 4), dtype=torch.float32)
    assert_nb_state(x_nb, n_neurons=8, batch_size=4)
    assert_nb_state(np.zeros((8, 4), dtype=np.float32), n_neurons=8, batch_size=4)
    with pytest.raises(BioCRRLError):
        assert_nb_state(x_nb.T, n_neurons=4, batch_size=8)  # non-contiguous
    with pytest.raises(BioCRRLError):
        assert_nb_state(x_nb, n_neurons=4, batch_size=8)

    assert_readout_orientation(np.zeros((3, 16)), d_out=3, d_feat=16)
    with pytest.raises(BioCRRLError):
        assert_readout_orientation(np.zeros((16, 3)), d_out=3, d_feat=16)

    psd = np.eye(4, dtype=np.float64) * 2.0
    assert_fp64_psd(psd)
    assert_fp64_psd(torch.eye(4, dtype=torch.float64))
    with pytest.raises(BioCRRLError):
        assert_fp64_psd(psd.astype(np.float32))
    with pytest.raises(BioCRRLError):
        assert_fp64_psd(-np.eye(4, dtype=np.float64))

    assert_frozen_substrate(csr)
    grad_tensor = torch.ones((2, 2), requires_grad=True)
    with pytest.raises(RLIntegrityError):
        assert_frozen_substrate(grad_tensor)
