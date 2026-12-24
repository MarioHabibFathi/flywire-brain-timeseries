"""Step 9 Verification Gate: CoW Plasticity, S2/S3/S4 Strategies, and Non-Destructive Probe."""

from __future__ import annotations

import uuid
import zipfile
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from safetensors.numpy import load as st_load
from safetensors.numpy import save as st_save

from biocrrl.backends import BackendFactory
from biocrrl.core import (
    BioCRRLConfig,
    ClassificationStrategy,
    ExecutionPlan,
    ExtractedCircuit,
    ForecastingStrategy,
    InputConfig,
    PlasticEdgeIndexMap,
    PlasticityConfig,
    ReservoirConfig,
    SeedRegistry,
)
from biocrrl.estimators import BioCRRLForecaster
from biocrrl.eval import ForgettingProbeObserver
from biocrrl.readouts import ProjectionFactory
from biocrrl.reservoir import (
    CopyOnWriteSynapses,
    InputEncoder,
    ReservoirStepper,
    ThreeFactorPlasticityEngine,
    resolve_plastic_edge_map,
)
from biocrrl.rl import (
    CleanRewardOracle,
    LiveStoppingBatchEnv,
)
from biocrrl.strategies import (
    ClassificationStrategyFactory,
    ForecastingStrategyFactory,
    S2PlasticClassificationStrategy,
    S2PlasticForecastingStrategy,
    S3HybridClassificationStrategy,
    S3HybridForecastingStrategy,
    S4AForecastingStrategy,
    S4BClassificationStrategy,
)


def _make_synthetic_circuit(
    n_neurons: int = 24,
    sign_mode: str = "mixed",
    seed: int = 42,
    with_kc_mbon: bool = True,
) -> ExtractedCircuit:
    rng = np.random.default_rng(seed)
    if sign_mode == "exc_only":
        dale = np.ones(n_neurons, dtype=np.float32)
    elif sign_mode == "inh_only":
        dale = -np.ones(n_neurons, dtype=np.float32)
    else:
        dale = np.where(np.arange(n_neurons) % 3 == 2, -1.0, 1.0).astype(np.float32)

    rows, cols, vals = [], [], []
    for post in range(n_neurons):
        for pre in range(n_neurons):
            if post == pre:
                continue
            # Dense enough KC (4..11) -> MBON (12..17) + DAN (20..23) -> MBON + local recurrence
            is_kc_mbon = (4 <= pre < 12) and (12 <= post < 18)
            is_dan_mbon = (20 <= pre < n_neurons) and (12 <= post < 18)
            if is_kc_mbon or is_dan_mbon or rng.random() < 0.25:
                mag = float(rng.uniform(0.05, 0.2))
                rows.append(post)
                cols.append(pre)
                vals.append(dale[pre] * mag)

    w_csr = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n_neurons, n_neurons),
        dtype=np.float32,
    )
    w_csr.sort_indices()
    # Scale spectral radius safely below 0.9
    eigvals = np.linalg.eigvals(w_csr.toarray().astype(np.float64))
    rho_raw = max(float(np.max(np.abs(eigvals))), 1e-3)
    w_csr.data = (w_csr.data * np.float32(0.85 / rho_raw)).astype(np.float32)

    crow = np.ascontiguousarray(w_csr.indptr, dtype=np.int32)
    col = np.ascontiguousarray(w_csr.indices, dtype=np.int32)
    val = np.ascontiguousarray(w_csr.data, dtype=np.float32)
    row_of_edge = np.repeat(np.arange(n_neurons, dtype=np.int32), np.diff(crow))

    if with_kc_mbon:
        kc_mask = (col >= 4) & (col < 12) & (row_of_edge >= 12) & (row_of_edge < 18)
        csr_val_idx = np.flatnonzero(kc_mask).astype(np.int64)
    else:
        csr_val_idx = np.empty(0, dtype=np.int64)

    post_row_idx = row_of_edge[csr_val_idx].astype(np.int32)
    pre_col_idx = col[csr_val_idx].astype(np.int32)
    unique_post = np.unique(post_row_idx).astype(np.int32)
    w0_sq = np.bincount(row_of_edge, weights=val.astype(np.float64) ** 2, minlength=n_neurons)
    pl_sq = np.bincount(post_row_idx, weights=val[csr_val_idx].astype(np.float64) ** 2, minlength=n_neurons)
    w_static_sq = np.maximum(w0_sq - pl_sq, 0.0).astype(np.float32)
    w_0_norms = np.sqrt(np.maximum(w0_sq, 0.0)).astype(np.float32)

    w_cpu = torch.sparse_csr_tensor(
        torch.from_numpy(crow.copy()),
        torch.from_numpy(col.copy()),
        torch.from_numpy(val.copy()),
        size=(n_neurons, n_neurons),
        dtype=torch.float32,
    )
    kc_map = PlasticEdgeIndexMap(
        csr_val_idx=torch.from_numpy(csr_val_idx),
        post_row_idx=torch.from_numpy(post_row_idx),
        pre_col_idx=torch.from_numpy(pre_col_idx),
        unique_post_neurons=torch.from_numpy(unique_post),
        w_static_row_norm_sq=torch.from_numpy(w_static_sq),
    )
    return ExtractedCircuit(
        cache_key=f"synth_{sign_mode}_{n_neurons}_{seed}",
        selection_query="MB",
        canonical_layer=1,
        member_of_layers=(1, 2),
        neuropils=("MB", "AL"),
        n_neurons=n_neurons,
        n_edges=int(val.size),
        root_ids=np.arange(n_neurons, dtype=np.int64) + 1000,
        primary_neuropils=np.array(["MB"] * n_neurons),
        dale_signs=torch.from_numpy(dale),
        sensory_indices={"olfactory": torch.arange(0, 4, dtype=torch.int64), "all": torch.arange(0, 4, dtype=torch.int64)},
        output_neuron_indices=torch.arange(12, 18, dtype=torch.int64),
        kc_mbon_map=kc_map,
        w_init_csr_cpu=w_cpu,
        w_0_row_norms=torch.from_numpy(w_0_norms),
        spectral_radius_raw=rho_raw,
        spectral_radius_scaled=0.85,
        esp_delta=0.1,
        esp_passed=True,
        associative_indices=torch.arange(4, 18, dtype=torch.int64),
        dan_indices={
            "PAM": torch.tensor([20, 21], dtype=torch.int64),
            "PPL1": torch.tensor([22, 23], dtype=torch.int64),
        },
        manifest_hash="synthetic",
    )


def _make_classification_data(seed: int = 42, n_per_cls: int = 10, t_len: int = 24) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, t_len, dtype=np.float32)
    xs, ys = [], []
    for cls, (dc0, dc1, freq) in enumerate(((1.2, 0.0, 1.0), (-1.2, 0.0, 2.5), (0.0, 1.3, 4.0))):
        for _ in range(n_per_cls):
            ph = float(rng.uniform(-0.1, 0.1))
            ch0 = dc0 + 0.4 * np.sin(freq * t + ph) + 0.05 * rng.standard_normal(t_len)
            ch1 = dc1 + 0.4 * np.cos(freq * t + ph) + 0.05 * rng.standard_normal(t_len)
            xs.append(np.stack([ch0, ch1], axis=0).astype(np.float32))
            ys.append(cls)
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64)


def _make_forecast_series(t_len: int = 80, d_ch: int = 2) -> np.ndarray:
    t = np.linspace(0.0, 6.0 * np.pi, t_len, dtype=np.float64)
    rows = [np.sin(t + 0.4 * i) + 0.3 * np.cos(2.0 * t) for i in range(d_ch)]
    return np.stack(rows, axis=0)


def test_strategy_factory_registration_and_protocols() -> None:
    """Factories register s2_plasticity, s3_hybrid, s4_feedback cleanly."""
    for name, cls_type, fc_type in (
        ("s2_plasticity", S2PlasticClassificationStrategy, S2PlasticForecastingStrategy),
        ("s3_hybrid", S3HybridClassificationStrategy, S3HybridForecastingStrategy),
        ("s4_feedback", S4BClassificationStrategy, S4AForecastingStrategy),
    ):
        cfg = BioCRRLConfig.from_flat_params(strategy=name)
        cls_s = ClassificationStrategyFactory.create(cfg)
        fc_s = ForecastingStrategyFactory.create(cfg)
        assert isinstance(cls_s, cls_type)
        assert isinstance(cls_s, ClassificationStrategy)
        assert isinstance(fc_s, fc_type)
        assert isinstance(fc_s, ForecastingStrategy)


@pytest.mark.parametrize("backend_name", ["pytorch", "tensorflow"])
@pytest.mark.parametrize("sign_mode", ["exc_only", "inh_only"])
@pytest.mark.parametrize("activation", ["tanh", "rate"])
def test_gradient_aligned_sign_and_dale_bounds(backend_name: str, sign_mode: str, activation: str) -> None:
    """Positive reward moves W gradient-aligned without sigma_u inversion and obeys [0, 3|W0|]."""
    circuit = _make_synthetic_circuit(n_neurons=24, sign_mode=sign_mode, seed=7)
    seeds = SeedRegistry(7)
    backend = BackendFactory.create(backend_name, device="cpu")
    encoder = InputEncoder.build(circuit, 2, InputConfig(mode="C", gamma_in=0.2), seeds)
    stepper = ReservoirStepper(circuit, encoder, backend, ReservoirConfig(alpha=0.5, activation=activation, sigma_noise=0.0), seeds)
    pmap, eff_set, _ = resolve_plastic_edge_map(circuit, "kc_mbon")
    cow = CopyOnWriteSynapses(circuit, backend, stepper.w_conn_view, pmap, eff_set, seed=7)
    engine = ThreeFactorPlasticityEngine(circuit, backend, cow, PlasticityConfig(eta=0.2, beta_homeo=1e-3, kappa_max=3.0, tau_e=5.0))

    state = stepper.init_state(1, n_plastic_edges=cow.n_plastic_edges)
    u = np.array([[1.0], [-0.5]], dtype=np.float32)
    for _ in range(6):
        stepper.step_frame(state, u, k_sub=1, sigma_noise=0.0, w_sparse_override=cow.sparse_view())
        engine.accumulate_eligibility(state, tau_e=5.0, continuous_baseline=True)

    elig_1d = backend.to_numpy(state.eligibility)[:, 0]
    w_before = cow.plastic_values_numpy()
    engine.step_synapses(elig_1d, delta=1.5, online=False)
    w_after = cow.plastic_values_numpy()

    # Gradient-aligned sign check: positive delta * elig > 0 increases signed weight (no sigma_u flip)
    pos_e = elig_1d > 1e-4
    assert np.any(pos_e)
    assert np.mean(w_after[pos_e] - w_before[pos_e]) > 0.0

    # Strict Dale bounds: 0 <= sigma_u * W <= 3 * |W_init|
    signs = cow.dale_sign_pre_np
    w_abs_init = np.abs(cow.w_init_plastic_np)
    assert np.all(signs * w_after >= -1e-7)
    assert np.all(signs * w_after <= 3.0 * w_abs_init + 1e-6)


def test_pytorch_tensorflow_cow_plasticity_parity() -> None:
    """Identical CoW + ThreeFactorPlasticityEngine steps match within < 1e-5 across backends."""
    circuit = _make_synthetic_circuit(n_neurons=24, sign_mode="mixed", seed=19)
    outputs: dict[str, np.ndarray] = {}
    for b_name in ("pytorch", "tensorflow"):
        seeds = SeedRegistry(19)
        backend = BackendFactory.create(b_name, device="cpu")
        encoder = InputEncoder.build(circuit, 2, InputConfig(mode="C", gamma_in=0.25), seeds)
        stepper = ReservoirStepper(circuit, encoder, backend, ReservoirConfig(alpha=0.3, activation="tanh", sigma_noise=0.0), seeds)
        pmap, eff_set, _ = resolve_plastic_edge_map(circuit, "kc_mbon")
        cow = CopyOnWriteSynapses(circuit, backend, stepper.w_conn_view, pmap, eff_set, seed=19)
        engine = ThreeFactorPlasticityEngine(
            circuit, backend, cow, PlasticityConfig(eta=0.1, beta_homeo=1e-2, kappa_max=3.0, tau_e=6.0, dan_routing="compartment")
        )
        for ep in range(3):
            st = stepper.init_state(1, n_plastic_edges=cow.n_plastic_edges)
            for t in range(8):
                u_t = np.array([[np.sin(0.3 * (t + ep))], [np.cos(0.2 * t)]], dtype=np.float32)
                stepper.step_frame(st, u_t, k_sub=1, sigma_noise=0.0, w_sparse_override=cow.sparse_view())
                engine.accumulate_eligibility(st, tau_e=6.0, continuous_baseline=False)
            x_col = backend.to_numpy(st.x)[:, 0]
            delta = float(engine.compute_dopamine_surprise(1.0 + 0.5 * ep)[0])
            engine.step_synapses(backend.to_numpy(st.eligibility)[:, 0], delta, online=False, x_nb_col=x_col)
            engine.update_episodic_baseline(x_col)
        outputs[b_name] = cow.plastic_values_numpy()

    max_diff = float(np.max(np.abs(outputs["pytorch"] - outputs["tensorflow"])))
    assert max_diff < 1e-5, f"PyTorch vs TF plasticity parity diff={max_diff}"


def test_persistent_learner_state_and_reward_permute_control() -> None:
    """PlasticityLearnerState has no reset_sequence, persists across resets, and reward_permute logs."""
    circuit = _make_synthetic_circuit(n_neurons=24, sign_mode="mixed", seed=11)
    backend = BackendFactory.create("pytorch", device="cpu")
    seeds = SeedRegistry(11)
    encoder = InputEncoder.build(circuit, 2, InputConfig(mode="C", gamma_in=0.2), seeds)
    stepper = ReservoirStepper(circuit, encoder, backend, ReservoirConfig(alpha=0.3, sigma_noise=0.0), seeds)
    pmap, eff_set, _ = resolve_plastic_edge_map(circuit, "kc_mbon")
    cow = CopyOnWriteSynapses(circuit, backend, stepper.w_conn_view, pmap, eff_set, seed=11)
    engine = ThreeFactorPlasticityEngine(circuit, backend, cow, PlasticityConfig())

    assert not hasattr(engine.learner_state, "reset_sequence")
    st = stepper.init_state(2, n_plastic_edges=cow.n_plastic_edges)
    stepper.step_frame(st, np.ones((2, 2), dtype=np.float32), k_sub=1, sigma_noise=0.0)
    engine.accumulate_eligibility(st, continuous_baseline=True)
    engine.compute_dopamine_surprise(2.0)
    x_bar_snap = backend.to_numpy(engine.learner_state.x_bar_post).copy()
    r_bar_snap, s_r_snap = engine.learner_state.r_bar, engine.learner_state.s_r

    st.reset_sequence(None)
    assert np.allclose(backend.to_numpy(st.x), 0.0)
    assert np.allclose(backend.to_numpy(engine.learner_state.x_bar_post), x_bar_snap)
    assert engine.learner_state.r_bar == r_bar_snap
    assert engine.learner_state.s_r == s_r_snap

    X, y = _make_classification_data(seed=11, n_per_cls=6, t_len=16)
    cfg = BioCRRLConfig.from_flat_params(
        strategy="s2_plasticity", backend="pytorch", max_epochs=2, permutation_control="reward_permute", d_proj=16, seed=11
    )
    plan = ExecutionPlan(backend="pytorch", device="cpu", batch_size=8, k_sub=1, host_feature_dtype="float32", pooling_mode="projected_multiscale")
    strat = S2PlasticClassificationStrategy(cfg).fit(circuit, X, y, plan)
    assert strat.get_diagnostics()["oracle_audit"]["permutation_mode"] == "reward_permute"
    assert strat.predict_proba(X).shape == (len(y), 3)


def test_non_destructive_forgetting_probe_protocol_b() -> None:
    """ForgettingProbeObserver records finite metrics and leaves live states bitwise identical."""
    circuit = _make_synthetic_circuit(n_neurons=24, sign_mode="mixed", seed=23)
    y_stream = _make_forecast_series(t_len=60, d_ch=2)
    u_ref = _make_forecast_series(t_len=36, d_ch=2)

    cfg = BioCRRLConfig.from_flat_params(
        strategy="s2_plasticity", backend="pytorch", task_type="forecasting", protocol="B", d_proj=16, seed=23
    )
    plan = ExecutionPlan(backend="pytorch", device="cpu", batch_size=8, k_sub=1, host_feature_dtype="float32", pooling_mode="projected_multiscale")
    strat = S2PlasticForecastingStrategy(cfg)

    seeds = SeedRegistry(23)
    backend = BackendFactory.create("pytorch", device="cpu")
    encoder = InputEncoder.build(circuit, 2, cfg.input, seeds)
    stepper = ReservoirStepper(circuit, encoder, backend, cfg.reservoir, seeds)
    projector = ProjectionFactory.create(circuit.n_neurons, d_proj=16, k_proj=4, plastic_set="kc_mbon", target_indices=circuit.kc_mbon_map.unique_post_neurons, seed=seeds.int_seed("phi"))

    probe = ForgettingProbeObserver(
        u_ref, stepper, projector, probe_every=20, washout_steps=5, fit_end_step=20,
        live_predict_fn=lambda z: np.asarray(strat.rls_.predict_raw(z), dtype=np.float64),  # type: ignore[union-attr]
    )
    strat.fit(circuit, y_stream, None, plan, observers=(probe,))
    assert len(probe.history) >= 2
    for rec in probe.history:
        assert np.isfinite(rec["r_mse_rep"]) and np.isfinite(rec["r_mse_frozen"]) and np.isfinite(rec["r_mse_coupled"])

    assert strat._last_state is not None and strat.plasticity_engine_ is not None and strat.rls_ is not None and strat.cow_synapses_ is not None
    x_before = backend.to_numpy(strat._last_state.x).copy()
    elig_before = backend.to_numpy(strat._last_state.eligibility).copy()
    xbar_before = backend.to_numpy(strat.plasticity_engine_.learner_state.x_bar_post).copy()
    rbar_before, sr_before, nup_before = strat.plasticity_engine_.learner_state.r_bar, strat.plasticity_engine_.learner_state.s_r, strat.plasticity_engine_.learner_state.n_updates
    r_prec_before = strat.rls_.state.R_prec.numpy().copy()
    theta_before = strat.rls_.state.theta.numpy().copy()
    rls_steps_before = strat.rls_.state.n_steps
    w_cow_before = strat.cow_synapses_.plastic_values_numpy().copy()

    probe.evaluate_snapshot(999, cow_synapses=strat.cow_synapses_)

    assert np.array_equal(backend.to_numpy(strat._last_state.x), x_before)
    assert np.array_equal(backend.to_numpy(strat._last_state.eligibility), elig_before)
    assert np.array_equal(backend.to_numpy(strat.plasticity_engine_.learner_state.x_bar_post), xbar_before)
    assert strat.plasticity_engine_.learner_state.r_bar == rbar_before
    assert strat.plasticity_engine_.learner_state.s_r == sr_before
    assert strat.plasticity_engine_.learner_state.n_updates == nup_before
    assert np.array_equal(strat.rls_.state.R_prec.numpy(), r_prec_before)
    assert np.array_equal(strat.rls_.state.theta.numpy(), theta_before)
    assert strat.rls_.state.n_steps == rls_steps_before
    assert np.array_equal(strat.cow_synapses_.plastic_values_numpy(), w_cow_before)


@pytest.mark.parametrize("backend_name", ["pytorch", "tensorflow"])
def test_s3_rollout_synchronised_coadaptation(backend_name: str) -> None:
    """S3 holds W_conn constant inside rollout, syncs at boundary, and logs finite KL shifts."""
    circuit = _make_synthetic_circuit(n_neurons=24, sign_mode="mixed", seed=31)
    X, y = _make_classification_data(seed=31, n_per_cls=6, t_len=14)
    seeds = SeedRegistry(31)
    backend = BackendFactory.create(backend_name, device="cpu")
    encoder = InputEncoder.build(circuit, 2, InputConfig(mode="C"), seeds)
    stepper = ReservoirStepper(circuit, encoder, backend, ReservoirConfig(sigma_noise=0.0), seeds)
    pmap, eff_set, _ = resolve_plastic_edge_map(circuit, "kc_mbon")
    cow = CopyOnWriteSynapses(circuit, backend, stepper.w_conn_view, pmap, eff_set, seed=31)
    engine = ThreeFactorPlasticityEngine(circuit, backend, cow, PlasticityConfig(eta=0.1))
    projector = ProjectionFactory.create(circuit.n_neurons, d_proj=16, k_proj=4, plastic_set="kc_mbon", target_indices=pmap.unique_post_neurons, seed=31)

    seqs = [X[i] for i in range(len(y))]
    washouts = np.full(len(seqs), 2, dtype=np.int32)
    oracle = CleanRewardOracle(y_labels=y, n_classes=3, t_eff=np.full(len(seqs), 12))
    env = LiveStoppingBatchEnv(seqs, washouts, stepper, projector, cow, engine, oracle, n_classes=3, n_envs=4, seed=31)
    env.reset()
    w0 = cow.plastic_values_numpy().copy()
    for step_k in range(12):
        # Commit all slots on step 0, then wait/commit again -> W_conn must remain unchanged until sync
        acts = np.array([0, 1, 2, 0] if step_k % 2 == 0 else [3, 3, 3, 3], dtype=np.int64)
        _, mask, _, _, _ = env.step(acts)
        # Ensure masked wait is never requested if terminal
        assert np.all(np.any(mask, axis=1))
        assert np.array_equal(cow.plastic_values_numpy(), w0)
    sync_diag = env.apply_rollout_plasticity_sync()
    assert sync_diag["synced_episodes"] >= 4.0
    assert engine.learner_state.n_updates == 1

    cfg = BioCRRLConfig.from_flat_params(
        strategy="s3_hybrid", backend=backend_name, d_proj=16, hidden_dim=32, n_envs=4, rollout_steps=16, n_epochs=2, max_steps=64, seed=31
    )
    plan = ExecutionPlan(backend=backend_name, device="cpu", batch_size=8, k_sub=1, host_feature_dtype="float32", pooling_mode="projected_multiscale")
    strat = S3HybridClassificationStrategy(cfg).fit(circuit, X, y, plan)
    diag = strat.get_diagnostics()
    assert diag["plastic_updates"] >= 1
    assert len(diag["policy_kl_shifts"]) >= 1 and all(np.isfinite(k) for k in diag["policy_kl_shifts"])
    y_pred, tau = strat.predict_early(X[:4])
    assert y_pred.shape == (4,) and tau.shape == (4,)
    assert strat.predict_proba(X[:4]).shape == (4, 3)


@pytest.mark.parametrize("backend_name", ["pytorch", "tensorflow"])
def test_s4_polyak_closed_loop_strategies(backend_name: str) -> None:
    """S4B classification and S4A direct/recursive forecasting work on PyTorch & TensorFlow."""
    circuit = _make_synthetic_circuit(n_neurons=24, sign_mode="mixed", seed=41)
    X, y = _make_classification_data(seed=41, n_per_cls=6, t_len=14)
    plan = ExecutionPlan(backend=backend_name, device="cpu", batch_size=8, k_sub=1, host_feature_dtype="float32", pooling_mode="projected_multiscale")

    cfg_cls = BioCRRLConfig.from_flat_params(strategy="s4_feedback", backend=backend_name, d_proj=16, k_refine=2, seed=41)
    s4b = S4BClassificationStrategy(cfg_cls).fit(circuit, X, y, plan)
    assert s4b.predict(X[:5]).shape == (5,)
    probs = s4b.predict_proba(X[:5])
    assert probs.shape == (5, 3) and np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert "probe_w" in s4b.export_state()

    y_fc = _make_forecast_series(t_len=64, d_ch=2)
    for fmode in ("direct", "recursive"):
        cfg_fc = BioCRRLConfig.from_flat_params(
            strategy="s4_feedback", backend=backend_name, task_type="forecasting", forecast_mode=fmode, horizon=4, d_proj=16, k_refine=2, seed=41
        )
        s4a = S4AForecastingStrategy(cfg_fc).fit(circuit, y_fc[:, :52], None, plan)
        preds = s4a.predict([1, 2, 3, 4])
        assert preds.shape == (2, 4) and np.all(np.isfinite(preds))
        res_ad = s4a.predict_adaptive(y_fc[:, 52:])
        assert res_ad["predictions"].shape == (2, 12) and np.all(np.isfinite(res_ad["predictions"]))


def _make_engine() -> ThreeFactorPlasticityEngine:
    circuit, seeds = _make_synthetic_circuit(), SeedRegistry(1)
    backend = BackendFactory.create("pytorch", device="cpu")
    stepper = ReservoirStepper(circuit, InputEncoder.build(circuit, 2, InputConfig(), seeds), backend, ReservoirConfig(), seeds)
    pmap, eff_set, _ = resolve_plastic_edge_map(circuit, "kc_mbon")
    return ThreeFactorPlasticityEngine(circuit, backend, CopyOnWriteSynapses(circuit, backend, stepper.w_conn_view, pmap, eff_set), PlasticityConfig())


def test_forecast_reward_normalises_by_target_variance() -> None:
    """Perfect forecasts keep sigma^2 at the target variance and earn 1.0."""
    engine = _make_engine()
    stream = np.random.default_rng(0).standard_normal((2, 3000))
    sigma_sq = []
    for t in range(stream.shape[1]):
        assert engine.compute_forecast_reward(stream[:, t], stream[:, t]) == 1.0
        sigma_sq.append(engine.learner_state.sigma_target_sq)
    assert float(np.mean(sigma_sq[500:])) == pytest.approx(1.0, abs=0.1)
    assert min(sigma_sq) > 0.5


def test_forecast_reward_ranks_forecasts_by_error() -> None:
    """Smaller errors must earn more in the long run, whatever the error scale."""
    stream, noise = np.random.default_rng(0).standard_normal((2, 2, 2000))
    mean_rewards = []
    for scale in (0.01, 0.3, 0.6, 1.0):
        engine = _make_engine()
        rewards = [engine.compute_forecast_reward(stream[:, t], stream[:, t] + scale * noise[:, t]) for t in range(2000)]
        mean_rewards.append(float(np.mean(rewards[1000:])))
    np.testing.assert_allclose(mean_rewards, [1.0, 0.91, 0.64, 0.0], atol=0.1)


def _fit_forecaster(strategy: str, control: str = "none", protocol: str = "A", t_len: int = 120) -> BioCRRLForecaster:
    y = _make_forecast_series(t_len=t_len, d_ch=2) + 0.1 * np.random.default_rng(4).standard_normal((2, t_len))
    return BioCRRLForecaster(
        strategy=strategy, permutation_control=control, protocol=protocol, forecast_mode="adaptive", device="cpu", batch_size=16,
        d_proj=16, hidden_dim=16, n_envs=4, rollout_steps=16, max_steps=64, smdp_horizons=(1, 2, 4), seed=3,
    ).fit(y, circuit=_make_synthetic_circuit())


@pytest.mark.parametrize(("strategy", "protocol"), [("s1_active_rl", "A"), ("s2_plasticity", "A"), ("s2_plasticity", "B"), ("s3_hybrid", "A")])
def test_forecasting_honours_permutation_control(strategy: str, protocol: str) -> None:
    """S1-S3 forecasting score through the configured oracle and reject the undefined label control."""
    n_online = 0 if strategy == "s1_active_rl" else 120 - 12 - 1  # every step after washout + first state
    for control in ("none", "reward_permute"):
        audit = _fit_forecaster(strategy, control, protocol).diagnostics_["oracle_audit"]
        assert audit["permutation_mode"] == control
        assert audit["online_queries"] == n_online
        assert (audit["smdp_queries"] > 0) == (strategy != "s2_plasticity")
    with pytest.raises(ValueError, match="undefined for forecasting"):
        _fit_forecaster(strategy, "label_permute", protocol)


def test_target_statistics_survive_save_and_load() -> None:
    """The target mean is persisted, and archives written before it existed still load."""
    fc = _fit_forecaster("s2_plasticity", protocol="B")
    state = fc.strategy_.plasticity_engine_.learner_state
    stream = _make_forecast_series(t_len=20, d_ch=2)
    path = Path(__file__).resolve().parent.parent / ".tmp" / f"test_target_stats_{uuid.uuid4().hex[:10]}.biocrrl"
    old_path = path.with_suffix(".old.biocrrl")
    try:
        fc.save(path)
        loaded = BioCRRLForecaster.load(path, circuit=fc.circuit_)
        restored = loaded.strategy_.plasticity_engine_.learner_state
        assert np.any(state.u_mean_target != 0.0)
        np.testing.assert_array_equal(restored.u_mean_target, state.u_mean_target)
        assert restored.sigma_target_sq == state.sigma_target_sq
        np.testing.assert_array_equal(loaded.predict_adaptive(stream)["predictions"], fc.predict_adaptive(stream)["predictions"])

        with zipfile.ZipFile(path) as zf:
            meta, tensors = zf.read("metadata.json"), st_load(zf.read("weights.safetensors"))
        del tensors["__infer_plasticity_u_mean_target"]
        with zipfile.ZipFile(old_path, "w") as zf:
            zf.writestr("metadata.json", meta)
            zf.writestr("weights.safetensors", st_save(tensors))
        old = BioCRRLForecaster.load(old_path, circuit=fc.circuit_)
        assert old.strategy_.plasticity_engine_.learner_state.u_mean_target is None
        assert np.isfinite(old.predict_adaptive(stream)["predictions"]).all()
    finally:
        path.unlink(missing_ok=True)
        old_path.unlink(missing_ok=True)
