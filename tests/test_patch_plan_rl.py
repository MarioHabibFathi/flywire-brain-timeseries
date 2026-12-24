"""Regression tests for patch-plan items B2 and B3."""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from biocrrl import rl
from biocrrl.backends import BackendFactory
from biocrrl.core.config import BioCRRLConfig, InputConfig, PlasticityConfig, ReservoirConfig
from biocrrl.core.seeds import SeedRegistry
from biocrrl.estimators import BioCRRLClassifier, BioCRRLForecaster
from biocrrl.readouts import ProjectionFactory
from biocrrl.reservoir import (
    CopyOnWriteSynapses,
    InputEncoder,
    ReservoirStepper,
    ThreeFactorPlasticityEngine,
    resolve_plastic_edge_map,
)
from biocrrl.strategies import s4_feedback
from tests.test_ci_golden_e2e import _make_regional_circuit
from tests.test_plasticity import _make_classification_data, _make_synthetic_circuit

FAST = {
    "device": "cpu", "d_proj": 16, "batch_size": 8, "max_epochs": 2, "n_envs": 4, "rollout_steps": 16, "max_steps": 64,
    "hidden_dim": 16,
}


@pytest.fixture
def folder() -> Iterator[Path]:
    path = Path(__file__).resolve().parent.parent / ".tmp" / f"test_plan_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _classifier(strategy: str, n_per_cls: int = 6, **params: Any) -> tuple[BioCRRLClassifier, np.ndarray, np.ndarray]:
    X, y = _make_classification_data(n_per_cls=n_per_cls, t_len=16)
    return BioCRRLClassifier(strategy=strategy, **{**FAST, **params}).fit(X, y, circuit=_make_synthetic_circuit()), X, y


# ---------------------------------------------------------------- B2: permutation control
def test_b2_single_rewards_never_come_back_to_their_own_episode() -> None:
    """Every correct commit scores 1, so a leaked own reward is visible from the very first query."""
    y = np.zeros(400, dtype=np.int64)
    y[200:] = 1
    oracle = rl.build_classification_oracle(y, 2, permutation_control="reward_permute", seed=3)
    truth = rl.build_classification_oracle(y, 2)
    order = np.random.default_rng(0).permutation(400)
    actions = np.random.default_rng(1).integers(0, 2, 400)
    true_r, got = (np.array([float(o.score_stopping([s], [a], [1.0])[0]) for s, a in zip(order, actions, strict=True)]) for o in (truth, oracle))
    assert got[0] == 0.0 and np.any(got[1:4] != true_r[1:4])
    assert abs(np.corrcoef(true_r, got)[0, 1]) < 0.15
    assert set(got[1:]) == set(true_r) and abs(got.mean() - true_r.mean()) < 0.2  # Same kind of rewards, other episodes.


def test_b2_no_fixed_points_in_batches() -> None:
    y = np.arange(12) % 3
    oracle = rl.build_classification_oracle(y, 3, t_eff=np.arange(1, 13) * 10.0, c_wait=1.0, permutation_control="reward_permute")
    truth = rl.build_classification_oracle(y, 3, t_eff=np.arange(1, 13) * 10.0, c_wait=1.0)
    ids = np.arange(12)
    expected = truth.score_stopping(ids, np.full(12, 3), np.zeros(12))  # WAIT rewards: all different.
    for _ in range(200):
        got = oracle.score_stopping(ids, np.full(12, 3), np.zeros(12))
        assert not np.any(got == expected) and np.array_equal(np.sort(got), np.sort(expected))


# ---------------------------------------------------------------- B2: S2 and S4 parity with static ridge
def test_b2_projection_gives_plastic_targets_up_to_half_the_rows() -> None:
    targets = np.arange(400, dtype=np.int32)
    assert ProjectionFactory.create(5000, 512, 4, "kc_mbon", targets, seed=1).d_plastic == 256
    assert ProjectionFactory.create(5000, 512, 4, "kc_mbon", targets[:100], seed=1).d_plastic == 100


@pytest.mark.parametrize("strategy", ["static_ridge", "s2_plasticity", "s4_feedback"])
def test_b2_non_sensory_population_leaves_injected_neurons_out(strategy: str) -> None:
    circuit = _make_synthetic_circuit(n_neurons=60)
    circuit.sensory_indices["olfactory"] = torch.arange(20)  # Smaller pools are widened to the whole circuit.
    X, y = _make_classification_data(n_per_cls=6, t_len=16)
    everyone, clf = (BioCRRLClassifier(strategy=strategy, pooling="mean", population=p, **FAST).fit(X, y, circuit=circuit)
                     for p in ("all", "non_sensory"))
    injected = set(clf.strategy_.stepper_.encoder.spec.injected_indices.tolist())
    n_neurons = clf.circuit_.n_neurons
    assert 0 < len(injected) < n_neurons
    assert everyone.strategy_.solver_.weights.shape[1] == n_neurons
    assert clf.strategy_.solver_.weights.shape[1] == n_neurons - len(injected)
    assert not injected & set(np.asarray(clf.strategy_.subset_).tolist())
    assert clf.predict_proba(X).shape == (18, 3)


@pytest.mark.parametrize("strategy", ["static_ridge", "s2_plasticity", "s4_feedback"])
def test_b2_lambda_is_cross_validated(strategy: str) -> None:
    fixed, _, _ = _classifier(strategy, lambda0=0.5)
    tuned, _, _ = _classifier(strategy, lambda0=0.5, use_cv=True)
    assert fixed.diagnostics_["chosen_lambda0"] == 0.5
    assert tuned.diagnostics_["chosen_lambda0"] in tuned.config_.readout.lambda_grid


# ---------------------------------------------------------------- B2: rewards, noise, and routing of plasticity
def test_b2_brier_reward_is_sealed_and_graded() -> None:
    oracle = rl.build_classification_oracle(np.array([0, 1]), 2)
    probs = np.array([[1.0, 0.0], [0.5, 0.5]])
    np.testing.assert_allclose(oracle.score_brier([0, 1], probs), [1.0, 0.5])
    np.testing.assert_allclose(oracle.score_brier([1], [[1.0, 0.0]]), [-1.0])
    with pytest.raises(rl.oracle.RLIntegrityError):
        oracle.score_brier([0], [[0.2, 0.3, 0.5]])


def test_b2_reward_type_changes_s2_training() -> None:
    weights = {kind: _classifier("s2_plasticity", reward_type=kind)[0].strategy_.cow_synapses_.plastic_values_numpy()
               for kind in ("prior_balanced", "brier")}
    assert np.abs(weights["brier"] - weights["prior_balanced"]).max() > 1e-6


def _s2_stream(**params: Any) -> BioCRRLForecaster:
    t = np.arange(150)
    y = np.stack([np.sin(t / 4.0), np.cos(t / 6.0)])
    return BioCRRLForecaster(strategy="s2_plasticity", protocol="B", eta_online=0.05, **{**FAST, **params}).fit(y, circuit=_make_synthetic_circuit())


def test_b2_s2_stream_uses_reservoir_noise_reproducibly() -> None:
    quiet, noisy, again = _s2_stream(sigma_noise=0.0), _s2_stream(sigma_noise=1e-2), _s2_stream(sigma_noise=1e-2)
    x = [fc.strategy_.backend_.to_numpy(fc.strategy_._last_state.x) for fc in (quiet, noisy, again)]
    assert np.abs(x[0] - x[1]).max() > 1e-4
    np.testing.assert_array_equal(x[1], x[2])


def test_b2_s2_stream_routes_dopamine_by_dan_activity(monkeypatch) -> None:
    seen = []
    original = ThreeFactorPlasticityEngine.route_compartment_modulation

    def spy(self, delta, x_nb_col=None, **kw):
        seen.append(x_nb_col is not None)
        return original(self, delta, x_nb_col, **kw)

    monkeypatch.setattr(ThreeFactorPlasticityEngine, "route_compartment_modulation", spy)
    _s2_stream(dan_routing="compartment")
    assert seen and all(seen)


def test_b2_s3_trains_on_every_series(monkeypatch) -> None:
    allowed = []
    original = rl.LiveStoppingBatchEnv.__init__

    def spy(self, *args, **kw):
        allowed.append(kw["allowed_seq_ids"])
        original(self, *args, **kw)

    monkeypatch.setattr(rl.LiveStoppingBatchEnv, "__init__", spy)
    _classifier("s3_hybrid")
    np.testing.assert_array_equal(allowed[0], np.arange(18))


def _live_env(**plasticity: Any) -> tuple[rl.LiveStoppingBatchEnv, ThreeFactorPlasticityEngine]:
    circuit, seeds = _make_synthetic_circuit(), SeedRegistry(2)
    backend = BackendFactory.create("pytorch", device="cpu")
    encoder = InputEncoder.build(circuit, 2, InputConfig(mode="C", gamma_in=1.0), seeds)
    stepper = ReservoirStepper(circuit, encoder, backend, ReservoirConfig(), seeds)
    pmap, eff_set, _ = resolve_plastic_edge_map(circuit, "kc_mbon")
    cow = CopyOnWriteSynapses(circuit, backend, stepper.w_conn_view, pmap, eff_set)
    engine = ThreeFactorPlasticityEngine(circuit, backend, cow, PlasticityConfig(eta=0.3, **plasticity))
    X, y = _make_classification_data(n_per_cls=4, t_len=14)
    projector = ProjectionFactory.create(circuit.n_neurons, d_proj=16, seed=2)
    oracle = rl.CleanRewardOracle(y_labels=y, n_classes=3, t_eff=np.full(12, 12))
    return rl.LiveStoppingBatchEnv(list(X), np.full(12, 2), stepper, projector, cow, engine, oracle, n_classes=3, n_envs=4), engine


def test_b2_baseline_exists_after_step_zero_commits() -> None:
    env, engine = _live_env()
    env.reset()
    env.step(np.array([0, 1, 2, 0]))
    assert engine.learner_state.initialised
    assert np.abs(engine.backend.to_numpy(engine.learner_state.x_bar_post)).max() > 0


def test_b2_s3_sync_respects_compartment_routing() -> None:
    """Scalar and compartment routing see the same episodes, so only routing can make the updates differ."""
    values = {}
    for routing in ("scalar", "compartment"):
        env, engine = _live_env(dan_routing=routing)
        env.reset()
        for step in range(6):
            env.step(np.array([0, 1, 2, 0] if step % 2 else [3, 3, 3, 3]))
        env.apply_rollout_plasticity_sync()
        assert engine.learner_state.n_updates == 1
        values[routing] = env.cow_synapses.plastic_values_numpy()
    assert np.abs(values["scalar"] - values["compartment"]).max() > 1e-6


# ---------------------------------------------------------------- B3: S1 probe
@pytest.mark.parametrize("backend", ["pytorch", "tensorflow"])
def test_b3_probe_reaches_the_policy_and_survives_reload(folder: Path, backend: str) -> None:
    clf, X, _ = _classifier("s1_active_rl", obs_probe_logits=True, backend=backend)
    plain, _, _ = _classifier("s1_active_rl", backend=backend)
    width = {est: est.strategy_.actor_critic_.obs_dim for est in (clf, plain)}
    assert width[clf] == width[plain] + 3
    assert clf.diagnostics_["observation_label"] == "RL + probe features"
    loaded = BioCRRLClassifier.load(clf.save(folder / "m.biocrrl"), circuit=clf.circuit_)
    np.testing.assert_allclose(loaded.predict_proba(X), clf.predict_proba(X), atol=1e-6)


def _trajectory_cache(y: np.ndarray, informative: bool, seed: int = 0) -> rl.JaggedTrajectoryCache:
    rng = np.random.default_rng(seed)
    t_eff = rng.integers(5, 15, y.size).astype(np.int32)
    offsets = np.concatenate([[0], np.cumsum(t_eff)]).astype(np.int64)
    z = rng.standard_normal((offsets[-1], 40)).astype(np.float32)
    if informative:
        z[:, 0] += 4.0 * np.repeat(y, t_eff)
    washouts = np.full(y.size, 2, dtype=np.int32)
    return rl.JaggedTrajectoryCache(z, offsets, t_eff + washouts, washouts, t_eff, 40, y.size)


def test_b3_probe_is_out_of_fold_and_calibrated() -> None:
    """On pure noise an in-sample probe looks right far too often; out-of-fold probabilities must stay at chance."""
    from biocrrl.preprocessing import resolve_inner_cv_splits
    from biocrrl.strategies.stopping_probe import fit_stopping_probe

    y = np.arange(30) % 2
    folds = resolve_inner_cv_splits(y).folds
    steps = {}
    for informative in (False, True):
        cache = _trajectory_cache(y, informative)
        truth = np.repeat(y, cache.t_eff)
        probe, with_oof = fit_stopping_probe(cache, y, 2, folds, 1e-4, 10.0)
        np.testing.assert_allclose(with_oof.probe_probs.sum(axis=1), 1.0, atol=1e-5)
        in_sample = probe.attach(cache).probe_probs
        steps[informative] = [float(np.mean(p.argmax(axis=1) == truth)) for p in (with_oof.probe_probs, in_sample)]
    assert abs(steps[False][0] - 0.5) < 0.12 and steps[False][1] > 0.58
    assert steps[True][0] > 0.9


def test_b3_label_control_also_blinds_the_probe(monkeypatch) -> None:
    from biocrrl.strategies import s1_active_rl

    seen = []
    original = s1_active_rl.fit_stopping_probe
    monkeypatch.setattr(s1_active_rl, "fit_stopping_probe", lambda cache, y, *a: seen.append(y.copy()) or original(cache, y, *a))
    _, _, y = _classifier("s1_active_rl", obs_probe_logits=True, permutation_control="label_permute")
    assert not np.array_equal(seen[0], y) and np.array_equal(np.sort(seen[0]), np.sort(y))


# ---------------------------------------------------------------- B3: S4 out-of-fold feedback
def test_b3_first_feedback_pass_is_out_of_fold(monkeypatch) -> None:
    """In the first pass every series must be driven by a probe fitted without it."""
    calls = []
    original = s4_feedback.harvest_closed_loop_classification_batch

    def spy(stepper, u, lengths, washouts, projector, w_fb, w_probe, b_probe, beta, **kw):
        calls.append((len(lengths), np.array(w_probe)))
        return original(stepper, u, lengths, washouts, projector, w_fb, w_probe, b_probe, beta, **kw)

    monkeypatch.setattr(s4_feedback, "harvest_closed_loop_classification_batch", spy)
    clf, X, _ = _classifier("s4_feedback", k_refine=2, batch_size=64)
    n_folds = len({w.tobytes() for n, w in calls if n < 18})
    assert n_folds >= 3 and sum(n for n, _ in calls[:n_folds]) == 18
    assert [n for n, _ in calls[n_folds:]] == [18, 18]  # Second refinement and the final pass use the blended probe.
    assert clf.predict(X).shape == (18,)


# ---------------------------------------------------------------- B3: S5 routing environment
def _routing_env(route_every: str, **kw: Any) -> tuple[rl.CachedRoutingBatchEnv, rl.JaggedTrajectoryCache, Any, np.ndarray]:
    y = np.arange(9) % 3
    cache = _trajectory_cache(y, False)
    lp = np.log(np.random.default_rng(1).dirichlet(np.ones(3), (cache.z_flat.shape[0], 4))).astype(np.float32)
    cache = cache.with_oof_log_probs(lp)
    options = {"c_switch": 0.3, "c_size": 0.2, "alpha_step": 0.25, **kw}
    fracs = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    env = rl.CachedRoutingBatchEnv(cache, rl.build_classification_oracle(y, 3, **options), fracs, n_envs=1, seed=5, route_every=route_every)
    return env, cache, rl.build_classification_oracle(y, 3, **options), fracs


def test_b3_dense_rewards_add_up_to_the_episode_reward() -> None:
    env, cache, reference, fracs = _routing_env("step")
    rng = np.random.default_rng(2)
    env.reset()
    for _ in range(12):
        sid, rewards, experts, done = int(env.active_seq_ids[0]), [], [], False
        while not done:
            experts.append(int(rng.integers(0, 4)))
            _, _, r, d, _ = env.step(np.array([experts[-1]]))
            rewards.append(float(r[0]))
            done = bool(d[0])
        assert len(rewards) == cache.t_eff[sid] and np.count_nonzero(rewards) == len(rewards)
        rows = np.arange(cache.offsets[sid], cache.offsets[sid + 1])
        whole = reference.score_routing([sid], [np.array(experts)], [cache.oof_log_probs[rows, experts]], [fracs[experts]])
        assert sum(rewards) == pytest.approx(float(whole[0]), abs=1e-5)


def test_b3_sequence_mode_decides_once_at_the_preview() -> None:
    env, cache, reference, fracs = _routing_env("sequence")
    obs, _ = env.reset()
    for expert in (0, 3, 2, 1, 1):
        sid = int(env.active_seq_ids[0])
        preview = max(0, int(0.25 * cache.t_eff[sid]) - 1)
        np.testing.assert_allclose(obs[0, :40], cache.z_flat[cache.offsets[sid] + preview])
        assert not obs[0, 41:].any()  # No previous expert.
        obs, _, r, done, _ = env.step(np.array([expert]))
        rows = slice(int(cache.offsets[sid]), int(cache.offsets[sid + 1]))
        n = rows.stop - rows.start
        whole = reference.score_routing([sid], [np.full(n, expert)], [cache.oof_log_probs[rows, expert]], [np.full(n, fracs[expert])])
        assert done[0] and float(r[0]) == pytest.approx(float(whole[0]), abs=1e-6)


def test_b3_greedy_preview_sees_what_training_sees() -> None:
    env, cache, _, fracs = _routing_env("sequence")
    seen = []

    def policy(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        seen.append(obs)
        return np.full(obs.shape[0], 2)

    out = rl.evaluate_routing_policy_greedy(cache, policy, fracs, route_every="sequence")
    obs, _ = env.reset()
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0][int(env.active_seq_ids[0])], obs[0])
    assert all(np.all(e == 2) for e in out["selected_experts"])


@pytest.mark.parametrize("variant", ["input", "separate"])
def test_b3_unimplemented_variants_are_refused(variant: str) -> None:
    X, y = _make_classification_data(n_per_cls=6, t_len=16)
    params = {**FAST, "strategy": "s5_routing", "routing_variant": variant}
    with pytest.raises(NotImplementedError, match=variant):
        BioCRRLClassifier(**params).fit(X, y, circuit=_make_regional_circuit(24))
    with pytest.raises(NotImplementedError, match=variant):
        BioCRRLForecaster(**params).fit(np.sin(np.arange(120) / 5), circuit=_make_regional_circuit(24))


def test_b3_s5_learns_to_route_per_sequence() -> None:
    X, y = _make_classification_data(n_per_cls=8, t_len=20)
    clf = BioCRRLClassifier(strategy="s5_routing", route_every="sequence", **{**FAST, "max_steps": 512}).fit(X, y, circuit=_make_regional_circuit(24))
    assert clf.diagnostics_["mean_switch_rate"] == 0.0 and clf.predict(X).shape == (24,)


def test_defaults_are_unchanged_for_config() -> None:
    cfg = BioCRRLConfig()
    assert cfg.plasticity.reward_type == "prior_balanced" and cfg.ppo.obs_probe_logits is False
