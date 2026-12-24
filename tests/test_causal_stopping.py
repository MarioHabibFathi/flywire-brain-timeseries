"""Early stopping (S1, S3) must not depend on values that arrive after the decision (bug N1)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import biocrrl.preprocessing as prep
from biocrrl import rl
from biocrrl.backends import BackendFactory
from biocrrl.core import InputConfig, PlasticityConfig, ReservoirConfig, SeedRegistry
from biocrrl.estimators import BioCRRLClassifier
from biocrrl.readouts import ProjectionFactory
from biocrrl.reservoir import (
    CopyOnWriteSynapses,
    InputEncoder,
    ReservoirStepper,
    ThreeFactorPlasticityEngine,
    resolve_plastic_edge_map,
)
from tests.test_plasticity import _make_synthetic_circuit

T_LEN, N_CASES = 40, 24


def _make_data() -> tuple[np.ndarray, np.ndarray]:
    """Noisy two-channel series with gaps; the classes differ from the start."""
    rng = np.random.default_rng(8)
    y = np.arange(N_CASES) % 2
    X = rng.normal(size=(N_CASES, 2, T_LEN)) + np.where(y == 0, 0.5, -0.5)[:, None, None] * np.sin(np.arange(T_LEN) / 3.0)
    X[rng.random(X.shape) < 0.1] = np.nan
    return X, y


def _predict_with_trace(clf: BioCRRLClassifier, X: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run predict_early and record the encoded inputs and the policy's trajectory cache."""
    trace: dict[str, Any] = {}
    real_batches, real_evaluate = prep.iter_padded_batches, rl.evaluate_stopping_policy_greedy

    def spy_batches(items: Any, **kwargs: Any) -> Any:
        trace["inputs"] = [np.array(a) for a in items]
        return real_batches(items, **kwargs)

    def spy_evaluate(cache: Any, *args: Any, **kwargs: Any) -> Any:
        trace["cache"] = cache
        return real_evaluate(cache, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(prep, "iter_padded_batches", spy_batches)
        m.setattr(rl, "evaluate_stopping_policy_greedy", spy_evaluate)
        trace["pred"], trace["earliness"] = clf.predict_early(X)
    trace["proba"] = clf.predict_proba(X)
    return trace


@pytest.mark.parametrize("append_mask", [False, True])
@pytest.mark.parametrize("strategy", ["s1_active_rl", "s3_hybrid"])
def test_changing_the_future_changes_nothing_already_decided(strategy: str, append_mask: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = _make_data()
    clf = BioCRRLClassifier(
        strategy=strategy, device="cpu", batch_size=8, d_proj=16, hidden_dim=16, n_envs=8, rollout_steps=16, max_steps=256,
        append_observed_mask=append_mask, seed=5,
    ).fit(X, y, circuit=_make_synthetic_circuit())
    before = _predict_with_trace(clf, X, monkeypatch)
    washout, n_checked = int(prep.compute_safe_washout(T_LEN)), 0
    rng = np.random.default_rng(1)

    for t in (washout, washout + 1, 12, 25, T_LEN - 2):
        X_future = X.copy()
        X_future[..., t + 1 :] = rng.choice([np.nan, 40.0, -3.0, 1e5], size=X_future[..., t + 1 :].shape)
        after = _predict_with_trace(clf, X_future, monkeypatch)
        n_obs = t - washout + 1  # the policy's first observation follows frame `washout`
        for i in range(N_CASES):
            np.testing.assert_array_equal(after["inputs"][i][:, : t + 1], before["inputs"][i][:, : t + 1])
            np.testing.assert_array_equal(after["cache"].get_sequence_z(i)[:n_obs], before["cache"].get_sequence_z(i)[:n_obs])
        stopped = np.rint(before["earliness"] * T_LEN) <= t + 1
        n_checked += int(stopped.sum())
        for key in ("pred", "earliness", "proba"):
            np.testing.assert_array_equal(after[key][stopped], before[key][stopped])
    assert n_checked > 0


def test_live_env_first_observation_has_read_exactly_the_washout_frame() -> None:
    """S3's training env first acts after frame `washout`, so statistics over [0, washout] are causal there."""
    circuit, seeds, washout = _make_synthetic_circuit(), SeedRegistry(2), int(prep.compute_safe_washout(T_LEN))
    backend = BackendFactory.create("pytorch", device="cpu")
    stepper = ReservoirStepper(circuit, InputEncoder.build(circuit, 2, InputConfig(), seeds), backend, ReservoirConfig(), seeds)
    pmap, eff_set, _ = resolve_plastic_edge_map(circuit, "kc_mbon")
    cow = CopyOnWriteSynapses(circuit, backend, stepper.w_conn_view, pmap, eff_set)
    engine = ThreeFactorPlasticityEngine(circuit, backend, cow, PlasticityConfig())
    projector = ProjectionFactory.create(circuit.n_neurons, d_proj=16, k_proj=4, seed=2)
    oracle = rl.CleanRewardOracle(y_labels=np.array([0, 1]), n_classes=2)

    def first_obs(changed_frame: int | None) -> np.ndarray:
        item = np.random.default_rng(0).normal(size=(2, T_LEN)).astype(np.float32)
        if changed_frame is not None:
            item[:, changed_frame] += 5.0
        env = rl.LiveStoppingBatchEnv([item, item], np.full(2, washout), stepper, projector, cow, engine, oracle, n_classes=2, n_envs=2)
        return env.reset()[0]

    np.testing.assert_array_equal(first_obs(washout + 1), first_obs(None))
    assert not np.array_equal(first_obs(washout), first_obs(None))
