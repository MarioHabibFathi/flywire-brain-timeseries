"""Step 8 Verification Gate: RL Integrity, Dual-Backend PPO, and S1 Active RL."""

from __future__ import annotations

import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

from biocrrl.connectome import ConnectomeCache
from biocrrl.core import (
    BioCRRLConfig,
    ClassificationStrategy,
    ForecastingStrategy,
    HardwareFallbackChain,
    RLIntegrityError,
    assert_frozen_substrate,
)
from biocrrl.data import generate_mackey_glass
from biocrrl.rl import (
    ActionMaskedPPO,
    CleanRewardOracle,
    DualBackendActorCritic,
    JaggedTrajectoryCache,
    SingleStreamStoppingGymEnv,
    build_reward_oracle,
)
from biocrrl.strategies import (
    ClassificationStrategyFactory,
    ForecastingStrategyFactory,
    S1SMDPForecastingStrategy,
    S1StoppingClassificationStrategy,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def d_tmp_dir() -> Path:
    base = REPO_ROOT / ".tmp" / f"test_step8_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _make_early_separable_3class(
    seed: int = 42, n_train_per_cls: int = 20, n_test_per_cls: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, 36, dtype=np.float32)
    patterns = (
        (1.5, 0.0, 1.0),
        (-1.5, 0.0, 2.8),
        (0.0, 1.8, 4.5),
    )

    def _sample(n_per_cls: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        env = np.concatenate([np.ones(18, dtype=np.float32), np.zeros(18, dtype=np.float32)])
        for cls, (dc0, dc1, freq) in enumerate(patterns):
            for _ in range(n_per_cls):
                phase = float(rng.uniform(-0.15, 0.15))
                ch0 = dc0 * env + 0.5 * np.sin(freq * t + phase) + 0.05 * rng.standard_normal(t.size)
                ch1 = dc1 * env + 0.5 * np.cos(freq * t + phase) + 0.05 * rng.standard_normal(t.size)
                xs.append(np.stack([ch0, ch1], axis=0).astype(np.float32))
                ys.append(cls)
        return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64)

    return (*_sample(n_train_per_cls), *_sample(n_test_per_cls))


def test_lazy_imports_and_strategy_factory() -> None:
    """Importing biocrrl.rl and biocrrl.strategies leaves TensorFlow unloaded."""
    code = (
        "import sys\n"
        "import biocrrl.rl\n"
        "import biocrrl.strategies\n"
        "assert 'tensorflow' not in sys.modules\n"
        "assert 'keras' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    cfg = BioCRRLConfig.from_flat_params(strategy="s1_active_rl")
    cls_s = ClassificationStrategyFactory.create(cfg)
    fc_s = ForecastingStrategyFactory.create(cfg)
    assert isinstance(cls_s, S1StoppingClassificationStrategy)
    assert isinstance(cls_s, ClassificationStrategy)
    assert isinstance(fc_s, S1SMDPForecastingStrategy)
    assert isinstance(fc_s, ForecastingStrategy)


def test_prior_balanced_zero_mean_guess_reward() -> None:
    """Test 1: 10:1 imbalanced priors (C=2) and C=5 give exact 0.0 blind-guess return and +1.0 oracle."""
    y2 = np.concatenate([np.zeros(900, dtype=np.int64), np.ones(100, dtype=np.int64)])
    oracle2 = CleanRewardOracle(y_labels=y2, n_classes=2, t_eff=np.full(1000, 10))
    assert not hasattr(oracle2, "y_labels")
    seq_ids = np.arange(1000, dtype=np.int64)
    tau = np.zeros(1000, dtype=np.float32)

    r_maj = oracle2.score_stopping(seq_ids, np.zeros(1000, dtype=np.int64), tau)
    r_min = oracle2.score_stopping(seq_ids, np.ones(1000, dtype=np.int64), tau)
    r_uni = 0.5 * (r_maj + r_min)
    r_opt = oracle2.score_stopping(seq_ids, y2, tau)
    assert abs(float(np.mean(r_maj))) < 1e-6
    assert abs(float(np.mean(r_min))) < 1e-6
    assert abs(float(np.mean(r_uni))) < 1e-6
    assert abs(float(np.mean(r_opt)) - 1.0) < 1e-6

    y5 = np.repeat(np.arange(5, dtype=np.int64), [600, 150, 100, 100, 50])
    oracle5 = CleanRewardOracle(y_labels=y5, n_classes=5, t_eff=np.full(1000, 10))
    for c in range(5):
        r_blind = oracle5.score_stopping(seq_ids, np.full(1000, c, dtype=np.int64), tau)
        assert abs(float(np.mean(r_blind))) < 1e-6
    assert abs(float(np.mean(oracle5.score_stopping(seq_ids, y5, tau))) - 1.0) < 1e-6


def test_online_forecast_oracle_scoring_and_permutation() -> None:
    """Online rewards use target variance; reward_permute only ever replays earlier rewards."""
    targets = np.random.default_rng(0).standard_normal((2, 600))
    preds = targets + np.random.default_rng(1).standard_normal((2, 600)) * 0.5
    clean = build_reward_oracle(forecast_targets_dt=targets, r_max=3.0)
    permuted = build_reward_oracle(forecast_targets_dt=targets, r_max=3.0, permutation_control="reward_permute", seed=5)

    true_r = [clean.score_online_forecast(t, preds[:, t], 1.0) for t in range(600)]
    perm_r = [permuted.score_online_forecast(t, preds[:, t], 1.0) for t in range(600)]
    assert true_r[7] == pytest.approx(1.0 - np.sum((targets[:, 7] - preds[:, 7]) ** 2) / 2.0, abs=1e-6)
    assert clean.score_online_forecast(0, targets[:, 0] + 100.0, 1.0) == -3.0
    assert len(set(true_r)) == 600
    assert perm_r[0] == 0.0
    assert all(perm_r[t] in true_r[:t] for t in range(1, 600))
    assert abs(float(np.corrcoef(true_r, perm_r)[0, 1])) < 0.12

    assert clean.audit_log["online_queries"] == 601 and clean.audit_log["permutation_mode"] == "none"
    assert permuted.audit_log["online_queries"] == 600 and permuted.audit_log["permutation_mode"] == "reward_permute"
    with pytest.raises(RLIntegrityError):
        clean.score_online_forecast(600, preds[:, 0], 1.0)
    with pytest.raises(RLIntegrityError):
        clean.score_online_forecast(0, preds[:1, 0], 1.0)
    with pytest.raises(ValueError, match="undefined for forecasting"):
        build_reward_oracle(forecast_targets_dt=targets, permutation_control="label_permute")


@pytest.mark.parametrize("backend", ["pytorch", "tensorflow"])
def test_terminal_wait_masking_and_commit_gradients(backend: str) -> None:
    """Test 2: Pre-sample WAIT masking at t=T_i prevents WAIT, keeps entropy NaN-free, updates COMMIT."""
    obs_dim, n_classes = 12, 3
    n_actions = n_classes + 1
    ac = DualBackendActorCritic(obs_dim, n_actions, hidden_dim=32, backend=backend, device="cpu", seed=42)  # type: ignore[arg-type]
    rng = np.random.default_rng(7)
    obs = rng.standard_normal((1000, obs_dim)).astype(np.float32)
    mask = np.ones((1000, n_actions), dtype=bool)
    mask[:, n_classes] = False  # t = T_i terminal step: WAIT masked

    actions, log_probs, values = ac.act_batch(obs, mask, rng, greedy=False)
    assert not np.any(actions == n_classes)
    assert np.all(np.isfinite(log_probs)) and np.all(np.isfinite(values))

    if backend == "pytorch":
        import torch

        logits_t, _ = ac.model(torch.as_tensor(obs[:16]))
        lp_t, ent_t = ac.model.masked_log_probs_and_entropy(logits_t, torch.as_tensor(mask[:16]))
        assert torch.all(torch.isfinite(lp_t)) and not torch.any(torch.isnan(ent_t))
    else:
        import tensorflow as tf

        logits_tf, _ = ac.model(tf.convert_to_tensor(obs[:16]))
        lp_tf, ent_tf = ac.model.masked_log_probs_and_entropy(logits_tf, tf.convert_to_tensor(mask[:16]))
        assert np.all(np.isfinite(lp_tf.numpy())) and not np.any(np.isnan(ent_tf.numpy()))

    w_before = ac.export_weights_numpy()
    cfg_ppo = BioCRRLConfig.from_flat_params(n_epochs=2, minibatch_size=64, lr=1e-2).ppo
    ppo = ActionMaskedPPO(ac, cfg_ppo, backend=backend, seed=42)  # type: ignore[arg-type]
    adv = rng.standard_normal(1000).astype(np.float32)
    ret = values + adv
    metrics = ppo.update_from_rollout(obs, mask, actions, log_probs, adv, ret)
    assert all(np.isfinite(v) for v in metrics.values())
    w_after = ac.export_weights_numpy()
    commit_delta = float(np.max(np.abs(w_after["policy_w"][:n_classes] - w_before["policy_w"][:n_classes])))
    assert commit_delta > 1e-6, f"COMMIT head did not receive gradients on {backend}"


def test_cross_backend_actor_critic_weight_parity() -> None:
    """Test 3: Export PyTorch actor-critic weights -> load into TensorFlow -> parity < 1e-5."""
    obs = np.random.default_rng(11).standard_normal((16, 24)).astype(np.float32)
    mask = np.ones((16, 5), dtype=bool)
    mask[:, 4] = False

    ac_pt = DualBackendActorCritic(24, 5, hidden_dim=64, backend="pytorch", device="cpu", seed=123)
    ac_tf = DualBackendActorCritic(24, 5, hidden_dim=64, backend="tensorflow", device="cpu", seed=999)
    ac_tf.load_weights_numpy(ac_pt.export_weights_numpy())

    p_diff = float(np.max(np.abs(ac_pt.action_probs(obs, mask) - ac_tf.action_probs(obs, mask))))
    v_diff = float(np.max(np.abs(ac_pt.value_batch(obs) - ac_tf.value_batch(obs))))
    assert p_diff < 1e-5, f"Action prob parity diff {p_diff}"
    assert v_diff < 1e-5, f"Value parity diff {v_diff}"


@pytest.mark.parametrize("backend", ["pytorch", "tensorflow"])
def test_s1_active_rl_integrity_and_label_permute_collapse(d_tmp_dir: Path, backend: str) -> None:
    """Test 4: S1 Active RL beats chance, freezes W_conn, and collapses under label_permute."""
    cache = ConnectomeCache(cache_dir=d_tmp_dir / "cache", max_cpu_entries=4, max_device_slots=2)
    circuit = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="NO", seed=42), run_esp=False)
    w_cpu_before = circuit.w_init_csr_cpu.values().clone().numpy()

    X_tr, y_tr, X_te, y_te = _make_early_separable_3class(seed=42, n_train_per_cls=20, n_test_per_cls=10)
    cfg = BioCRRLConfig.from_flat_params(
        backend=backend, strategy="s1_active_rl", selection="NO", seed=42, device="cpu",
        batch_size=16, k_sub=1, d_proj=64, max_steps=2048, rollout_steps=32, n_envs=16,
        n_epochs=4, minibatch_size=128, lr=2e-3, c_wait=0.05,
    )
    plan = HardwareFallbackChain().resolve(cfg, circuit=circuit, n_samples=len(y_tr), median_length=36.0, n_classes=3)
    strat = ClassificationStrategyFactory.create(cfg)
    strat.fit(circuit, X_tr, y_tr, plan)

    assert_frozen_substrate(strat.stepper_.w_conn_view)  # type: ignore[attr-defined]
    assert np.array_equal(circuit.w_init_csr_cpu.values().numpy(), w_cpu_before)

    y_pred, earliness = strat.predict_early(X_te)
    proba = strat.predict_proba(X_te)
    acc = float(np.mean(y_pred == y_te))
    assert acc >= 0.80, f"Clean S1 {backend} accuracy too low: {acc}"
    assert np.all((earliness > 0.0) & (earliness <= 1.0))
    assert proba.shape == (len(y_te), 3) and np.allclose(proba.sum(axis=-1), 1.0, atol=1e-5)

    # Negative control: label_permute must collapse to chance (~0.333). One run scores roughly 0.33 +- 0.25 because
    # whole classes flip together, so the mean needs ten seeds to sit reliably below the limit.
    perm_accs = []
    for s in range(101, 111):
        cfg_p = BioCRRLConfig.from_flat_params(
            backend=backend, strategy="s1_active_rl", selection="NO", seed=s, device="cpu",
            batch_size=16, k_sub=1, d_proj=64, max_steps=2048, rollout_steps=32, n_envs=16,
            n_epochs=4, minibatch_size=128, lr=2e-3, permutation_control="label_permute",
        )
        strat_p = ClassificationStrategyFactory.create(cfg_p)
        strat_p.fit(circuit, X_tr, y_tr, plan)
        diag_p = strat_p.get_diagnostics()
        assert diag_p["oracle_audit"]["permutation_mode"] == "label_permute"
        perm_accs.append(float(np.mean(strat_p.predict(X_te) == y_te)))

    mean_perm_acc = float(np.mean(perm_accs))
    assert mean_perm_acc <= 0.55, f"Label-permuted {backend} leaked signal: accs={perm_accs}"


def test_s1_smdp_forecasting_and_gym_wrapper(d_tmp_dir: Path) -> None:
    """Test 5: SingleStreamStoppingGymEnv Gymnasium API + S1SMDPForecastingStrategy."""
    z_flat = np.random.default_rng(5).standard_normal((12, 8)).astype(np.float32)
    jcache = JaggedTrajectoryCache(
        z_flat=z_flat, offsets=np.array([0, 4, 12], dtype=np.int64),
        lengths=np.array([6, 10], dtype=np.int32), washouts=np.array([2, 2], dtype=np.int32),
        t_eff=np.array([4, 8], dtype=np.int32), d_proj=8, n_sequences=2,
    )
    oracle = CleanRewardOracle(y_labels=np.array([0, 1]), n_classes=2, t_eff=jcache.t_eff)
    gym_env = SingleStreamStoppingGymEnv(jcache, n_classes=2, oracle=oracle, seed=42)
    obs, info = gym_env.reset(options={"seq_id": 0})
    assert obs.shape == (9,) and info["action_mask"].shape == (3,) and bool(info["action_mask"][2])
    for _ in range(3):
        obs, rew, term, trunc, info = gym_env.step(2)
        assert not term and not trunc and np.isfinite(rew)
    assert not bool(info["action_mask"][2])  # terminal step masks WAIT
    with pytest.raises(RLIntegrityError, match="WAIT"):
        gym_env.step(2)
    obs, rew, term, trunc, _ = gym_env.step(0)
    assert term and not trunc and np.isfinite(rew)

    # S1 SMDP Forecasting end-to-end
    cache = ConnectomeCache(cache_dir=d_tmp_dir / "cache", max_cpu_entries=4, max_device_slots=2)
    circuit = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="NO", seed=42), run_esp=False)
    mg = generate_mackey_glass(protocol="A", n_samples_a=300, n_transient=200)
    y_train, y_stream = mg.u_train, mg.u_test
    cfg = BioCRRLConfig.from_flat_params(
        backend="pytorch", strategy="s1_active_rl", task_type="forecasting", forecast_mode="adaptive",
        selection="NO", seed=42, device="cpu", d_proj=64, batch_size=32, k_sub=1,
        smdp_horizons=(1, 2, 4, 8), max_steps=512, rollout_steps=32, n_envs=8,
    )
    plan = HardwareFallbackChain().resolve(cfg, circuit=circuit, n_samples=1, median_length=float(y_train.shape[1]))
    fc = ForecastingStrategyFactory.create(cfg)
    fc.fit(circuit, y_train, None, plan)

    fc_preds = fc.predict([1, 2, 3])
    assert fc_preds.shape == (1, 3) and np.all(np.isfinite(fc_preds))
    ad_res = fc.predict_adaptive(y_stream)
    assert ad_res["predictions"].shape == (1, y_stream.shape[1]) and np.all(np.isfinite(ad_res["predictions"]))
    assert ad_res["selected_horizons"].size >= 1 and np.all(ad_res["selected_horizons"] >= 1)
    obs_rate = float(ad_res["observation_rate"][0])
    assert 0.0 < obs_rate <= 1.0
