"""Step 7 Verification Gate: Tier 3E tracking, Tier 2C static strategies, and Tier 3B eval."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

from biocrrl.backends import BackendFactory
from biocrrl.connectome import ConnectomeCache
from biocrrl.core import (
    BioCRRLConfig,
    ClassificationStrategy,
    ForecastingStrategy,
    HardwareFallbackChain,
    SeedRegistry,
    TrainingObserver,
)
from biocrrl.data import generate_mackey_glass
from biocrrl.eval import (
    compute_canonical_auc_pareto,
    compute_classification_metrics,
    compute_earliness_harmonic_mean,
    compute_horizon_efficiency_ratio,
    compute_mase,
    compute_nrmse,
    compute_smape,
    compute_valid_prediction_time,
    evaluate_rq1_memory_and_pr,
    holm_step_down,
    iman_davenport_nemenyi,
    one_sided_null_z_and_phipson_smyth,
    tau_to_full_earliness,
    wilcoxon_holm_pairwise,
)
from biocrrl.reservoir import InputEncoder, ReservoirStepper
from biocrrl.strategies import (
    ClassificationStrategyFactory,
    ForecastingStrategyFactory,
    StaticClassificationStrategy,
    StaticForecastingStrategy,
)
from biocrrl.tracking import TrackingObserverFactory

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def d_tmp_dir() -> Path:
    base = REPO_ROOT / ".tmp" / f"test_step7_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _make_3class_dataset(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 4.0 * np.pi, 40, dtype=np.float32)

    def _sample(n_per_class: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        freqs = (1.0, 2.3, 4.1)
        for cls, freq in enumerate(freqs):
            for _ in range(n_per_class):
                phase = float(rng.uniform(0.0, 0.3))
                ch0 = np.sin(freq * t + phase) + 0.05 * rng.standard_normal(t.size)
                ch1 = np.cos(freq * t - phase) + 0.05 * rng.standard_normal(t.size)
                xs.append(np.stack([ch0, ch1], axis=0).astype(np.float32))
                ys.append(cls)
        return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64)

    X_tr, y_tr = _sample(10)
    X_te, y_te = _sample(4)
    return X_tr, y_tr, X_te, y_te


def test_lazy_imports_isolated_in_subprocess() -> None:
    """Importing tracking/strategies/eval with empty tracking leaves heavy frameworks unloaded."""
    code = (
        "import sys\n"
        "from biocrrl.core import BioCRRLConfig\n"
        "import biocrrl.tracking\n"
        "import biocrrl.strategies\n"
        "import biocrrl.eval\n"
        "obs = biocrrl.tracking.TrackingObserverFactory.create(BioCRRLConfig())\n"
        "assert obs == ()\n"
        "forbidden = {'tensorflow', 'tensorboard', 'mlflow', 'numba', 'streamlit', 'aeon'}\n"
        "loaded = sorted(m for m in forbidden if m in sys.modules)\n"
        "assert not loaded, f'Unexpected heavy modules loaded: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_strategy_factories_and_protocols() -> None:
    """Factories resolve StaticClassificationStrategy / StaticForecastingStrategy polymorphically."""
    cfg = BioCRRLConfig()
    cls_strat = ClassificationStrategyFactory.create(cfg)
    fc_strat = ForecastingStrategyFactory.create(cfg)
    assert isinstance(cls_strat, StaticClassificationStrategy)
    assert isinstance(cls_strat, ClassificationStrategy)
    assert isinstance(fc_strat, StaticForecastingStrategy)
    assert isinstance(fc_strat, ForecastingStrategy)
    expected_all = {
        "static_ridge",
        "s1_active_rl",
        "s2_plasticity",
        "s3_hybrid",
        "s4_feedback",
        "s5_routing",
    }
    assert set(ClassificationStrategyFactory.available()) == expected_all
    assert set(ForecastingStrategyFactory.available()) == expected_all

    bad_cfg = cfg.model_copy(
        update={"strategy": cfg.strategy.model_copy(update={"name": "unregistered_strategy"})}
    )
    with pytest.raises(ValueError, match="Unknown classification strategy"):
        ClassificationStrategyFactory.create(bad_cfg)
    with pytest.raises(ValueError, match="Unknown forecasting strategy"):
        ForecastingStrategyFactory.create(bad_cfg)


def test_dual_backend_static_classification_and_tracking_parity(d_tmp_dir: Path) -> None:
    """Step 7 Gate: PyTorch vs TensorFlow weight/proba parity < 1e-5 + TB & MLflow artifacts."""
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    from mlflow.tracking import MlflowClient

    tb_dir = d_tmp_dir / "tb"
    mlflow_db = d_tmp_dir / "mlflow.db"
    mlflow_runs = d_tmp_dir / "mlruns"
    mlflow_uri = f"sqlite:///{mlflow_db.as_posix()}"
    mlflow_art = f"file:///{mlflow_runs.as_posix()}"

    cache = ConnectomeCache(cache_dir=d_tmp_dir / "cache", max_cpu_entries=4, max_device_slots=2)
    circuit = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="NO", seed=42), run_esp=False)
    X_train, y_train, X_test, y_test = _make_3class_dataset(seed=42)

    results: dict[str, tuple[StaticClassificationStrategy, np.ndarray]] = {}
    for backend_name in ("pytorch", "tensorflow"):
        cfg = BioCRRLConfig.from_flat_params(
            backend=backend_name,
            selection="NO",
            seed=42,
            device="cpu",
            batch_size=10,
            use_cv=False,
            calibrate_temperature=True,
            tracking=("tensorboard", "mlflow"),
            tensorboard_dir=str(tb_dir),
            mlflow_tracking_uri=mlflow_uri,
            mlflow_artifact_location=mlflow_art,
            experiment_name="step7_parity_gate",
            run_name=f"static_{backend_name}_s42",
        )
        observers = TrackingObserverFactory.create(cfg)
        assert len(observers) == 2
        assert all(isinstance(o, TrainingObserver) for o in observers)

        plan = HardwareFallbackChain().resolve(
            cfg,
            circuit=circuit,
            n_samples=len(y_train),
            median_length=40.0,
            n_classes=3,
            observers=observers,
        )
        strat = ClassificationStrategyFactory.create(cfg)
        strat.fit(circuit, X_train, y_train, plan, observers=observers)
        proba = strat.predict_proba(X_test)
        y_pred = strat.predict(X_test)
        y_early, tau = strat.predict_early(X_test)
        assert np.array_equal(y_early, y_pred)
        assert np.allclose(tau, 1.0)
        assert float(np.mean(y_pred == y_test)) >= 0.75
        results[backend_name] = (strat, proba)  # type: ignore[assignment]

    strat_pt, proba_pt = results["pytorch"]
    strat_tf, proba_tf = results["tensorflow"]
    w_diff = float(np.max(np.abs(strat_pt.export_state()["weights"] - strat_tf.export_state()["weights"])))
    p_diff = float(np.max(np.abs(proba_pt - proba_tf)))
    assert w_diff < 1e-5, f"Weight parity diff too large: {w_diff}"
    assert p_diff < 1e-5, f"Proba parity diff too large: {p_diff}"

    # Verify TensorBoard event files for both runs
    tfevents = sorted(tb_dir.rglob("*tfevents*"))
    assert len(tfevents) >= 2
    assert all(p.stat().st_size > 0 for p in tfevents)

    # Verify MLflow SQLite experiment & both runs
    client = MlflowClient(tracking_uri=mlflow_uri)
    exp = client.get_experiment_by_name("step7_parity_gate")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 2
    backends_seen = {r.data.tags["backend"]: r for r in runs}
    assert set(backends_seen) == {"pytorch", "tensorflow"}
    for b_name, run in backends_seen.items():
        assert run.info.status == "FINISHED"
        assert run.data.tags["manifest_hash"] == circuit.manifest_hash
        assert run.data.params["backend"] == b_name
        assert run.data.params["seed"] == "42"
        assert "train_accuracy" in run.data.metrics
        art_names = {a.path for a in client.list_artifacts(run.info.run_id)}
        assert "diagnostics.json" in art_names


def test_tracking_extra_hooks(d_tmp_dir: Path) -> None:
    """Exercise fallback, step, rollout, pareto_points CSV, and log_artifact_file hooks."""
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    from mlflow.tracking import MlflowClient

    tb_dir = d_tmp_dir / "tb_hooks"
    mlflow_uri = f"sqlite:///{(d_tmp_dir / 'mlflow_hooks.db').as_posix()}"
    mlflow_art = f"file:///{(d_tmp_dir / 'mlruns_hooks').as_posix()}"
    extra_file = d_tmp_dir / "dummy.biocrrl"
    extra_file.write_bytes(b"biocrrl-test")

    cache = ConnectomeCache(cache_dir=d_tmp_dir / "cache", max_cpu_entries=4, max_device_slots=2)
    circuit = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="NO", seed=42), run_esp=False)
    cfg = BioCRRLConfig.from_flat_params(
        selection="NO",
        seed=42,
        tracking=("tensorboard", "mlflow"),
        tensorboard_dir=str(tb_dir),
        mlflow_tracking_uri=mlflow_uri,
        mlflow_artifact_location=mlflow_art,
        experiment_name="step7_hooks",
        run_name="NO+test:1",
    )
    plan = HardwareFallbackChain().resolve(cfg, circuit=circuit, n_samples=10)
    observers = TrackingObserverFactory.create(cfg)
    for obs in observers:
        obs.on_fit_start(circuit, plan)
        obs.on_fallback_triggered("halve_batch_size", plan)
        obs.on_step_end(1, {"loss": 0.25}, cow_synapses=np.array([0.1, -0.2], dtype=np.float32))
        obs.on_rollout_end(1, {"reward": 1.5})
    observers[1].log_artifact_file(extra_file)  # type: ignore[attr-defined]
    diag = {
        "train_accuracy": 0.9,
        "pareto_points": [{"earliness": 0.4, "accuracy": 0.85}, {"earliness": 1.0, "accuracy": 0.9}],
    }
    for obs in observers:
        obs.on_fit_end(diag)

    client = MlflowClient(tracking_uri=mlflow_uri)
    exp = client.get_experiment_by_name("step7_hooks")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    art_names = {a.path for a in client.list_artifacts(runs[0].info.run_id)}
    assert {"diagnostics.json", "pareto_points.csv", "dummy.biocrrl"}.issubset(art_names)


def test_static_forecasting_all_modes_on_flywire_no(d_tmp_dir: Path) -> None:
    """Verify StaticForecastingStrategy across direct, recursive, mimo, and adaptive modes."""
    cache = ConnectomeCache(cache_dir=d_tmp_dir / "cache", max_cpu_entries=4, max_device_slots=2)
    circuit = cache.get_circuit(BioCRRLConfig.from_flat_params(selection="NO", seed=42), run_esp=False)

    mg = generate_mackey_glass(protocol="A", n_samples_a=800, n_transient=200)
    y_train = mg.u_train
    y_test = mg.u_val[:, :12]
    sigma_train = float(np.std(y_train))
    fh = list(range(1, 13))

    for mode in ("direct", "mimo", "recursive", "adaptive"):
        cfg = BioCRRLConfig.from_flat_params(
            selection="NO",
            seed=42,
            device="cpu",
            task_type="forecasting",
            forecast_mode=mode,
            horizon=12,
            d_proj=128,
            rls_warmup_steps=50,
        )
        plan = HardwareFallbackChain().resolve(cfg, circuit=circuit, n_samples=1)
        strat = ForecastingStrategyFactory.create(cfg)
        strat.fit(circuit, y_train, None, plan)

        preds = strat.predict(fh)
        assert preds.shape == (1, 12)
        assert np.isfinite(preds).all()
        nrmse = compute_nrmse(y_test[0], preds[0], sigma_train=sigma_train)
        assert nrmse < 0.75, f"mode={mode} NRMSE too high: {nrmse}"

        state = strat.export_state()
        assert state["forecast_mode"] == mode
        assert strat.get_diagnostics()["forecast_mode"] == mode

        if mode == "adaptive":
            adapt_out = strat.predict_adaptive(y_test)
            assert adapt_out["predictions"].shape == (1, 12)
            assert np.isfinite(adapt_out["predictions"]).all()
            upd = strat.update_stream(mg.u_val[:, 12:20])
            assert upd["n_steps"] == 8.0 and np.isfinite(upd["mse"])


def test_eval_metrics_memory_pr_and_stats(d_tmp_dir: Path) -> None:
    """Verify Tier 3B evaluation metrics, RQ1 memory/PR on FlyWire NO, and statistical tests."""
    # Classification & Pareto AUC exact endpoint anchoring check
    cls_m = compute_classification_metrics(np.array([0, 1, 2, 1]), np.array([0, 1, 2, 0]))
    assert cls_m["accuracy"] == pytest.approx(0.75)
    earliness_full = tau_to_full_earliness(
        np.array([0.0, 1.0]), np.array([100.0, 100.0]), np.array([10.0, 10.0])
    )
    assert np.allclose(earliness_full, [0.11, 1.0])
    hm = compute_earliness_harmonic_mean(0.8, 0.2)
    assert hm == pytest.approx(0.8, rel=1e-6)
    assert compute_horizon_efficiency_ratio(4.0, 8.0, 0.5) == pytest.approx(1.0, rel=1e-5)

    # Step rule: a0=0.4 on [0, 0.2), 0.7 on [0.2, 0.6), 0.9 on [0.6, 1.0]. Trapezoid: straight lines between them.
    points = ([0.2, 0.6], [0.7, 0.9])
    step = compute_canonical_auc_pareto(*points, class_prior_baseline=0.4, rule="step")
    assert step == pytest.approx(0.2 * 0.4 + 0.4 * 0.7 + 0.4 * 0.9, abs=1e-12)
    auc = compute_canonical_auc_pareto(*points, class_prior_baseline=0.4)
    assert auc == pytest.approx(0.2 * 0.55 + 0.4 * 0.8 + 0.4 * 0.9, abs=1e-12)

    # Forecasting metrics & VPT
    y_tr = np.array([1.0, 2.0, 3.0, 4.0])
    assert compute_mase(np.array([5.0, 6.0]), np.array([4.5, 5.5]), y_tr, seasonality=1) == pytest.approx(0.5)
    assert compute_mase(np.array([1.0]), np.array([1.0]), np.ones(5), seasonality=1) is None
    assert compute_smape(np.array([2.0]), np.array([2.0])) == pytest.approx(0.0, abs=1e-9)
    assert compute_nrmse(np.array([1.0, 2.0]), np.array([1.0, 2.0]), sigma_train=1.0) == pytest.approx(0.0)
    vpt = compute_valid_prediction_time(
        np.array([[0.0, 0.1, 2.0, 2.0]]),
        np.array([[0.0, 0.1, 0.0, 0.0]]),
        np.array([[0.0, 1.0, -1.0, 0.5]]),
        dt_sample=0.05,
        lyapunov_max=0.9,
        threshold=0.4,
    )
    assert vpt == pytest.approx(3 * 0.05 * 0.9)

    # RQ1 Memory Capacity & Participation Ratio on real FlyWire NO
    cache = ConnectomeCache(cache_dir=d_tmp_dir / "cache", max_cpu_entries=4, max_device_slots=2)
    cfg = BioCRRLConfig.from_flat_params(selection="NO", seed=42)
    circuit = cache.get_circuit(cfg, run_esp=False)
    seeds = SeedRegistry(42)
    backend = BackendFactory.create("pytorch", device="cpu")
    encoder = InputEncoder.build(circuit, 1, cfg.input, seeds)
    stepper = ReservoirStepper(circuit, encoder, backend, cfg.reservoir, seeds)
    rq1 = evaluate_rq1_memory_and_pr(
        stepper, total_steps=600, washout_steps=100, train_steps=300, k_max=20, seed=42
    )
    assert 0.0 < rq1["mc_proj"] <= 20.0
    assert rq1["pr_gram"] > 1.0
    assert rq1["pr_split"] > 1.0

    # Statistical tests
    null_res = one_sided_null_z_and_phipson_smyth(0.95, np.array([0.70, 0.72, 0.75, 0.71, 0.73]))
    assert null_res["z_score"] > 3.0 and null_res["p_rank_one_sided"] == pytest.approx(1.0 / 6.0)
    rej, p_adj = holm_step_down([0.005, 0.04, 0.5], alpha=0.05)
    assert list(rej) == [True, False, False]
    assert np.allclose(p_adj, [0.015, 0.08, 0.5])

    scores_dict = {
        "fly": np.array([0.9, 0.88, 0.92, 0.85, 0.91, 0.87]),
        "null_er": np.array([0.7, 0.68, 0.72, 0.65, 0.71, 0.67]),
        "null_ms": np.array([0.8, 0.78, 0.82, 0.75, 0.81, 0.77]),
    }
    wilc = wilcoxon_holm_pairwise(scores_dict, reference_method="fly", alpha=0.05)
    assert len(wilc) == 2 and all(row["wins"] == 6 for row in wilc)

    mat = np.column_stack([scores_dict["fly"], scores_dict["null_ms"], scores_dict["null_er"]])
    nemenyi = iman_davenport_nemenyi(mat, ["fly", "null_ms", "null_er"], higher_is_better=True)
    assert nemenyi["significant"] is True
    assert nemenyi["critical_difference"] > 0.0
    assert nemenyi["average_ranks"]["fly"] == pytest.approx(1.0)
