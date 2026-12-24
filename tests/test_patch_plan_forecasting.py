"""Regression tests for patch-plan items A1, B1, and B6."""

from __future__ import annotations

import shutil
import sqlite3
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from biocrrl.core import BioCRRLConfig
from biocrrl.estimators import BioCRRLClassifier, BioCRRLForecaster
from biocrrl.experiments import AtomicShardRunner, ShardSpec, run_dual_backend_comparison
from biocrrl.readouts import StreamingPrimalRidge
from biocrrl.strategies import _shared as sh
from tests.test_plasticity import _make_classification_data, _make_synthetic_circuit

MODES = ("direct", "mimo", "recursive", "adaptive")
FAST = {"device": "cpu", "d_proj": 16, "batch_size": 8, "max_epochs": 1}


@pytest.fixture
def folder() -> Iterator[Path]:
    path = Path(__file__).resolve().parent.parent / ".tmp" / f"test_plan_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _series(t_len: int = 160, d_ch: int = 2) -> np.ndarray:
    t = np.arange(t_len)
    return np.stack([np.sin(t / (4.0 + k)) + 0.3 * np.cos(t / 9.0) for k in range(d_ch)])


def _forecaster(strategy: str = "static_ridge", **params: Any) -> BioCRRLForecaster:
    return BioCRRLForecaster(strategy=strategy, horizon=6, **{**FAST, **params})


# ---------------------------------------------------------------- A1
@pytest.mark.parametrize("n_channels", [1, 2])
@pytest.mark.parametrize("mode", MODES)
def test_a1_static_ridge_streams_in_every_mode(mode: str, n_channels: int) -> None:
    y = _series(d_ch=n_channels)
    fc = _forecaster(forecast_mode=mode).fit(y[:, :120], circuit=_make_synthetic_circuit())
    first = fc.predict(fh=[1])[:, 0]
    out = fc.predict_adaptive(y[:, 120:])
    assert out["predictions"].shape == (n_channels, 40)
    np.testing.assert_allclose(out["predictions"][:, 0], first, atol=1e-9)  # Step 1 of the stream is the h=1 forecast.
    assert np.mean((out["predictions"] - y[:, 120:]) ** 2) < 0.25 * np.var(y)
    assert fc.update(y[:, 120:])["n_steps"] == 40


# ---------------------------------------------------------------- B1
def test_b1_direct_heads_use_every_available_pair() -> None:
    rng = np.random.default_rng(0)
    t_post, washout, horizon, d_ch = 40, 5, 6, 2
    Z, u = rng.standard_normal((t_post, 4)), rng.standard_normal((d_ch, washout + t_post))
    readouts = {}
    for mode in ("direct", "mimo"):
        cfg = BioCRRLConfig.from_flat_params(task_type="forecasting", forecast_mode=mode, horizon=horizon)
        readouts[mode], _ = sh._fit_forecast_readout(cfg, mode, Z, u, washout, t_post, 4, d_ch)
    for h in range(1, horizon + 1):
        rows = slice((h - 1) * d_ch, h * d_ch)
        pairs = [(Z[i], u[:, washout + i + h]) for i in range(t_post) if i + h < t_post]
        assert len(pairs) == t_post - h
        own = StreamingPrimalRidge(lambda0=cfg.readout.lambda0).fit(*(np.stack(side) for side in zip(*pairs, strict=True)))
        np.testing.assert_allclose(readouts["direct"].weights[rows], own.weights, atol=1e-12)
        np.testing.assert_allclose(readouts["direct"].bias[rows], own.bias, atol=1e-12)
    assert readouts["direct"].weights.shape == readouts["mimo"].weights.shape == (horizon * d_ch, 4)
    assert not np.allclose(readouts["direct"].weights, readouts["mimo"].weights)


@pytest.mark.parametrize("strategy", ["static_ridge", "s2_plasticity", "s4_feedback"])
@pytest.mark.parametrize("mode", ["direct", "mimo"])
def test_b1_horizon_beyond_training_is_refused(strategy: str, mode: str) -> None:
    fc = _forecaster(strategy, forecast_mode=mode).fit(_series()[:, :120], circuit=_make_synthetic_circuit())
    assert fc.predict(fh=[2, 6]).shape == (2, 2)
    with pytest.raises(ValueError, match="trained horizon 6"):
        fc.predict(fh=[7])


def test_b1_direct_model_survives_save_and_load(folder: Path) -> None:
    circuit = _make_synthetic_circuit()
    fc = _forecaster().fit(_series()[:, :120], circuit=circuit)
    loaded = BioCRRLForecaster.load(fc.save(folder / "m.biocrrl"), circuit=circuit)
    np.testing.assert_allclose(loaded.predict(), fc.predict(), atol=1e-6)


# ---------------------------------------------------------------- B6
class _Recorder:
    """Observer that fails or interrupts at the end of training and records how it was closed."""

    def __init__(self, exc: BaseException | None = None) -> None:
        self.exc, self.closed_with = exc, None

    def on_fit_start(self, circuit: Any, plan: Any) -> None: ...
    def on_fallback_triggered(self, reason: str, plan: Any) -> None: ...
    def on_step_end(self, step: int, metrics: dict[str, float], cow_synapses: Any = None) -> None: ...
    def on_rollout_end(self, rollout: int, metrics: dict[str, float]) -> None: ...

    def on_fit_end(self, diagnostics: dict[str, Any]) -> None:
        if self.exc is not None:
            raise self.exc

    def on_fit_error(self, exc: BaseException) -> None:
        self.closed_with = exc


@pytest.mark.parametrize("exc", [RuntimeError("boom"), KeyboardInterrupt()])
def test_b6_observers_are_closed_when_a_fit_fails(exc: BaseException) -> None:
    X, y = _make_classification_data(n_per_cls=4)
    circuit = _make_synthetic_circuit()
    for estimator, data in ((BioCRRLClassifier(**FAST), (X, y)), (_forecaster(), (_series(),))):
        watcher = _Recorder()
        with pytest.raises(type(exc)):
            estimator.fit(*data, circuit=circuit, observers=(watcher, _Recorder(exc)))
        assert watcher.closed_with is exc


def test_b6_failed_run_is_marked_failed_in_mlflow_and_tensorboard(folder: Path) -> None:
    X, y = _make_classification_data(n_per_cls=4)
    clf = BioCRRLClassifier(
        **FAST, tracking=("tensorboard", "mlflow"), tensorboard_dir=str(folder / "tb"),
        mlflow_tracking_uri=f"sqlite:///{(folder / 'm.db').as_posix()}", mlflow_artifact_location=f"file:///{(folder / 'runs').as_posix()}",
    )
    with pytest.raises(RuntimeError, match="boom"):
        clf.fit(X, y, circuit=_make_synthetic_circuit(), observers=(_Recorder(RuntimeError("boom")),))
    with sqlite3.connect(folder / "m.db") as conn:
        # The run had already finished cleanly in MLflow when the last observer failed; it must not stay "FINISHED".
        assert conn.execute("SELECT status FROM runs").fetchall() == [("FAILED",)]
    conn.close()


def test_b6_diagnostics_name_the_circuit(folder: Path) -> None:
    X, y = _make_classification_data(n_per_cls=4)
    circuit = _make_synthetic_circuit()
    for est in (BioCRRLClassifier(**FAST).fit(X, y, circuit=circuit), _forecaster().fit(_series(), circuit=circuit)):
        assert est.diagnostics_["n_neurons"] == circuit.n_neurons and est.diagnostics_["n_edges"] == circuit.n_edges
        assert est.diagnostics_["manifest_hash"] == "synthetic" and est.diagnostics_["selection_query"] == "MB"


def test_b6_shard_records_the_connectome_without_an_explicit_circuit(folder: Path, monkeypatch) -> None:
    import json

    monkeypatch.setattr("biocrrl.estimators.base.BaseBioCRRL._resolve_circuit", lambda self, cfg, circuit=None: _make_synthetic_circuit())
    path = AtomicShardRunner(folder).run_shard(ShardSpec("MB", "synth", "static_ridge", "pytorch", 1, dict(FAST)))
    assert json.loads(path.read_text(encoding="utf-8"))["connectome_manifest_hash"] == "synthetic"


def test_b6_forecast_comparison_uses_y_context_not_x_test() -> None:
    y, circuit = _series(), _make_synthetic_circuit()
    common = {"task_type": "forecasting", "y_train": y[:, :120], "y_test": y[:, 120:126], "circuit": circuit, "tracking": (), "horizon": 6, **FAST}
    plain = run_dual_backend_comparison(**common)
    with_x = run_dual_backend_comparison(**common, X_test=np.full((2, 30), 5.0))
    assert with_x.pytorch_metrics == plain.pytorch_metrics
    moved = run_dual_backend_comparison(**common, y_context=y[:, 60:100])
    assert moved.pytorch_metrics["nrmse"] != pytest.approx(plain.pytorch_metrics["nrmse"])
