"""Tests for the experiment tab: pure helpers, live runs on CPU, and checkpoint reload."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from biocrrl.app import experiment_figures as figs
from biocrrl.app import runner
from biocrrl.app import tab_experiment as tab
from biocrrl.app.contracts import LoadedDatasetBundle, SidebarSelection

_BASE = {"selection": "NO", "device": "cpu", "d_proj": 32, "tracking": (), "seed": 1}
_PPO = {"max_steps": 64, "n_envs": 4, "rollout_steps": 8, "hidden_dim": 16}


def _classification(n_channels: int = 1, **extra: Any) -> LoadedDatasetBundle:
    rng = np.random.default_rng(0)
    t = np.linspace(0, 6, 30)

    def split(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = np.arange(n) % 2
        X = np.stack([np.tile(np.sin((1 + 2 * k) * t), (n_channels, 1)) for k in y])
        return (X + 0.05 * rng.standard_normal(X.shape)).astype(np.float32), y

    X_tr, y_tr = split(20)
    X_te, y_te = split(10)
    return LoadedDatasetBundle("ToyC", "classification", X_tr, y_tr, X_te, y_te, **extra)


def _forecasting(d: int = 1) -> LoadedDatasetBundle:
    t = np.arange(160)
    y = np.stack([np.sin(t / (5 + k)) for k in range(d)])
    return LoadedDatasetBundle("ToyF", "forecasting", None, y[:, :130], None, y[:, 130:], seasonality=1,
                               dt_sample=0.1, lyapunov_max=0.9)


def _page(bundle, selection) -> None:  # No annotations: AppTest runs this source on its own.
    import streamlit as st

    from biocrrl.app.tab_experiment import render_experiment_tab

    render_experiment_tab(st, bundle, selection)


def _selection(bundle: LoadedDatasetBundle, run: bool = True, backend: str = "pytorch", **params: Any) -> SidebarSelection:
    merged = {**_BASE, "backend": backend if backend != "both" else "pytorch", **params}
    return SidebarSelection(bundle.task_type, merged.get("strategy", "static_ridge"), backend, merged, run)


def _app(bundle: Any, selection: Any) -> AppTest:
    return AppTest.from_function(_page, args=(bundle, selection), default_timeout=120).run()


def _again(at: AppTest, bundle: Any, selection: Any) -> AppTest:
    at.args = (bundle, selection)
    return at.run()


def _titles(at: AppTest) -> list[str]:
    return [s.value for s in at.subheader]


def _metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def _errors(at: AppTest) -> str:
    assert not at.exception, [e.value for e in at.exception]
    return " ".join(e.value for e in at.error)


# ---------------------------------------------------------------- pure logic
def test_progress_log_keeps_order_and_collapses_repeats() -> None:
    shown: list[str] = []
    log = figs.ProgressLog(shown.append, min_interval_s=1e9)
    log.handle("fallback", {"reason": "low RAM", "batch_size": 4})
    log.handle("fit_start", {"device": "cpu", "n_neurons": 1200})
    for i in range(1, 6):
        log.handle("rollout_end", {"rollout": i, "env_steps": 32.0 * i})
    log.handle("fit_end", {})
    assert [line.split()[0] for line in log.lines()] == ["Hardware", "Training", "RL", "Training"]
    assert "RL update 5" in log.lines()[2] and "%" not in shown[-1]
    assert len(shown) == 3  # Repeated events inside the interval are not published one by one.


def test_tables_and_figures() -> None:
    labels, counts = figs.confusion_table(np.array(["1", "2", "2"]), np.array(["1", "2", "3"]))
    assert labels == ["1", "2", "3"] and counts.tolist() == [[1, 0, 0], [0, 1, 1], [0, 0, 0]]
    assert sum(r["Series"] for r in figs.earliness_table([0.1, 0.5, 1.0])) == 3
    controls = figs.s5_control_rows(0.5, {"best_isolated_region_acc": float("nan"), "oracle_ceiling_acc": 0.7,
                                          "uniform_random_acc": None})  # None: a NaN read back from a checkpoint.
    assert "isolated circuit" in controls[1]["Routing"]
    assert [row["Accuracy"] for row in controls] == [0.5, None, 0.7, None]
    for dark in (False, True):
        assert figs.confusion_figure(labels, counts, dark).data
        assert figs.earliness_figure([0.2, 0.9], dark).data
        fig = figs.trajectory_figure(np.ones(3), np.zeros(3), np.arange(5.0), dark)
        assert fig.data[0].x.tolist() == [-4, -3, -2, -1, 0] and fig.data[1].x.tolist() == [1, 2, 3]


def test_fingerprint_notices_regenerated_inputs() -> None:
    a, b = _classification(), _classification()
    assert figs.bundle_fingerprint(a) == figs.bundle_fingerprint(b)
    b.X_train[0] += 1.0
    assert figs.bundle_fingerprint(a) != figs.bundle_fingerprint(b)


# ---------------------------------------------------------------- render
def test_no_dataset_and_task_mismatch() -> None:
    bundle = _classification()
    at = _app(None, _selection(bundle))
    assert "Load a dataset" in at.info[0].value and not at.exception
    assert "sidebar is set to forecasting" in _errors(_app(bundle, _selection(_forecasting())))


def test_classification_run_stale_then_failed_run_hides_old_result() -> None:
    bundle = _classification(official_baselines={"1-NN ED": 0.5})
    at = _app(bundle, _selection(bundle))
    assert _errors(at) == ""
    assert {"Metrics", "Confusion matrix", "Published leaderboard"} <= set(_titles(at))
    assert len(at.download_button) == 1 and not at.warning
    _again(at, bundle, _selection(bundle, run=False))
    assert "Test accuracy" in _metrics(at) and not at.warning
    _again(at, bundle, _selection(bundle, run=False, seed=2))
    assert "earlier settings" in at.warning[0].value
    _again(at, bundle, _selection(bundle, selection="NOT_A_REGION"))
    assert "no result" in _errors(at)
    assert "Test accuracy" not in _metrics(at) and not at.download_button


@pytest.mark.parametrize(("strategy", "title"), [("s1_active_rl", "Early stopping"), ("s5_routing", "Region routing")])
def test_rl_sections(strategy: str, title: str) -> None:
    bundle = _classification()
    at = _app(bundle, _selection(bundle, strategy=strategy, **_PPO))
    assert _errors(at) == "" and title in _titles(at)
    assert any("RL update" in t.value for t in at.text)
    if strategy == "s5_routing":
        # F5: the router's choices are shown per region instead of an "unavailable" notice.
        assert any("Share of routing decisions" in c.value for c in at.caption)
        assert not any("utilisation is unavailable" in i.value for i in at.info)
        assert any("control was not run" in i.value for i in at.info)


def test_forecasting_channels_and_streaming() -> None:
    bundle = _forecasting(d=2)
    at = _app(bundle, _selection(bundle, horizon=10, forecast_mode="recursive", protocol="B"))
    assert _errors(at) == ""
    assert {"NRMSE", "sMAPE", "MASE", "VPT (Lyapunov times)"} <= set(_metrics(at))
    assert {"Forecast", "Streaming forecast"} <= set(_titles(at)) and len(at.selectbox) == 2
    _again(at, bundle, _selection(bundle, horizon=10, forecast_mode="direct", protocol="B"))
    assert _errors(at) == "" and "Streaming forecast" in _titles(at)  # Direct mode streams its one-step head.


def test_s5_forecasting_shows_mixture_weights() -> None:
    bundle = _forecasting()
    at = _app(bundle, _selection(bundle, strategy="s5_routing", horizon=5))
    assert _errors(at) == "" and "Region mixture weights" in _titles(at) and "Region routing" not in _titles(at)


def test_dual_view_reports_tracking_only_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    res = SimpleNamespace(
        task_type="classification", pytorch_metrics={"accuracy": 0.8}, tensorflow_metrics={"accuracy": 0.7},
        prediction_max_abs_diff=1e-3, agreement_rate=0.9, pytorch_wall_time_s=2.0, tensorflow_wall_time_s=3.0,
        tensorboard_dir="TB_DIR", mlflow_tracking_uri="ML_URI")
    monkeypatch.setattr(runner, "compare_backends", lambda *a, **k: res)
    monkeypatch.setattr(runner, "resolve_circuit", lambda *a, **k: None)
    bundle = _classification()
    at = _app(bundle, _selection(bundle, backend="both"))
    assert _errors(at) == "" and _metrics(at)["Time ratio (TF / PyTorch)"] == "1.50x"
    assert any("Tracking was off" in m.value for m in at.markdown)
    _again(at, bundle, _selection(bundle, backend="both", tracking=("tensorboard",)))
    text = " ".join(m.value for m in at.markdown)
    assert "TB_DIR" in text and "ML_URI" not in text


# ---------------------------------------------------------------- checkpoints
def _upload(at: AppTest, blob: bytes) -> AppTest:
    at.file_uploader(key="tab_experiment_upload_file").upload("m.biocrrl", blob, "application/zip").run()
    return at.button(key="tab_experiment_upload_run").click().run()


def test_checkpoint_reload_and_rejections() -> None:
    bundle = _classification()
    out = runner.fit_and_evaluate(bundle, {**_BASE, "backend": "pytorch"}, with_checkpoint=True)
    idle = _selection(bundle, run=False)
    at = _upload(_app(bundle, idle), out.checkpoint_bytes)
    assert _errors(at) == "" and _metrics(at)["Test accuracy"] == f"{out.metrics['accuracy']:.4f}"
    assert "no result" in _errors(_upload(at, b"not a zip archive"))
    assert "Test accuracy" not in _metrics(at)
    wide, fc = _classification(n_channels=3), _forecasting()
    assert "expects 1 channel(s)" in _errors(_upload(_app(wide, _selection(wide, run=False)), out.checkpoint_bytes))
    assert "classification checkpoint" in _errors(_upload(_app(fc, _selection(fc, run=False)), out.checkpoint_bytes))


def test_forecast_checkpoint_from_another_series_is_flagged() -> None:
    bundle = _forecasting()
    params = {**_BASE, "backend": "pytorch", "horizon": 5}
    est = runner.load_checkpoint(runner.fit_and_evaluate(bundle, params, with_checkpoint=True).checkpoint_bytes, "pytorch")
    assert tab.checkpoint_notes(est, bundle) == ()
    bundle.y_train[:] += 3.0
    assert "different series" in tab.checkpoint_notes(est, bundle)[0]
