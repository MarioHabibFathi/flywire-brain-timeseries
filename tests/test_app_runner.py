"""Service-layer tests: checkpoints must reproduce the scores shown next to them."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from biocrrl.app.contracts import LoadedDatasetBundle
from biocrrl.app.runner import (
    build_estimator,
    compare_backends,
    evaluate_fitted,
    fit_and_evaluate,
    load_checkpoint,
)
from biocrrl.app.sweeps import validation_bundle

_PARAMS = {"selection": "NO", "device": "cpu", "batch_size": 8, "d_proj": 32, "horizon": 12}


def _series_bundle() -> LoadedDatasetBundle:
    y = np.sin(np.arange(300) / 5.0)[None]
    return LoadedDatasetBundle("sine", "forecasting", None, y[:, :240], None, y[:, 240:], seasonality=1)


@pytest.mark.parametrize("extra", [{"forecast_mode": "adaptive"}, {"forecast_mode": "recursive", "protocol": "B"}])
def test_streaming_checkpoint_reproduces_scores(extra: dict[str, str]) -> None:
    """The archive holds the model as fitted, before streaming evaluation adapts it to test data."""
    bundle = _series_bundle()
    outcome = fit_and_evaluate(bundle, {**_PARAMS, **extra}, with_checkpoint=True)
    assert outcome.stream is not None and outcome.checkpoint_bytes is not None
    reloaded = evaluate_fitted(load_checkpoint(outcome.checkpoint_bytes, "pytorch"), bundle)
    np.testing.assert_allclose(reloaded["predictions"], outcome.predictions, atol=1e-6)
    np.testing.assert_allclose(reloaded["stream"]["predictions"], outcome.stream["predictions"], atol=1e-6)


def test_streaming_failure_is_reported_next_to_the_forecast(monkeypatch) -> None:
    """Direct mode streams; if streaming fails for any other reason, the forecast scores survive."""
    outcome = fit_and_evaluate(_series_bundle(), {**_PARAMS, "protocol": "B"})
    assert outcome.stream is not None and outcome.stream_error is None

    def fail(self, y_stream):
        raise ValueError("no stream")

    monkeypatch.setattr("biocrrl.estimators.BioCRRLForecaster.predict_adaptive", fail)
    outcome = fit_and_evaluate(_series_bundle(), {**_PARAMS, "protocol": "B"})
    assert outcome.stream is None and outcome.stream_error == "no stream" and "nrmse" in outcome.metrics


class _FixedForecast:
    """A fitted-estimator stand-in that always predicts the given values."""

    def __init__(self, predictions: np.ndarray) -> None:
        task = SimpleNamespace(type="forecasting", horizon=predictions.shape[1], protocol="A", forecast_mode="direct")
        self.config_, self._predictions = SimpleNamespace(task=task), predictions

    def predict(self, fh: range) -> np.ndarray:
        return self._predictions[:, : len(fh)]


def _gappy_bundle(observed: list[bool], **fields: Any) -> LoadedDatasetBundle:
    """Ramp whose filled test steps hold 999, a value no score may ever see."""
    y, mask = np.arange(20.0)[None], np.array([observed])
    y_test = np.where(mask, y[:, 16:], 999.0)
    metadata = {"test_observed_mask": mask, "train_observed_mask": np.ones((1, 16), dtype=bool)}
    return LoadedDatasetBundle("gaps", "forecasting", None, y[:, :16], None, y_test, metadata=metadata, **fields)


def test_scores_ignore_filled_test_steps() -> None:
    bundle = _gappy_bundle([True, False, True, False], seasonality=2)
    scored = evaluate_fitted(_FixedForecast(np.array([[17.0, 0.0, 20.0, 0.0]])), bundle)
    truth, preds = np.array([16.0, 18.0]), np.array([17.0, 20.0])
    assert scored["metrics"] == pytest.approx({
        "nrmse": np.sqrt(2.5) / np.std(bundle.y_train), "mase": 1.5 / 2,
        "smape": 200 * np.mean((preds - truth) / (preds + truth))}, rel=1e-6)
    assert scored["predictions"].shape == scored["targets"].shape == (1, 4)


@pytest.mark.parametrize(("observed", "errors", "expected"), [
    ([True, True, True, True], [0, 0, 9, 0], 3),
    ([True, True, True, False], [0, 0, 9, 0], 3),  # The first exceedance comes before the gap.
    ([True, False, True, True], [0, 0, 9, 0], None),  # It may have happened inside the gap.
    ([True, False, True, True], [0, 0, 0, 0], None),
])
def test_vpt_is_omitted_when_a_gap_hides_the_first_exceedance(observed, errors, expected) -> None:
    bundle = _gappy_bundle(observed, dt_sample=1.0, lyapunov_max=1.0)
    scored = evaluate_fitted(_FixedForecast(np.arange(16.0, 20.0)[None] + np.array([errors])), bundle)
    assert scored["metrics"].get("vpt_lyapunov") == expected


def test_no_observed_test_step_is_an_error_before_training(monkeypatch) -> None:
    monkeypatch.setattr("biocrrl.estimators.BioCRRLForecaster.fit", lambda *a, **k: pytest.fail("trained first"))
    with pytest.raises(ValueError, match="no observed value"):
        fit_and_evaluate(_gappy_bundle([False] * 4), {"horizon": 4})
    with pytest.raises(ValueError, match="no observed value"):  # Only steps inside the horizon can be scored.
        fit_and_evaluate(_gappy_bundle([False, False, True, True]), {"horizon": 2})


def test_backend_comparison_refuses_gaps_inside_the_horizon(monkeypatch) -> None:
    monkeypatch.setattr("biocrrl.app.runner.run_dual_backend_comparison", lambda **kw: kw["y_test"])
    bundle = _gappy_bundle([True, True, False, True])
    with pytest.raises(ValueError, match="missing test values"):
        compare_backends(bundle, {"horizon": 4})
    assert compare_backends(bundle, {"horizon": 2}).tolist() == [[16, 17]]


def test_streaming_receives_the_held_values() -> None:
    """The dataset warning tells the user that streaming modes treat filled steps as measurements."""
    bundle, est = _gappy_bundle([True, False, True, True]), _FixedForecast(np.zeros((1, 4)))
    est.config_.task.protocol, est.predict_adaptive = "B", lambda y: {"targets": y}
    assert evaluate_fitted(est, bundle)["stream"]["targets"].tolist() == [[16, 999, 18, 19]]


def test_validation_split_uses_the_training_mask() -> None:
    """A split carved from the end of training must be scored with the training gaps, not with the test mask."""
    bundle = _gappy_bundle([False, False, False, True])
    bundle.metadata["train_observed_mask"][0, 13] = False
    bundle.y_train[0, 13] = 999.0
    val = validation_bundle(bundle, 0.2, 4, 0)
    scored = evaluate_fitted(_FixedForecast(np.array([[12.0, 0.0, 14.0, 15.0]])), val)
    assert scored["metrics"]["nrmse"] == scored["metrics"]["smape"] == 0.0


def test_unknown_parameter_is_rejected() -> None:
    with pytest.raises(ValueError, match="obs_probe_logits"):
        build_estimator("forecasting", {"obs_probe_logits": True})
