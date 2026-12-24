"""Fit and score one estimator on one bundle: the single scoring path of the workbench and of batch runs."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from biocrrl.eval.metrics import (
    compute_classification_metrics,
    compute_mase,
    compute_nrmse,
    compute_smape,
    compute_valid_prediction_time,
)
from biocrrl.experiments.benchmark_data import LoadedDatasetBundle, TaskType

EARLY_EXIT_STRATEGIES = frozenset({"s1_active_rl", "s3_hybrid"})
HIGHER_IS_BETTER: dict[str, bool] = {
    "accuracy": True, "balanced_accuracy": True, "macro_f1": True,
    "nrmse": False, "smape": False, "mase": False, "vpt_lyapunov": True,
}


# ---------------------------------------------------------------- estimator factory
def estimator_class(task_type: TaskType) -> Any:
    from biocrrl.estimators import BioCRRLClassifier, BioCRRLForecaster

    return {"classification": BioCRRLClassifier, "forecasting": BioCRRLForecaster}[task_type]


def accepted_params(task_type: TaskType) -> frozenset[str]:
    """Return the constructor parameter names the task's estimator accepts."""
    names = inspect.signature(estimator_class(task_type).__init__).parameters
    return frozenset(names) - {"self"}


def build_estimator(task_type: TaskType, params: dict[str, Any]) -> Any:
    """Construct the task's estimator, rejecting parameters it would not honour."""
    unknown = sorted(set(params) - accepted_params(task_type))
    if unknown:
        raise ValueError(f"Parameters not supported by the {task_type} estimator: {unknown}")
    return estimator_class(task_type)(**params)


# ---------------------------------------------------------------- forecast scoring
def observed_steps(bundle: LoadedDatasetBundle, shape: tuple[int, int]) -> np.ndarray:
    """Which of the first forecast steps are real measurements (all of them unless the metadata has a mask).

    The masks are read as one timeline starting at the first training step, so a validation split carved from the
    end of the training part finds the training mask at its own forecast origin.
    """
    test_mask, start = bundle.metadata.get("test_observed_mask"), np.atleast_2d(bundle.y_train).shape[1]
    if test_mask is None:
        return np.ones(shape, dtype=bool)
    train_mask = bundle.metadata.get("train_observed_mask", np.ones((1, start), dtype=bool))
    timeline = np.concatenate([train_mask, test_mask], axis=1)
    return np.broadcast_to(timeline[:, start : start + shape[1]], shape)


def forecast_target(bundle: LoadedDatasetBundle, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """First `horizon` steps after the end of y_train, and the mask of those that may be scored."""
    y_te = np.atleast_2d(np.asarray(bundle.y_test, dtype=np.float64))
    target = y_te[:, : min(int(horizon), y_te.shape[1])]
    observed = observed_steps(bundle, target.shape)
    if not observed.any():
        raise ValueError(f"{bundle.name} has no observed value in the {target.shape[1]} forecast steps to score.")
    return target, observed


def _valid_prediction_time(
    bundle: LoadedDatasetBundle, target: np.ndarray, preds: np.ndarray, observed: np.ndarray, y_tr: np.ndarray
) -> float | None:
    """VPT, or None when it depends on what happened inside a gap (exact versus infinitely wrong forecasts there)."""
    best, worst = (
        compute_valid_prediction_time(
            np.where(observed, target, unknown), preds, y_tr, bundle.dt_sample, bundle.lyapunov_max
        )
        for unknown in (preds, np.inf)
    )
    return best if best == worst else None


def forecast_metrics(
    bundle: LoadedDatasetBundle, target: np.ndarray, preds: np.ndarray, observed: np.ndarray
) -> dict[str, float]:
    """NRMSE and sMAPE, plus MASE with a seasonality and VPT for chaotic systems; filled-in steps are left out."""
    y_tr = np.atleast_2d(np.asarray(bundle.y_train, dtype=np.float64))
    truth, forecast = target[observed], preds[observed]
    metrics = {
        "nrmse": compute_nrmse(truth, forecast, float(np.std(y_tr))),
        "smape": compute_smape(truth, forecast),
    }
    if bundle.seasonality is not None:
        mase = compute_mase(truth, forecast, y_tr, bundle.seasonality)
        if mase is not None:
            metrics["mase"] = mase
    if bundle.dt_sample is not None and bundle.lyapunov_max is not None:
        vpt = _valid_prediction_time(bundle, target, preds, observed, y_tr)
        if vpt is not None:
            metrics["vpt_lyapunov"] = vpt
    return metrics


def primary_metric(task_type: TaskType, metrics: dict[str, float] | None = None) -> str:
    """Accuracy for classification; MASE when it exists, otherwise NRMSE, for forecasting."""
    if task_type == "classification":
        return "accuracy"
    return "mase" if metrics is not None and "mase" in metrics else "nrmse"


def _stream(est: Any, bundle: LoadedDatasetBundle) -> tuple[dict[str, np.ndarray] | None, str | None]:
    task = est.config_.task
    if task.protocol != "B" and task.forecast_mode != "adaptive":
        return None, None
    try:
        return est.predict_adaptive(np.atleast_2d(np.asarray(bundle.y_test, dtype=np.float64))), None
    except ValueError as exc:  # The forecast itself is still valid, so report this next to it.
        return None, str(exc)


def evaluate_fitted(est: Any, bundle: LoadedDatasetBundle) -> dict[str, Any]:
    """Score a fitted (or reloaded) estimator on the bundle's test split."""
    if est.config_.task.type != bundle.task_type:
        raise ValueError(
            f"Model task {est.config_.task.type!r} does not match dataset task {bundle.task_type!r}."
        )
    if bundle.task_type == "classification":
        tau = None
        if est.config_.strategy.name in EARLY_EXIT_STRATEGIES:
            preds, tau = est.predict_early(bundle.X_test)
        else:
            preds = est.predict(bundle.X_test)
        target = np.asarray(bundle.y_test)
        metrics = compute_classification_metrics(target, np.asarray(preds))
        return {"metrics": metrics, "predictions": np.asarray(preds), "targets": target, "tau": tau}
    target, observed = forecast_target(bundle, est.config_.task.horizon)
    preds = np.asarray(est.predict(fh=range(1, target.shape[1] + 1)), dtype=np.float64)
    stream, stream_error = _stream(est, bundle)
    return {
        "metrics": forecast_metrics(bundle, target, preds, observed),
        "predictions": preds,
        "targets": target,
        "stream": stream,
        "stream_error": stream_error,
    }


def fit_and_score(
    bundle: LoadedDatasetBundle, params: dict[str, Any], *, observers: Sequence[Any] = (), circuit: Any = None,
    after_fit: Callable[[Any], None] | None = None,
) -> tuple[Any, dict[str, Any], float]:
    """Fit on the training split and score on the test split; return (estimator, scores, seconds).

    `after_fit` runs between the two (it is not timed), for example to save the model before streaming evaluation
    adapts it to the test data.
    """
    est = build_estimator(bundle.task_type, params)
    t0 = time.perf_counter()
    if bundle.task_type == "classification":
        est.fit(bundle.X_train, bundle.y_train, circuit=circuit, observers=observers)
    else:
        forecast_target(bundle, est.horizon)  # Fails before training if nothing can be scored.
        est.fit(bundle.y_train, circuit=circuit, observers=observers)
    fit_s = time.perf_counter() - t0
    if after_fit is not None:
        after_fit(est)
    t1 = time.perf_counter()
    scored = evaluate_fitted(est, bundle)
    return est, scored, fit_s + time.perf_counter() - t1
