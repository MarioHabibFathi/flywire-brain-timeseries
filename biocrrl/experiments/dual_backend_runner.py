"""Dual-backend PyTorch vs TensorFlow comparison runner with tracking (v14.4 §5, §10)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExtractedCircuit
from biocrrl.eval.metrics import (
    compute_classification_metrics,
    compute_nrmse,
    compute_smape,
)


@dataclass(frozen=True)
class DualBackendComparisonResult:
    """Side-by-side parity, metric, and runtime summary across backends."""

    task_type: Literal["classification", "forecasting"]
    pytorch_metrics: dict[str, float]
    tensorflow_metrics: dict[str, float]
    prediction_max_abs_diff: float
    agreement_rate: float
    pytorch_wall_time_s: float
    tensorflow_wall_time_s: float
    pytorch_diagnostics: dict[str, Any]
    tensorflow_diagnostics: dict[str, Any]
    tensorboard_dir: str
    mlflow_tracking_uri: str


def _resolve_backend_params(
    estimator_params: dict[str, Any],
    backend: Literal["pytorch", "tensorflow"],
    tracking: tuple[str, ...],
) -> dict[str, Any]:
    params = dict(estimator_params)
    params["backend"] = backend
    params["tracking"] = tuple(tracking)
    base_run_name = params.get("run_name")
    if isinstance(base_run_name, str) and base_run_name.strip():
        params["run_name"] = f"{base_run_name.strip()}_{backend}"
    return params


def _align_forecast_target(
    y_eval: np.ndarray,
    pred_shape: tuple[int, ...],
) -> np.ndarray:
    arr = np.asarray(y_eval, dtype=np.float64)
    if arr.shape == pred_shape:
        return arr
    if arr.size == int(np.prod(pred_shape)):
        return arr.reshape(pred_shape)
    # The forecast starts right after y_train, so it is compared with the first steps of the test series.
    horizon = pred_shape[-1]
    if arr.ndim == 1 and arr.shape[0] >= horizon:
        head = arr[:horizon]
        return np.broadcast_to(head, pred_shape).copy()
    if arr.ndim >= 2 and arr.shape[-1] >= horizon:
        head = arr[..., :horizon]
        if head.shape == pred_shape:
            return head
        if head.size == int(np.prod(pred_shape)):
            return head.reshape(pred_shape)
    raise ValueError(
        f"Cannot align evaluation target shape {arr.shape} to prediction shape {pred_shape}."
    )


def _run_classification_pair(
    pt_params: dict[str, Any],
    tf_params: dict[str, Any],
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    circuit: ExtractedCircuit | None,
) -> tuple[
    dict[str, float],
    dict[str, float],
    float,
    float,
    float,
    float,
    dict[str, Any],
    dict[str, Any],
]:
    from biocrrl.estimators import BioCRRLClassifier

    if X_train is None or y_train is None:
        raise ValueError("Classification comparison requires non-None X_train and y_train.")
    eval_x = X_test if X_test is not None else X_train
    eval_y = np.asarray(y_test if y_test is not None else y_train)

    t0 = time.perf_counter()
    clf_pt = BioCRRLClassifier(**pt_params).fit(X_train, y_train, circuit=circuit)
    pred_pt = np.asarray(clf_pt.predict(eval_x))
    proba_pt = np.asarray(clf_pt.predict_proba(eval_x), dtype=np.float64)
    pt_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    clf_tf = BioCRRLClassifier(**tf_params).fit(X_train, y_train, circuit=circuit)
    pred_tf = np.asarray(clf_tf.predict(eval_x))
    proba_tf = np.asarray(clf_tf.predict_proba(eval_x), dtype=np.float64)
    tf_time = time.perf_counter() - t1

    pt_metrics = compute_classification_metrics(eval_y, pred_pt)
    tf_metrics = compute_classification_metrics(eval_y, pred_tf)
    max_diff = float(np.max(np.abs(proba_pt - proba_tf))) if proba_pt.size else 0.0
    agree = float(np.mean(pred_pt == pred_tf)) if pred_pt.size else 1.0
    return (
        pt_metrics,
        tf_metrics,
        max_diff,
        agree,
        pt_time,
        tf_time,
        dict(getattr(clf_pt, "diagnostics_", {})),
        dict(getattr(clf_tf, "diagnostics_", {})),
    )


def _run_forecasting_pair(
    pt_params: dict[str, Any],
    tf_params: dict[str, Any],
    X_train: Any,
    y_train: Any,
    y_test: Any,
    fh: Sequence[int] | None,
    y_context: np.ndarray | None,
    circuit: ExtractedCircuit | None,
) -> tuple[
    dict[str, float],
    dict[str, float],
    float,
    float,
    float,
    float,
    dict[str, Any],
    dict[str, Any],
]:
    from biocrrl.estimators import BioCRRLForecaster

    if y_train is None:
        raise ValueError("Forecasting comparison requires non-None y_train.")
    y_tr_arr = np.asarray(y_train, dtype=np.float64)
    sigma_train = float(np.std(y_tr_arr))

    t0 = time.perf_counter()
    fc_pt = BioCRRLForecaster(**pt_params).fit(y_train, X=X_train, circuit=circuit)
    pred_pt = np.asarray(fc_pt.predict(fh=fh, y_context=y_context), dtype=np.float64)
    pt_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    fc_tf = BioCRRLForecaster(**tf_params).fit(y_train, X=X_train, circuit=circuit)
    pred_tf = np.asarray(fc_tf.predict(fh=fh, y_context=y_context), dtype=np.float64)
    tf_time = time.perf_counter() - t1

    raw_target = np.asarray(y_test, dtype=np.float64) if y_test is not None else y_tr_arr
    eval_y = _align_forecast_target(raw_target, pred_pt.shape)

    pt_metrics = {
        "nrmse": compute_nrmse(eval_y, pred_pt, sigma_train),
        "smape": compute_smape(eval_y, pred_pt),
    }
    tf_metrics = {
        "nrmse": compute_nrmse(eval_y, pred_tf, sigma_train),
        "smape": compute_smape(eval_y, pred_tf),
    }
    max_diff = float(np.max(np.abs(pred_pt - pred_tf))) if pred_pt.size else 0.0
    agree = (
        float(np.mean(np.isclose(pred_pt, pred_tf, atol=1e-4, rtol=1e-4)))
        if pred_pt.size
        else 1.0
    )
    return (
        pt_metrics,
        tf_metrics,
        max_diff,
        agree,
        pt_time,
        tf_time,
        dict(getattr(fc_pt, "diagnostics_", {})),
        dict(getattr(fc_tf, "diagnostics_", {})),
    )


def run_dual_backend_comparison(
    *,
    task_type: Literal["classification", "forecasting"] = "classification",
    X_train: Any = None,
    y_train: Any = None,
    X_test: Any = None,
    y_test: Any = None,
    fh: Sequence[int] | None = None,
    y_context: np.ndarray | None = None,
    circuit: ExtractedCircuit | None = None,
    tracking: tuple[str, ...] = ("tensorboard", "mlflow"),
    **estimator_params: Any,
) -> DualBackendComparisonResult:
    """Train and evaluate identical PyTorch and TensorFlow estimators side-by-side.

    y_context (forecasting only) is an observed (D, T) history to forecast from; by default the
    forecast starts at the end of y_train. X_test is used for classification only.
    """
    if task_type not in ("classification", "forecasting"):
        raise ValueError(f"Unsupported task_type {task_type!r}.")

    pt_params = _resolve_backend_params(estimator_params, "pytorch", tracking)
    tf_params = _resolve_backend_params(estimator_params, "tensorflow", tracking)
    cfg_preview = BioCRRLConfig.from_flat_params(task_type=task_type, **pt_params)

    if task_type == "classification":
        out = _run_classification_pair(
            pt_params, tf_params, X_train, y_train, X_test, y_test, circuit
        )
    else:
        out = _run_forecasting_pair(
            pt_params, tf_params, X_train, y_train, y_test, fh, y_context, circuit
        )

    pt_m, tf_m, max_diff, agree, pt_t, tf_t, pt_diag, tf_diag = out
    return DualBackendComparisonResult(
        task_type=task_type,
        pytorch_metrics=pt_m,
        tensorflow_metrics=tf_m,
        prediction_max_abs_diff=max_diff,
        agreement_rate=agree,
        pytorch_wall_time_s=pt_t,
        tensorflow_wall_time_s=tf_t,
        pytorch_diagnostics=pt_diag,
        tensorflow_diagnostics=tf_diag,
        tensorboard_dir=cfg_preview.tracking_config.tensorboard_dir,
        mlflow_tracking_uri=cfg_preview.tracking_config.mlflow_tracking_uri,
    )
