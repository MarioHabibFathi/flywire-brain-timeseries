"""Classic per-series forecasting baselines (a Strategy registry), scored exactly like the model (v14.5 S3)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from biocrrl.experiments.benchmark_data import LoadedDatasetBundle
from biocrrl.experiments.scoring import forecast_metrics

ForecastRule = Callable[[np.ndarray, int, int | None], np.ndarray]  # (y_train (D, T), horizon, season) -> (D, H)
SES_ALPHAS = (0.05, *np.round(np.arange(0.1, 0.91, 0.1), 2).tolist(), 0.95)


def _naive(y: np.ndarray, h: int, _: int | None) -> np.ndarray:
    return np.repeat(y[:, -1:], h, axis=1)


def _seasonal_naive(y: np.ndarray, h: int, m: int | None) -> np.ndarray:
    """y_hat(T + k) = y(T + k - m * ceil(k / m)): the matching step of the last full season."""
    assert m is not None
    k = np.arange(1, h + 1)
    return y[:, y.shape[1] - 1 + k - m * np.ceil(k / m).astype(int)]


def _drift(y: np.ndarray, h: int, _: int | None) -> np.ndarray:
    slope = (y[:, -1:] - y[:, :1]) / max(1, y.shape[1] - 1)
    return y[:, -1:] + slope * np.arange(1, h + 1)


def _mean(y: np.ndarray, h: int, _: int | None) -> np.ndarray:
    return np.repeat(y.mean(axis=1, keepdims=True), h, axis=1)


def ses_levels(y: np.ndarray, alpha: float) -> np.ndarray:
    """Smoothed level l(t) = alpha * y(t) + (1 - alpha) * l(t - 1) with l(1) = y(1), for every channel."""
    return lfilter([alpha], [1.0, alpha - 1.0], y, axis=1, zi=((1.0 - alpha) * y[:, :1]))[0]


def _ses(y: np.ndarray, h: int, _: int | None) -> np.ndarray:
    """Flat forecast at the last level; alpha (per channel) minimises the one-step training squared error."""
    levels = np.stack([ses_levels(y, a) for a in SES_ALPHAS])  # (A, D, T)
    sse = ((y[None, :, 1:] - levels[:, :, :-1]) ** 2).sum(axis=2) if y.shape[1] > 1 else np.zeros(levels.shape[:2])
    best = np.argmin(sse, axis=0)
    return np.repeat(levels[best, np.arange(y.shape[0]), -1][:, None], h, axis=1)


@dataclass(frozen=True)
class ClassicBaseline:
    label: str
    forecast: ForecastRule
    needs_season: bool = False


CLASSIC_FORECAST_BASELINES: tuple[ClassicBaseline, ...] = (
    ClassicBaseline("Naive (last value)", _naive),
    ClassicBaseline("Seasonal naive", _seasonal_naive, needs_season=True),
    ClassicBaseline("Drift (linear extrapolation)", _drift),
    ClassicBaseline("Historical mean", _mean),
    ClassicBaseline("Simple exponential smoothing (SES)", _ses),
)


def compute_classic_forecast_baselines(
    bundle: LoadedDatasetBundle, target: np.ndarray, observed: np.ndarray
) -> dict[str, dict[str, float]]:
    """{baseline: metrics} on the same target and observed steps as the model, with the same metric code.

    Seasonal naive is left out without a seasonality above 1 or a full season of training data.
    """
    y = np.atleast_2d(np.asarray(bundle.y_train, dtype=np.float64))
    m = bundle.seasonality if bundle.seasonality and bundle.seasonality > 1 else None
    out: dict[str, dict[str, float]] = {}
    for rule in CLASSIC_FORECAST_BASELINES:
        if rule.needs_season and (m is None or y.shape[1] < m):
            continue
        preds = rule.forecast(y, target.shape[1], m).reshape(target.shape)
        out[rule.label] = forecast_metrics(bundle, target, preds, observed)
    return out
