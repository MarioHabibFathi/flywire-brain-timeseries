"""Causal imputation and running z-normalisation for early-stopping classification.

A stopping policy may only see what was observed before it acts, so S1 and S3 use this in
place of the full-length ``impute_missing_temporal`` + ``znormalise_series`` pair.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from biocrrl.preprocessing.batching import compute_safe_washout
from biocrrl.preprocessing.normaliser import normalize_input_collection, znormalise_series


def _causal_znormalise(values: np.ndarray, observed: np.ndarray, washout: int, eps: float) -> np.ndarray:
    """Forward-fill and z-normalise one (D, T) array using observations in [0, max(t, washout)] only."""
    d_channels, t_len = values.shape
    steps = np.arange(t_len)
    first_obs = np.argmax(observed, axis=1)
    anchor = np.where(observed.any(axis=1), values[np.arange(d_channels), first_obs], 0.0)[:, None]

    # Moments are accumulated relative to each channel's first observation. That keeps them accurate
    # under large offsets, and makes the variance of a constant prefix exactly zero.
    deviation = np.where(observed, values, anchor) - anchor
    stat_idx = np.maximum(steps, washout)
    count = np.maximum(np.cumsum(observed, axis=1), 1)[:, stat_idx]
    mean = np.cumsum(deviation, axis=1)[:, stat_idx] / count
    variance = np.cumsum(deviation**2, axis=1)[:, stat_idx] / count - mean**2
    std = np.sqrt(np.maximum(variance, 0.0))

    last_obs = np.maximum.accumulate(np.where(observed, steps, -1), axis=1)
    filled = np.take_along_axis(deviation, np.maximum(last_obs, 0), axis=1)
    return np.where(last_obs >= 0, (filled - mean) / (std + eps), 0.0)


def causal_normalise_series(
    X: Any, append_observed_mask: bool = False, eps: float = 1e-8
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return float32 (D, T_i) items normalised without future values, and the channel-is-mask flags.

    Step ``t`` uses the mean and std (ddof=0) of the values observed in ``[0, max(t, w)]`` with
    ``w = compute_safe_washout(T_i)``: the first decision is taken after frame ``w`` has been read.
    Missing values are forward-filled; before a channel's first observation the output is 0.
    Every step lies inside its own statistics window, so ``|z| <= sqrt(T_i)`` even after a constant prefix.
    """
    raw_items = normalize_input_collection(X)
    out_items: list[np.ndarray] = []
    for arr in raw_items:
        values = np.asarray(arr, dtype=np.float64)
        observed = np.isfinite(values)
        washout = int(compute_safe_washout(int(values.shape[1])))
        item = _causal_znormalise(values, observed, washout, eps).astype(np.float32)
        out_items.append(np.concatenate([item, observed.astype(np.float32)], axis=0) if append_observed_mask else item)
    channel_is_mask = np.arange(out_items[0].shape[0]) >= raw_items[0].shape[0]
    return out_items, channel_is_mask


def causal_impute_missing_temporal(
    X: Any, append_observed_mask: bool = False
) -> tuple[list[np.ndarray], np.ndarray]:
    """Fill gaps with the last observed value (leading gaps with the first one; empty channels with 0).

    Unlike ``impute_missing_temporal``, no value after a gap is used to fill it.
    """
    out_items: list[np.ndarray] = []
    for arr in normalize_input_collection(X):
        values = np.asarray(arr, dtype=np.float64)
        observed = np.isfinite(values)
        steps = np.arange(values.shape[1])
        first_obs = np.argmax(observed, axis=1)[:, None]
        last_obs = np.maximum.accumulate(np.where(observed, steps, -1), axis=1)
        source = np.where(last_obs >= 0, last_obs, first_obs)
        filled = np.where(observed.any(axis=1)[:, None], np.take_along_axis(values, source, axis=1), 0.0)
        out_items.append(np.concatenate([filled, observed], axis=0) if append_observed_mask else filled)
    n_channels = out_items[0].shape[0]
    channel_is_mask = np.arange(n_channels) >= (n_channels // 2 if append_observed_mask else n_channels)
    return out_items, channel_is_mask


def full_normalise_series(X: Any, append_observed_mask: bool = False) -> tuple[list[np.ndarray], np.ndarray]:
    """early_norm_mode="full": causal gap filling, then z-normalisation over each whole series.

    The mean and spread come from the full series, as in archives distributed already z-normalised, so it
    matches static readouts at tau = 1 but lets the scale of later values reach earlier decisions.
    """
    items, channel_is_mask = causal_impute_missing_temporal(X, append_observed_mask)
    return list(znormalise_series(items, channel_is_mask=channel_is_mask)), channel_is_mask


EARLY_NORMALISERS = {"causal": causal_normalise_series, "full": full_normalise_series}
