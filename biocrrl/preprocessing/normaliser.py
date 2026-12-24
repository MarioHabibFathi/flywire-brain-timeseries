"""Temporal normalisation, missing-data imputation, and forecast scaling."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch


def _parse_channel_mask(
    channel_is_mask: np.ndarray | None,
    d_channels: int,
) -> np.ndarray | None:
    if channel_is_mask is None:
        return None
    mask = np.asarray(channel_is_mask, dtype=bool)
    if mask.shape != (d_channels,):
        raise ValueError(
            f"channel_is_mask must have shape ({d_channels},), got {mask.shape}."
        )
    return mask


def _extract_collection(X: Any) -> tuple[list[np.ndarray], bool]:
    """Convert supported inputs to a list of (D, T_i) arrays and fixed-array flag."""
    if isinstance(X, torch.Tensor):
        X = X.detach().cpu().numpy()

    if isinstance(X, np.ndarray):
        if X.ndim == 3:
            if min(X.shape) < 1:
                raise ValueError(f"3D input must be non-empty, got shape {X.shape}.")
            return [X[i] for i in range(X.shape[0])], True
        if X.ndim == 2:
            if min(X.shape) < 1:
                raise ValueError(f"2D input must be non-empty, got shape {X.shape}.")
            return [X[i : i + 1] for i in range(X.shape[0])], True
        raise ValueError(f"Expected 2D (M, T) or 3D (M, D, T) ndarray, got {X.ndim}D.")

    if isinstance(X, Sequence) and not isinstance(X, (str, bytes, bytearray)):
        if len(X) == 0:
            raise ValueError("Input sequence cannot be empty.")
        out: list[np.ndarray] = []
        expected_d: int | None = None
        for idx, item in enumerate(X):
            arr = (
                item.detach().cpu().numpy()
                if isinstance(item, torch.Tensor)
                else np.asarray(item)
            )
            if arr.ndim == 1:
                arr = arr[np.newaxis, :]
            elif arr.ndim != 2:
                raise ValueError(
                    f"Item {idx} must be 1D (T_i,) or 2D (D, T_i), got {arr.ndim}D."
                )
            d_i, t_i = arr.shape
            if d_i < 1 or t_i < 1:
                raise ValueError(f"Item {idx} has invalid shape {arr.shape}.")
            if expected_d is None:
                expected_d = d_i
            elif d_i != expected_d:
                raise ValueError(
                    f"Inconsistent channels at item {idx}: expected {expected_d}, got {d_i}."
                )
            out.append(arr)
        return out, False

    raise ValueError(f"Unsupported input collection type: {type(X).__name__}.")


def normalize_input_collection(X: Any) -> list[np.ndarray]:
    """Standardize 3D (M, D, T), 2D (M, T), or sequence inputs to [(D, T_i), ...]."""
    items, _ = _extract_collection(X)
    return [np.asarray(arr) for arr in items]


def impute_missing_temporal(
    X: np.ndarray | Sequence[np.ndarray],
    append_observed_mask: bool = False,
) -> tuple[np.ndarray | list[np.ndarray], np.ndarray | None]:
    """Linearly interpolate missing/non-finite entries strictly along time (axis=-1).

    Leading and trailing NaNs use nearest finite edge values; all-NaN/inf
    channels are filled with 0.0. When ``append_observed_mask=True``, binary
    ``{0.0, 1.0}`` observation mask channels are appended along channels.
    """
    items, is_fixed_ndarray = _extract_collection(X)
    d_channels = items[0].shape[0]
    out_items: list[np.ndarray] = []

    for arr in items:
        out_dtype = np.float64 if arr.dtype == np.float64 else np.float32
        vals = np.asarray(arr, dtype=np.float64)
        finite_mask = np.isfinite(vals)
        imputed = np.empty(vals.shape, dtype=out_dtype)
        time_idx = np.arange(vals.shape[1])

        for d in range(d_channels):
            row_finite = finite_mask[d]
            if row_finite.all():
                imputed[d] = vals[d].astype(out_dtype, copy=False)
            elif not row_finite.any():
                imputed[d] = 0.0
            else:
                imputed[d] = np.interp(
                    time_idx, time_idx[row_finite], vals[d, row_finite]
                ).astype(out_dtype)

        if append_observed_mask:
            out_items.append(
                np.concatenate([imputed, finite_mask.astype(out_dtype)], axis=0)
            )
        else:
            out_items.append(imputed)

    channel_is_mask = (
        np.concatenate(
            [np.zeros(d_channels, dtype=bool), np.ones(d_channels, dtype=bool)]
        )
        if append_observed_mask
        else np.zeros(d_channels, dtype=bool)
    )
    result: np.ndarray | list[np.ndarray] = (
        np.stack(out_items, axis=0) if is_fixed_ndarray else out_items
    )
    return result, channel_is_mask


def znormalise_series(
    X: np.ndarray | Sequence[np.ndarray],
    channel_is_mask: np.ndarray | None = None,
    eps: float = 1e-8,
) -> np.ndarray | list[np.ndarray]:
    """Per-case, per-channel temporal z-normalisation strictly along axis=-1.

    Mean and std (ddof=0) are computed in float64 and returned as float32.
    Channels marked True in ``channel_is_mask`` are left untouched.
    """
    items, is_fixed_ndarray = _extract_collection(X)
    mask_flags = _parse_channel_mask(channel_is_mask, items[0].shape[0])
    non_mask: slice | np.ndarray = slice(None) if mask_flags is None else ~mask_flags

    out_items: list[np.ndarray] = []
    for arr in items:
        arr64 = np.asarray(arr, dtype=np.float64)
        out = arr64.astype(np.float32)
        sub = arr64[non_mask]
        if sub.size > 0:
            mean = np.mean(sub, axis=-1, keepdims=True)
            std = np.std(sub, axis=-1, ddof=0, keepdims=True)
            out[non_mask] = ((sub - mean) / (std + eps)).astype(np.float32)
        out_items.append(out)

    return np.stack(out_items, axis=0) if is_fixed_ndarray else out_items


class ForecastStandardScaler:
    """Train-only per-channel standardizer for forecasting targets/covariates.

    Supports canonical channel-first arrays ``(D, T)`` / ``(M, D, T)`` (with
    ``time_axis=-1``), variable-length sequences of ``(D, T_i)``, and
    time-first 2D ``(T, D)`` arrays when ``time_axis=0`` or via ``*_2d_td``.
    """

    def __init__(self, eps: float = 1e-8, time_axis: int = -1) -> None:
        if time_axis not in (-1, 0):
            raise ValueError(f"time_axis must be -1 or 0, got {time_axis}.")
        self.eps = float(eps)
        self.time_axis = time_axis
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.channel_is_mask_: np.ndarray | None = None
        self.n_channels_: int | None = None

    def _to_channel_time_list(
        self,
        X: np.ndarray | Sequence[np.ndarray],
        *,
        force_td: bool = False,
    ) -> tuple[list[np.ndarray], str]:
        if isinstance(X, torch.Tensor):
            X = X.detach().cpu().numpy()

        if isinstance(X, np.ndarray):
            if X.ndim not in (1, 2, 3) or min(X.shape) < 1:
                raise ValueError(f"Expected non-empty 1D-3D ndarray, got shape {X.shape}.")
            td = force_td or self.time_axis == 0
            if X.ndim == 1:
                return [X[np.newaxis, :]], "1d"
            if X.ndim == 2:
                return ([X.T], "2d_td") if td else ([X], "2d_dt")
            if td:
                return [X[i].T for i in range(X.shape[0])], "3d_mtd"
            return [X[i] for i in range(X.shape[0])], "3d_mdt"

        items, _ = _extract_collection(X)
        return items, "seq"

    def fit(
        self,
        X: np.ndarray | Sequence[np.ndarray],
        channel_is_mask: np.ndarray | None = None,
    ) -> ForecastStandardScaler:
        """Fit per-channel mean and std strictly on training data in float64."""
        items, _ = self._to_channel_time_list(X)
        d_channels = items[0].shape[0]
        parsed_mask = _parse_channel_mask(channel_is_mask, d_channels)
        mask_flags = parsed_mask if parsed_mask is not None else np.zeros(d_channels, dtype=bool)

        stacked = np.concatenate(
            [np.asarray(arr, dtype=np.float64) for arr in items], axis=1
        )
        mean = np.mean(stacked, axis=1)
        std = np.std(stacked, axis=1, ddof=0)
        scale = std + self.eps
        mean[mask_flags], std[mask_flags], scale[mask_flags] = 0.0, 1.0, 1.0

        self.mean_, self.std_, self.scale_ = mean, std, scale
        self.channel_is_mask_, self.n_channels_ = mask_flags, d_channels
        return self

    def _apply(
        self,
        X: np.ndarray | Sequence[np.ndarray],
        *,
        inverse: bool,
        force_td: bool = False,
    ) -> np.ndarray | list[np.ndarray]:
        if self.mean_ is None or self.scale_ is None or self.n_channels_ is None:
            raise RuntimeError("ForecastStandardScaler must be fitted before use.")

        items, layout = self._to_channel_time_list(X, force_td=force_td)
        out_items: list[np.ndarray] = []
        mean_col = self.mean_[:, np.newaxis]
        scale_col = self.scale_[:, np.newaxis]

        for idx, arr in enumerate(items):
            if arr.shape[0] != self.n_channels_:
                raise ValueError(
                    f"Channel mismatch at index {idx}: expected {self.n_channels_}, got {arr.shape[0]}."
                )
            out_dtype = np.float32 if arr.dtype == np.float32 else np.float64
            arr64 = np.asarray(arr, dtype=np.float64)
            scaled = arr64 * scale_col + mean_col if inverse else (arr64 - mean_col) / scale_col
            out_items.append(scaled.astype(out_dtype, copy=False))

        layout_map = {
            "1d": lambda: out_items[0][0],
            "2d_dt": lambda: out_items[0],
            "2d_td": lambda: out_items[0].T,
            "3d_mdt": lambda: np.stack(out_items, axis=0),
            "3d_mtd": lambda: np.stack([a.T for a in out_items], axis=0),
        }
        return layout_map[layout]() if layout in layout_map else out_items

    def transform(
        self, X: np.ndarray | Sequence[np.ndarray]
    ) -> np.ndarray | list[np.ndarray]:
        """Standardize series using fitted per-channel training statistics."""
        return self._apply(X, inverse=False)

    def inverse_transform(
        self, X: np.ndarray | Sequence[np.ndarray]
    ) -> np.ndarray | list[np.ndarray]:
        """Restore standardized series back to original physical scale."""
        return self._apply(X, inverse=True)

    def fit_transform(
        self,
        X: np.ndarray | Sequence[np.ndarray],
        channel_is_mask: np.ndarray | None = None,
    ) -> np.ndarray | list[np.ndarray]:
        """Fit on X and immediately return transformed values."""
        return self.fit(X, channel_is_mask=channel_is_mask).transform(X)

    def _as_2d(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D (T, D) array, got {arr.ndim}D.")
        return arr

    def fit_2d_td(
        self, X: np.ndarray, channel_is_mask: np.ndarray | None = None
    ) -> ForecastStandardScaler:
        """Convenience fit for 2D time-first (T, D) forecasting arrays."""
        return self.fit(self._as_2d(X).T, channel_is_mask=channel_is_mask)

    def transform_2d_td(self, X: np.ndarray) -> np.ndarray:
        """Convenience transform for 2D time-first (T, D) forecasting arrays."""
        return np.asarray(self._apply(self._as_2d(X), inverse=False, force_td=True))

    def inverse_transform_2d_td(self, X: np.ndarray) -> np.ndarray:
        """Convenience inverse_transform for 2D time-first (T, D) arrays."""
        return np.asarray(self._apply(self._as_2d(X), inverse=True, force_td=True))
