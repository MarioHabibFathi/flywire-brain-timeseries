"""Native zero-aeon Monash Forecasting Archive (.tsf) parser with MASE zero-denominator detection."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from biocrrl.core import DataCorruptionError

_HTML_CORRUPTION_MARKERS: tuple[bytes, ...] = (
    b"<!doctype",
    b"<html",
    b"<script",
    b"404 not found",
)

_MISSING_TOKENS = frozenset({"", "?", "NaN", "nan", "NAN"})

MONASH_OFFICIAL_SPECS: dict[str, tuple[int, int]] = {
    "nn5_daily": (56, 7),
    "nn5_weekly": (8, 52),
    "m4_hourly": (48, 24),
    "m4_daily": (14, 7),
    "m4_weekly": (13, 52),
    "m4_monthly": (18, 12),
    "m4_quarterly": (8, 4),
    "m4_yearly": (6, 1),
    "electricity_hourly": (168, 24),
    "traffic_hourly": (168, 24),
    "solar_10_minutes": (144, 144),
    "australian_electricity_demand": (336, 48),
    "weather": (30, 7),
    "fred_md": (12, 12),
    "hospital": (12, 12),
    "tourism_monthly": (24, 12),
    "tourism_quarterly": (8, 4),
    "tourism_yearly": (4, 1),
    "cif_2016": (12, 12),
    "pedestrian_counts": (24, 24),
    "kdd_cup_2018": (168, 24),
}

_FREQUENCY_SEASONALITY_MAP: dict[str, int] = {
    "hourly": 24,
    "daily": 7,
    "weekly": 52,
    "monthly": 12,
    "quarterly": 4,
    "yearly": 1,
    "minutely": 60,
    "half_hourly": 48,
    "10_minutes": 144,
}


@dataclass(frozen=True)
class MonashSeriesRecord:
    """Single univariate series split into finite float64 train/test parts of shape (1, T).

    The masks are False where the file had no value. Those test steps hold a filled-in value and must not be scored.
    """

    series_id: str
    y_train: np.ndarray
    y_test: np.ndarray
    attributes: dict[str, str]
    mase_denom_zero: bool
    train_observed_mask: np.ndarray
    test_observed_mask: np.ndarray


@dataclass(frozen=True)
class MonashForecastDataset:
    """Immutable Monash Forecasting Archive dataset container."""

    name: str
    horizon: int
    seasonality: int
    frequency: str
    series: tuple[MonashSeriesRecord, ...]
    excluded_zero_denom_ids: tuple[str, ...]
    manifest: dict[str, Any]


def _validate_tsf_bytes(path: Path) -> tuple[str, str]:
    if not path.is_file():
        raise DataCorruptionError(f"Monash .tsf file does not exist: {path}")
    raw = path.read_bytes()
    if not raw:
        raise DataCorruptionError(f"Monash .tsf file is empty: {path}")
    if b"\x00" in raw:
        raise DataCorruptionError(f"Binary null byte detected in Monash .tsf file: {path}")
    raw_lower = raw.lower()
    for marker in _HTML_CORRUPTION_MARKERS:
        if marker in raw_lower:
            raise DataCorruptionError(f"HTML/error payload marker {marker!r} detected in {path}")
    sha256 = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DataCorruptionError(f"Invalid UTF-8 encoding in {path}") from exc
    return sha256, text


def _lookup_spec(name: str) -> tuple[int, int] | None:
    low = name.lower()
    if low in MONASH_OFFICIAL_SPECS:
        return MONASH_OFFICIAL_SPECS[low]
    trimmed = low.removesuffix("_dataset")
    return MONASH_OFFICIAL_SPECS.get(trimmed)


def _parse_series_values(values_str: str, path: Path) -> np.ndarray:
    """Raw float64 values, NaN where missing. Blank cells are missing; one trailing comma is only formatting."""
    if not values_str.strip():
        raise DataCorruptionError(f"Empty series values in {path}")
    tokens = [tok.strip() for tok in values_str.strip().removesuffix(",").split(",")]
    parsed = np.empty(len(tokens), dtype=np.float64)
    for idx, tok in enumerate(tokens):
        if tok in _MISSING_TOKENS:
            parsed[idx] = np.nan
        else:
            try:
                parsed[idx] = float(tok)
            except ValueError as exc:
                raise DataCorruptionError(f"Invalid float token '{tok}' in {path}") from exc
    parsed[np.isinf(parsed)] = np.nan
    if np.isnan(parsed).all():
        raise DataCorruptionError(f"Series contains only missing values in {path}")
    return parsed


def _impute_train(raw_train: np.ndarray) -> np.ndarray:
    """Interpolate gaps between known training values, hold the edges, and use 0.0 if none is known."""
    known = np.flatnonzero(~np.isnan(raw_train))
    if known.size == 0:
        return np.zeros_like(raw_train)
    return np.interp(np.arange(raw_train.size), known, raw_train[known])


def hold_last_value(values: np.ndarray, initial: float) -> np.ndarray:
    """Replace each NaN of a 1D array by the last known value before it, starting from initial."""
    padded = np.concatenate(([initial], values))
    last_known = np.maximum.accumulate(np.where(np.isnan(padded), 0, np.arange(padded.size)))
    return padded[last_known][1:]


def _is_mase_denominator_zero(y_train: np.ndarray, seasonality: int) -> bool:
    """Whether the seasonal-naive error of the imputed training part (the one MASE divides by) is zero or undefined."""
    if y_train.size <= seasonality:
        return True
    return float(np.mean(np.abs(y_train[seasonality:] - y_train[:-seasonality]))) < 1e-12


def _build_record(
    series_id: str, attributes: dict[str, str], raw: np.ndarray, horizon: int, seasonality: int
) -> MonashSeriesRecord:
    """Split first, then fill each part from its own past, so that no test value can reach the training part."""
    raw_train, raw_test = raw[:-horizon], raw[-horizon:]
    y_train = _impute_train(raw_train)
    train_observed = ~np.isnan(raw_train)
    return MonashSeriesRecord(
        series_id=series_id,
        y_train=y_train[None, :],
        y_test=hold_last_value(raw_test, y_train[-1])[None, :],
        attributes=attributes,
        mase_denom_zero=not train_observed.any() or _is_mase_denominator_zero(y_train, seasonality),
        train_observed_mask=train_observed[None, :],
        test_observed_mask=~np.isnan(raw_test)[None, :],
    )


def _parse_row_attributes(
    attr_prefix: str,
    attr_specs: list[tuple[str, str]],
    row_index: int,
) -> tuple[dict[str, str], str]:
    if not attr_prefix:
        return {}, f"series_{row_index}"
    if len(attr_specs) == 1:
        attr_vals = [attr_prefix]
    elif len(attr_specs) > 1:
        attr_vals = attr_prefix.split(":", len(attr_specs) - 1)
    else:
        attr_vals = attr_prefix.split(":")

    attributes: dict[str, str] = {}
    for idx, val in enumerate(attr_vals):
        key = attr_specs[idx][0] if idx < len(attr_specs) else f"attr_{idx}"
        attributes[key] = val.strip()

    for candidate in ("series_name", "series_id", "id", "name"):
        if attributes.get(candidate):
            return attributes, attributes[candidate]
    return attributes, attr_vals[0].strip() or f"series_{row_index}"


def parse_monash_tsf(
    tsf_path: str | Path,
    dataset_name: str | None = None,
    horizon: int | None = None,
    seasonality: int | None = None,
) -> MonashForecastDataset:
    """Parse a Monash .tsf dataset natively and flag zero-MASE-denominator series."""
    path = Path(tsf_path)
    sha256, text = _validate_tsf_bytes(path)
    lines = text.splitlines()

    attr_specs: list[tuple[str, str]] = []
    frequency = "unknown"
    header_horizon: int | None = None
    relation_name: str | None = None
    header_flags: dict[str, bool] = {}
    data_start = -1

    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        low = stripped.lower()
        if low == "@data":
            data_start = idx + 1
            break
        if not stripped.startswith("@"):
            continue
        parts = stripped.split()
        directive = parts[0].lower()
        args = parts[1:]
        if directive == "@attribute" and len(args) >= 2:
            attr_specs.append((args[0], args[1]))
        elif directive == "@frequency" and args:
            frequency = args[0].strip().lower()
        elif directive == "@horizon" and args:
            try:
                header_horizon = int(args[0])
            except ValueError as exc:
                raise DataCorruptionError(f"Invalid @horizon '{args[0]}' in {path}") from exc
        elif directive == "@relation" and args:
            relation_name = " ".join(args)
        elif directive in {"@missing", "@equallength"} and args:
            header_flags[directive[1:]] = args[0].strip().lower() == "true"

    if data_start < 0:
        raise DataCorruptionError(f"Missing @data directive in Monash .tsf file: {path}")

    resolved_name = dataset_name or relation_name or path.stem
    spec = _lookup_spec(resolved_name)

    resolved_horizon = horizon if horizon is not None else header_horizon
    if resolved_horizon is None and spec is not None:
        resolved_horizon = spec[0]
    if resolved_horizon is None:
        raise ValueError(f"Unknown forecast horizon for Monash dataset '{resolved_name}'.")
    if resolved_horizon < 1:
        raise ValueError(f"Forecast horizon must be >= 1, got {resolved_horizon}.")

    if seasonality is not None:
        resolved_seasonality = seasonality
    elif spec is not None:
        resolved_seasonality = spec[1]
    else:
        resolved_seasonality = _FREQUENCY_SEASONALITY_MAP.get(frequency, 1)
    if resolved_seasonality < 1:
        raise ValueError(f"Seasonality must be >= 1, got {resolved_seasonality}.")

    records: list[MonashSeriesRecord] = []
    excluded_ids: list[str] = []
    any_missing = False

    for row_idx, raw_line in enumerate(lines[data_start:]):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" in stripped:
            attr_prefix, values_str = stripped.rsplit(":", 1)
        else:
            attr_prefix, values_str = "", stripped

        attributes, series_id = _parse_row_attributes(attr_prefix, attr_specs, row_idx)
        vals = _parse_series_values(values_str, path)
        any_missing = any_missing or bool(np.isnan(vals).any())

        if vals.shape[0] <= resolved_horizon:
            raise DataCorruptionError(
                f"Series '{series_id}' length {vals.shape[0]} <= horizon {resolved_horizon} in {path}"
            )

        record = _build_record(series_id, attributes, vals, resolved_horizon, resolved_seasonality)
        if record.mase_denom_zero:
            excluded_ids.append(series_id)
        records.append(record)

    if not records:
        raise DataCorruptionError(f"No series parsed from Monash .tsf file: {path}")

    manifest: dict[str, Any] = {
        "sha256": sha256,
        "n_series": len(records),
        "n_excluded_zero_denom": len(excluded_ids),
        "horizon": resolved_horizon,
        "seasonality": resolved_seasonality,
        "frequency": frequency,
        "has_missing": any_missing,
        **header_flags,
    }
    return MonashForecastDataset(
        name=resolved_name,
        horizon=resolved_horizon,
        seasonality=resolved_seasonality,
        frequency=frequency,
        series=tuple(records),
        excluded_zero_denom_ids=tuple(excluded_ids),
        manifest=manifest,
    )
