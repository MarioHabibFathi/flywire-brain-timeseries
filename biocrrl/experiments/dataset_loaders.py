"""Benchmark loaders shared by the workbench and headless batch runs: local archives, chaos, synthetic, Monash."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from biocrrl import data
from biocrrl.experiments.benchmark_data import DATA_DIR, LoadedDatasetBundle, forecast_bundle
from biocrrl.experiments.published_baselines import load_ucr_datasummary_baselines

AEON_CACHE = DATA_DIR / "aeon_cache"
MONASH_DIR = DATA_DIR / "monash"
UCR_ROOTS = (Path("F:/Stage/UCRArchive_2018"), DATA_DIR / "ucr")
Stamp = tuple[tuple[int, int], ...]


# ---------------------------------------------------------------- local UCR / UEA archives
def split_paths(root: str | Path, name: str, suffix: str) -> tuple[Path, Path]:
    folder = Path(root) / name
    return folder / f"{name}_TRAIN{suffix}", folder / f"{name}_TEST{suffix}"


def file_stamp(*paths: str | Path) -> Stamp:
    """(mtime, size) per file: a cheap cache key that changes when a file is replaced."""
    return tuple((s.st_mtime_ns, s.st_size) for s in (Path(p).stat() for p in paths))


@lru_cache(maxsize=1)
def ucr_reference() -> tuple[dict[str, data.UCRSummaryEntry], dict[str, dict[str, float]]]:
    """Official UCR summary rows and published 1-NN baseline accuracies."""
    return data.load_ucr_datasummary(), load_ucr_datasummary_baselines()


def locate_archive(name: str, roots: tuple[str | Path, ...]) -> tuple[Path, str] | None:
    """First (folder, suffix) that holds a TRAIN/TEST pair of `name`, as .tsv (UCR) or .ts (UEA / aeon)."""
    for root in roots:
        for suffix in (".tsv", ".ts"):
            if all(p.is_file() for p in split_paths(root, name, suffix)):
                return Path(root), suffix
    return None


def load_archive(*, root: str, name: str, suffix: str, stamp: Stamp = ()) -> LoadedDatasetBundle:
    """Load a local UCR (.tsv) or UEA (.ts) split; stamp only serves as a cache key."""
    loader = {".tsv": data.load_ucr_tsv_split, ".ts": data.load_uea_ts_split}[suffix]
    ds = loader(*split_paths(root, name, suffix), dataset_name=name)
    summary, baselines = ucr_reference()
    entry = summary.get(name)
    warnings = [f"{name} is not in the UCR summary; its sizes are unverified."] if suffix == ".tsv" and not entry else []
    # A UCR split is the official one when its sizes match the summary; archive .ts files are the official UEA splits.
    official = entry is None and suffix == ".ts" or (
        entry is not None and (entry.n_train, entry.n_test) == (len(ds.y_train), len(ds.y_test)))
    return LoadedDatasetBundle(
        name=name, task_type="classification", X_train=ds.X_train, y_train=ds.y_train, X_test=ds.X_test,
        y_test=ds.y_test, official_baselines=dict(baselines.get(name, {})) if official and entry else {},
        metadata={**ds.manifest, "source": "Archive", "warnings": warnings, "class_labels": ds.class_labels,
                  "official_split": official})


# ---------------------------------------------------------------- chaotic systems
@dataclass(frozen=True)
class ChaosSystem:
    generate: Callable[..., Any]
    protocol: str
    parameter: str = ""
    canonical: dict[str, Any] | None = None  # Settings for which the generator's Lyapunov exponent is valid.

    @property
    def stationary(self) -> float:
        """Value of the drifting parameter during training (warm-up)."""
        return float(next((v for k, v in (self.canonical or {}).items() if k.endswith("_stationary")), 0.0))


CHAOS_SYSTEMS: dict[str, ChaosSystem] = {
    "Mackey-Glass (Protocol A)": ChaosSystem(data.generate_mackey_glass, "A", "tau",
                                            {"tau_stationary": 17.0}),
    "Mackey-Glass (drifting tau, Protocol B)": ChaosSystem(
        data.generate_mackey_glass, "B", "tau", {"tau_stationary": 17.0, "tau_drift_range": (17.0, 30.0)}),
    "Lorenz-63 (Protocol A)": ChaosSystem(data.generate_lorenz63, "A", "rho", {"rho_stationary": 28.0}),
    "Lorenz-63 (drifting rho, Protocol B)": ChaosSystem(
        data.generate_lorenz63, "B", "rho", {"rho_stationary": 28.0, "rho_drift_range": (24.0, 32.0)}),
    "Lorenz-96 (Protocol A)": ChaosSystem(data.generate_lorenz96, "A", "forcing",
                                         {"forcing_stationary": 8.0, "dim": 8}),
}


def load_chaos(*, system: str, n_train: int, n_test: int, horizon: int, **params: Any) -> LoadedDatasetBundle:
    """Generate one gap-free trajectory and cut it exactly at the requested train length.

    `params` go to the generator (tau, rho, forcing, dimension, drift ranges). The Lyapunov exponent is only known
    for the canonical settings, so with other settings VPT is not reported.
    """
    spec, extra, warnings = CHAOS_SYSTEMS[system], {}, []
    settings = {**(spec.canonical or {}), **params}
    if spec.protocol == "A":
        ds = spec.generate(protocol="A", n_samples_a=n_train + n_test, **settings)
        path = np.concatenate([ds.u_train, ds.u_val, ds.u_test], axis=1)
    else:
        ds = spec.generate(protocol="B", n_warmup_b=n_train, n_stream_b=n_test, **settings)
        path, trace = np.concatenate([ds.u_warmup, ds.u_stream], axis=1), ds.drift_param_trace
        train_value = next(v for k, v in settings.items() if k.endswith("_stationary"))
        extra = {"drift": {"parameter": spec.parameter, "train": float(train_value), "stream_start": float(trace[0]),
                           "stream_min": float(trace.min()), "stream_max": float(trace.max())}}
    lyapunov = ds.lyapunov_max
    # Compared as numbers: settings read back from a batch file hold lists where the registry has tuples.
    if any(not np.array_equal(np.asarray(settings[k], float), np.asarray(v, float))
           for k, v in (spec.canonical or {}).items()):
        lyapunov = None
        warnings.append("Valid Prediction Time is not reported: the Lyapunov exponent is only known for the "
                        "canonical settings of this system.")
    return forecast_bundle(
        system.split(" (")[0], path[:, :n_train], path[:, n_train:], horizon, "Chaotic system",
        protocol=spec.protocol, warnings=warnings, extra={**extra, "chaos_settings": settings},
        dt_sample=ds.dt_sample, lyapunov_max=lyapunov)


# ---------------------------------------------------------------- synthetic classification
def class_counts(n: int, classes: int, imbalance: float) -> np.ndarray:
    """Share n samples geometrically so first/last class is close to imbalance and no class is empty."""
    if n < classes:
        raise ValueError(f"{n} samples cannot cover {classes} classes.")
    weights = float(imbalance) ** np.linspace(1.0, 0.0, classes)
    ideal = n * weights / weights.sum()
    counts = np.maximum(1, np.floor(ideal)).astype(np.int64)
    while counts.sum() < n:
        counts[np.argmax(ideal - counts)] += 1
    while counts.sum() > n:
        counts[np.argmax(np.where(counts > 1, counts - ideal, -np.inf))] -= 1
    return counts


def load_synthetic(
    *, n_train: int, n_test: int, length: int, channels: int, classes: int, imbalance: float, noise_std: float,
    seed: int,
) -> LoadedDatasetBundle:
    """Sinusoids whose frequency identifies the class, with phase jitter and additive noise."""
    rng, warnings = np.random.default_rng(seed), []
    t = np.arange(length) / length

    def split(n: int, part: str) -> tuple[np.ndarray, np.ndarray]:
        counts = class_counts(n, classes, imbalance)
        if abs(counts[0] / counts[-1] / imbalance - 1.0) > 0.25:
            warnings.append(f"{part} is too small for {imbalance:g}:1; it has {counts[0]}:{counts[-1]}.")
        y = rng.permutation(np.repeat(np.arange(classes), counts))
        phase = np.arange(channels)[None, :, None] * np.pi / 4 + rng.normal(0.0, 0.3, (n, channels, 1))
        X = np.sin(2 * np.pi * (1 + y)[:, None, None] * t + phase) + rng.normal(0.0, noise_std, (n, channels, length))
        return X.astype(np.float32), y

    (X_train, y_train), (X_test, y_test) = split(n_train, "TRAIN"), split(n_test, "TEST")
    return LoadedDatasetBundle(
        name=f"Synthetic (C={classes}, D={channels}, T={length})", task_type="classification",
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        metadata={"source": "Synthetic", "n_classes": classes, "warnings": warnings,
                  "class_labels": tuple(str(c) for c in range(classes))})


# ---------------------------------------------------------------- Monash
def monash_base_name(name: str) -> str:
    """'nn5_daily_dataset_without_missing_values' and 'nn5_daily' both become 'nn5_daily'."""
    low = name.lower().strip()
    for suffix in ("_with_missing_values", "_without_missing_values", "_dataset"):
        low = low.removesuffix(suffix)
    return low


def read_monash_file(path: str | Path, horizon: int | None = None) -> data.MonashForecastDataset:
    """Parse a .tsf, naming it after its file so that official horizons and published scores can be found."""
    stem = Path(path).stem
    known = monash_base_name(stem) in data.MONASH_OFFICIAL_SPECS
    return data.parse_monash_tsf(path, dataset_name=stem if known else None, horizon=horizon)


def monash_gap_warnings(record: data.MonashSeriesRecord) -> list[str]:
    """Say which values the file did not contain and what the workbench does about them."""
    n_train, n_test = record.train_observed_mask.size, record.test_observed_mask.size
    train_gaps = n_train - int(record.train_observed_mask.sum())
    test_gaps = n_test - int(record.test_observed_mask.sum())
    warnings = []
    if train_gaps == n_train:
        warnings.append("Every training value is missing and was replaced by 0, so forecasts carry no information.")
    elif train_gaps:
        warnings.append(f"{train_gaps} missing training values were filled using known training values only.")
    if test_gaps == n_test:
        warnings.append("Every test value is missing, so this series cannot be scored.")
    elif test_gaps:
        warnings.append(
            f"{test_gaps} of {n_test} test values are missing. Scores leave them out, and backends cannot be compared "
            "if one falls inside the horizon. Charts show the last known value in their place, and streaming forecasts "
            "(adaptive mode or Protocol B) receive it as if it had been measured.")
    return warnings


def monash_series_bundle(ds: data.MonashForecastDataset, index: int, official_horizon: bool) -> LoadedDatasetBundle:
    """Bundle one series with its observation masks, warning about missing values."""
    record = ds.series[index]
    warnings = monash_gap_warnings(record)
    if record.mase_denom_zero:
        warnings.append("MASE is undefined for this series: its seasonal-naive training error is zero.")
    return forecast_bundle(
        f"{ds.name} [{record.series_id}]", record.y_train, record.y_test, ds.horizon, "Monash",
        warnings=warnings, seasonality=ds.seasonality, extra={
            "frequency": ds.frequency, "n_series": len(ds.series), "monash_dataset": monash_base_name(ds.name),
            "official_horizon": official_horizon,
            "train_observed_mask": record.train_observed_mask, "test_observed_mask": record.test_observed_mask})
