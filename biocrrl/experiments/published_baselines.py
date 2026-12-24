"""Published UCR/UEA/Monash results: offline reference tables first, aeon as a cached fallback (v14.3 §8.6)."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from biocrrl.data.ucr_uea import load_ucr_datasummary
from biocrrl.experiments.benchmark_data import DATA_DIR

CLASSIFICATION_SOTA_PATH = DATA_DIR / "reference" / "ucr_uea_published_sota_40.json"
MONASH_SOTA_PATH = DATA_DIR / "reference" / "monash_published_sota.json"
# aeon reference-result name -> (display name, family). Families follow the categories of the "bake off redux"
# (Middlehurst, Schafer and Bagnall, 2024).
PUBLISHED_CLASSIFIERS: dict[str, tuple[str, str]] = {
    "HC2": ("HIVE-COTE 2.0", "Hybrid"), "HC1": ("HIVE-COTE 1.0", "Hybrid"), "TS-CHIEF": ("TS-CHIEF", "Hybrid"),
    "RIST": ("RIST (interval + shapelet)", "Hybrid"),
    "MR-Hydra": ("MultiROCKET-Hydra", "Convolution"), "Hydra": ("Hydra", "Convolution"),
    "MR": ("MultiROCKET", "Convolution"), "MiniROCKET": ("MiniROCKET", "Convolution"),
    "ROCKET": ("ROCKET", "Convolution"), "Arsenal": ("Arsenal (ROCKET ensemble)", "Convolution"),
    "QUANT": ("QUANT", "Interval"), "DrCIF": ("DrCIF", "Interval"), "CIF": ("Canonical Interval Forest", "Interval"),
    "R-STSF": ("R-STSF", "Interval"), "STSF": ("Supervised Time Series Forest", "Interval"),
    "RISE": ("RISE (spectral intervals)", "Interval"), "TSF": ("Time Series Forest", "Interval"),
    "RDST": ("Random Dilated Shapelet Transform", "Shapelet"), "STC": ("Shapelet Transform Classifier", "Shapelet"),
    "MrSQM": ("MrSQM", "Shapelet"), "RSF": ("Random Shapelet Forest", "Shapelet"),
    "WEASEL-2.0": ("WEASEL 2.0 (dilation)", "Dictionary"), "WEASEL-1.0": ("WEASEL 1.0", "Dictionary"),
    "TDE": ("Temporal Dictionary Ensemble", "Dictionary"), "BOSS": ("BOSS", "Dictionary"),
    "cBOSS": ("Contractable BOSS", "Dictionary"),
    "H-InceptionTime": ("H-InceptionTime", "Deep learning"), "InceptionTime": ("InceptionTime", "Deep learning"),
    "LiteTime": ("LITETime", "Deep learning"), "ResNet": ("ResNet", "Deep learning"), "CNN": ("CNN", "Deep learning"),
    "FreshPRINCE": ("FreshPRINCE", "Feature"), "Catch22": ("catch22", "Feature"), "TSFresh": ("TSFresh", "Feature"),
    "Signatures": ("Signature transform", "Feature"),
    "PF": ("Proximity Forest", "Distance"), "EE": ("Elastic Ensemble", "Distance"), "GRAIL": ("GRAIL", "Distance"),
    "ShapeDTW": ("ShapeDTW", "Distance"), "1NN-DTW": ("1-NN DTW (full window)", "Distance"),
}


def _error_to_accuracy(err: float | None) -> float | None:
    if err is None:
        return None
    return max(0.0, min(1.0, float(1.0 - err)))


def load_ucr_datasummary_baselines(
    datasummary_path: str | Path = "data/reference/ucr_datasummary/DataSummary.csv",
) -> dict[str, dict[str, float]]:
    """Extract official-split baseline accuracies from UCR DataSummary.csv."""
    entries = load_ucr_datasummary(datasummary_path)
    baselines: dict[str, dict[str, float]] = {}
    for name, entry in entries.items():
        row: dict[str, float] = {}
        ed_acc = _error_to_accuracy(entry.ed_error)
        dtw_w_acc = _error_to_accuracy(entry.dtw_learned_error)
        dtw_1_acc = _error_to_accuracy(entry.dtw_100_error)
        if ed_acc is not None:
            row["1-NN ED"] = ed_acc
        if dtw_w_acc is not None:
            row["1-NN DTW_w"] = dtw_w_acc
        if dtw_1_acc is not None:
            row["1-NN DTW_1"] = dtw_1_acc
        if row:
            baselines[name] = row
    return baselines


def load_custom_baseline_table(path: str | Path) -> dict[str, dict[str, float]]:
    """Load a custom JSON or CSV baseline accuracy table without aeon."""
    file_path = Path(path)
    if file_path.suffix.lower() == ".json":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in {file_path}")
        return {
            str(ds): {str(k): float(v) for k, v in methods.items()}
            for ds, methods in raw.items()
            if isinstance(methods, dict)
        }

    if file_path.suffix.lower() == ".csv":
        table: dict[str, dict[str, float]] = {}
        with file_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                return table
            key_col = (
                "dataset"
                if "dataset" in reader.fieldnames
                else ("Name" if "Name" in reader.fieldnames else reader.fieldnames[0])
            )
            for row in reader:
                ds_name = str(row.get(key_col, "")).strip()
                if not ds_name:
                    continue
                scores: dict[str, float] = {}
                for col, raw_val in row.items():
                    if col == key_col or raw_val is None:
                        continue
                    text = str(raw_val).strip()
                    if not text:
                        continue
                    try:
                        scores[col.strip()] = float(text)
                    except ValueError:
                        continue
                if scores:
                    table[ds_name] = scores
        return table

    raise ValueError(f"Unsupported baseline table format: {file_path.suffix}")


@lru_cache(maxsize=64)
def _aeon_results(datasets: tuple[str, ...], estimators: tuple[str, ...] | None) -> dict[str, dict[str, float]]:
    from aeon.benchmarking.results_loaders import get_available_estimators, get_estimator_results

    names = list(estimators) if estimators else get_available_estimators(task="classification", as_list=True)
    raw = get_estimator_results(estimators=names, datasets=list(datasets), num_resamples=1,
                                task="classification", measure="accuracy")
    out: dict[str, dict[str, float]] = {}
    for est, by_dataset in (raw or {}).items():
        for ds, acc in by_dataset.items():
            if acc is not None and float(acc) == float(acc):
                out.setdefault(str(ds), {})[str(est)] = float(acc)
    return out


def try_load_aeon_published_results(
    dataset_names: Sequence[str], estimators: Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Official-split accuracies {dataset: {classifier: accuracy}} from aeon's reference results (network).

    Every published classifier is asked for when `estimators` is None. Returns {} without aeon or network.
    """
    try:
        return _aeon_results(tuple(dataset_names), tuple(estimators) if estimators else None)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError):
        return {}


@lru_cache(maxsize=4)
def _read_table(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_published_classification_sota(dataset_name: str) -> dict[str, float]:
    """{classifier: accuracy} on the official split, read offline.

    The table is a complete snapshot of aeon's reference results (scripts/build_reference_tables.py), so a dataset
    missing from it has no published results; aeon is asked over the network only when the table file is absent.
    """
    table = _read_table(CLASSIFICATION_SOTA_PATH)
    if not table:
        return dict(try_load_aeon_published_results([dataset_name]).get(dataset_name, {}))
    return dict(table.get("results", {}).get(dataset_name, {}))


def load_published_monash_sota(dataset_base_name: str) -> tuple[dict[str, float], dict[str, dict[str, str]]]:
    """Mean MASE of each published model on one Monash dataset, and the models' family and origin."""
    table = _read_table(MONASH_SOTA_PATH)
    entry = table.get("results", {}).get(dataset_base_name, {})
    return dict(entry.get("mean_mase", {})), dict(table.get("models", {}))
