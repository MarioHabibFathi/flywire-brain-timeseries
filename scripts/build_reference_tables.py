"""Build the offline published-results tables in data/reference/ (run once; the app then needs no network).

    .venv/Scripts/python.exe scripts/build_reference_tables.py [--monash-xlsx PATH] [--skip-aeon]

* ucr_uea_published_sota_40.json: official-split (resample 0) test accuracy of every aeon reference classifier,
  read with aeon.benchmarking.results_loaders from timeseriesclassification.com.
* monash_published_sota.json: mean MASE per dataset from the forecastingdata.org results spreadsheet
  (sheet "mase comparison to existing ben"); download it to .tmp first.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from xlsx_reader import read_sheets

from biocrrl.experiments.dataset_loaders import monash_base_name
from biocrrl.experiments.published_baselines import (
    CLASSIFICATION_SOTA_PATH,
    MONASH_SOTA_PATH,
    PUBLISHED_CLASSIFIERS,
)

MONASH_SHEET = "mase comparison to existing ben"
# Spreadsheet names that do not reduce to the archive's file names by lower-casing and joining words with '_'.
MONASH_ALIASES = {
    "Aus. Elecdemand": "australian_electricity_demand", "Carparts": "car_parts", "COVID": "covid_deaths",
    "Kaggle Weekly": "kaggle_web_traffic_weekly", "KDD": "kdd_cup_2018", "Pedestrians": "pedestrian_counts",
    "Saugeen": "saugeenday", "Solar 10 Mins": "solar_10_minutes", "Temp. Rain": "temperature_rain",
}
MONASH_FAMILIES = {
    "Statistical (local)": ("SES", "Theta", "TBATS", "ETS", "(DHR-)ARIMA", "Prophet"),
    "Global regression": ("PR", "CatBoost"),
    "Foundation model (zero-shot)": ("TTM (ZS)", "TimesFM (ZS)"),
}
# Columns of the original benchmark (Godahewa et al., NeurIPS 2021 Datasets track); the others were added later.
MONASH_ORIGINAL = {"SES", "Theta", "TBATS", "ETS", "(DHR-)ARIMA", "PR", "CatBoost", "FFNN", "DeepAR", "N-BEATS",
                   "WaveNet", "Transformer", "Informer*"}


def build_classification() -> dict:
    from aeon import __version__ as aeon_version
    from aeon.benchmarking.results_loaders import get_available_estimators, get_estimator_results

    available = get_available_estimators(task="classification", as_list=True)
    missing = sorted(set(available) - set(PUBLISHED_CLASSIFIERS))
    if missing:
        print(f"aeon lists classifiers with no display name yet (skipped): {missing}")
    names = [n for n in PUBLISHED_CLASSIFIERS if n in available]
    raw = get_estimator_results(estimators=names, datasets=None, num_resamples=1, task="classification",
                                measure="accuracy")
    results: dict[str, dict[str, float]] = {}
    for est, by_dataset in raw.items():
        for ds, acc in by_dataset.items():
            if acc is not None and math.isfinite(float(acc)):
                results.setdefault(str(ds), {})[str(est)] = round(float(acc), 6)
    from aeon.datasets.tsc_datasets import multivariate

    uea = sorted(set(results) & set(multivariate))
    print(f"classification: {len(names)} classifiers, {len(results)} datasets ({len(uea)} UEA multivariate)")
    return {
        "source": "aeon.benchmarking.results_loaders.get_estimator_results "
                  "(https://timeseriesclassification.com/results/ReferenceResults)",
        "aeon_version": aeon_version, "retrieved": dt.date.today().isoformat(),
        "split": "official train/test split (resample 0)", "measure": "accuracy",
        "classifiers": names, "uea_datasets_with_results": uea,
        "results": dict(sorted(results.items(), key=lambda kv: kv[0].lower())),
    }


def _monash_header(rows: list[list]) -> int:
    return next(i for i, row in enumerate(rows) if row and row[0] == "Dataset")


def build_monash(xlsx: Path, catalogue: set[str]) -> dict:
    rows = read_sheets(xlsx)[MONASH_SHEET]
    head = _monash_header(rows)
    columns: list[tuple[int, str]] = []
    for idx, name in enumerate(rows[head][1:], start=1):
        label = " ".join(str(name or "").split())
        if not label or "Comments" in label or "Paper's Benchmark" in label:
            continue
        label = label.replace("TimesFM(ZS) foundational", "TimesFM (ZS)")
        if label in {c for _, c in columns}:
            label = f"{label} (global)"  # The sheet lists N-BEATS twice: the paper's local model, then a global one.
        columns.append((idx, label))
    results: dict[str, dict[str, float]] = {}
    unmatched: list[str] = []
    for row in rows[head + 1:]:
        if not row or not isinstance(row[0], str) or not row[0].strip():
            continue
        display = row[0].strip()
        base = MONASH_ALIASES.get(display) or monash_base_name("_".join(display.lower().replace("-", " ").split()))
        if base not in catalogue:
            unmatched.append(display)
        scores = {label: round(float(row[i]), 6) for i, label in columns
                  if i < len(row) and isinstance(row[i], (int, float)) and math.isfinite(float(row[i]))}
        if scores:
            results[base] = {"display_name": display, "mean_mase": scores}
    if unmatched:
        print(f"Monash rows with no archive file of that name: {unmatched}")
    family = {m: fam for fam, models in MONASH_FAMILIES.items() for m in models}
    models = {label: {"family": family.get(label, "Deep learning"),
                      "origin": "Monash paper (2021)" if label in MONASH_ORIGINAL else "added on forecastingdata.org"}
              for _, label in columns}
    print(f"monash: {len(models)} models, {len(results)} datasets")
    return {
        "source": f"forecastingdata.org results spreadsheet {xlsx.name}, sheet '{MONASH_SHEET}'",
        "retrieved": dt.date.today().isoformat(), "measure": "mean MASE over all series of the dataset",
        "protocol": "official horizon and seasonality of each dataset; last horizon steps of every series as test",
        "models": models, "results": dict(sorted(results.items())),
    }


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--monash-xlsx", type=Path, default=ROOT / ".tmp" / "web" / "202504_Monash_Benchmarks.xlsx")
    parser.add_argument("--skip-aeon", action="store_true")
    args = parser.parse_args()
    if not args.skip_aeon:
        _write(CLASSIFICATION_SOTA_PATH, build_classification())
    if args.monash_xlsx.is_file():
        from biocrrl.data.downloads import monash_catalogue

        _write(MONASH_SOTA_PATH, build_monash(args.monash_xlsx, {monash_base_name(n) for n in monash_catalogue()}))
    else:
        print(f"No Monash spreadsheet at {args.monash_xlsx}; monash_published_sota.json left unchanged.")


if __name__ == "__main__":
    main()
