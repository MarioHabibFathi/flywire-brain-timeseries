"""Run a BatchSpec trial by trial, saving each result atomically so an interrupted batch resumes (v14.5 M1)."""

from __future__ import annotations

import datetime as dt
import json
import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from biocrrl.data import downloads
from biocrrl.experiments import dataset_loaders as dl
from biocrrl.experiments import scoring
from biocrrl.experiments.batch_spec import BatchSpec, DatasetRef, config_label, workspace_path
from biocrrl.experiments.benchmark_data import (
    TMP_DIR,
    LoadedDatasetBundle,
    load_bundle,
    validation_bundle,
)

Progress = Callable[[int, int, str], None]
Fit = Callable[..., tuple[Any, dict[str, Any], float]]


class TrialStore:
    """Repository of finished trials: one JSON file per trial id under <batch folder>/trials/."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.trials = self.root / "trials"

    def get(self, trial_id: str) -> dict[str, Any] | None:
        path = self.trials / f"{trial_id}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def put(self, trial_id: str, record: dict[str, Any]) -> None:
        self.trials.mkdir(parents=True, exist_ok=True)
        tmp = self.trials / f".{trial_id}.{uuid.uuid4().hex}.tmp"
        try:
            tmp.write_text(json.dumps(record, indent=1, default=str, allow_nan=False), encoding="utf-8")
            os.replace(tmp, self.trials / f"{trial_id}.json")
        finally:
            tmp.unlink(missing_ok=True)

    def discard(self, trial_id: str) -> None:
        (self.trials / f"{trial_id}.json").unlink(missing_ok=True)

    def records(self, fingerprint: str | None = None) -> list[dict[str, Any]]:
        """Stored trials, oldest first; only those of one specification when `fingerprint` is given."""
        files = sorted(self.trials.glob("*.json"), key=lambda p: p.stat().st_mtime_ns) if self.trials.is_dir() else []
        records = (json.loads(p.read_text(encoding="utf-8")) for p in files)
        return [r for r in records if fingerprint is None or r.get("fingerprint") == fingerprint]


# ---------------------------------------------------------------- dataset resolvers (Strategy registry)
Resolved = list[tuple[str, LoadedDatasetBundle]]


def _archive(ref: DatasetRef, roots: tuple[str | Path, ...]) -> Resolved:
    roots = tuple(r for r in (ref.params.get("root"), *roots, dl.AEON_CACHE) if r)
    found = dl.locate_archive(ref.name, roots)
    if found is None and ref.params.get("download", True):
        downloads.download_classification(ref.name, dl.AEON_CACHE, TMP_DIR)
        found = dl.locate_archive(ref.name, roots)
    if found is None:
        raise FileNotFoundError(f"No TRAIN/TEST pair of {ref.name} in {', '.join(map(str, roots))}.")
    folder, suffix = found
    return [(ref.label, dl.load_archive(root=str(folder), name=ref.name, suffix=suffix))]


def _chaos(ref: DatasetRef) -> Resolved:
    return [(ref.label, dl.load_chaos(system=ref.name, **ref.params))]


def _monash(ref: DatasetRef) -> Resolved:
    path = Path(ref.params.get("path") or dl.MONASH_DIR / f"{ref.name}.tsf")
    if not path.is_file() and ref.name in (catalogue := downloads.monash_catalogue()):
        path = downloads.download_monash_tsf(ref.name, catalogue[ref.name], dl.MONASH_DIR, TMP_DIR)
    ds = dl.read_monash_file(path)
    picks = ref.params.get("series") or range(min(int(ref.params.get("first_k", 1)), len(ds.series)))
    return [(f"{ref.name} [{ds.series[i].series_id}]", dl.monash_series_bundle(ds, int(i), official_horizon=True))
            for i in picks]


def _file(ref: DatasetRef) -> Resolved:
    return [(ref.label, load_bundle(workspace_path(ref.params["path"])))]


RESOLVERS: dict[str, Callable[[DatasetRef], Resolved]] = {
    "ucr": lambda ref: _archive(ref, dl.UCR_ROOTS),
    "uea": lambda ref: _archive(ref, (dl.DATA_DIR / "uea",)),
    "chaos": _chaos, "monash": _monash, "file": _file,
}


# ---------------------------------------------------------------- execution
def trial_params(spec: BatchSpec, bundle: LoadedDatasetBundle, config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Fixed settings, then the configuration; the dataset's own horizon and protocol unless the grid sets them."""
    params = {**spec.base_params, **config, "seed": int(seed), "tracking": ()}
    if bundle.task_type == "forecasting":
        params.setdefault("horizon", int(bundle.metadata.get("horizon") or np.atleast_2d(bundle.y_test).shape[1]))
        if bundle.metadata.get("protocol"):
            params.setdefault("protocol", bundle.metadata["protocol"])
    return params


class BatchRunner:
    """Template of a batch run; the two modes differ only in which trials each dataset gets."""

    def __init__(self, spec: BatchSpec, store: TrialStore, fit: Fit = scoring.fit_and_score,
                 on_progress: Progress | None = None) -> None:
        self.spec, self.store, self.fit, self.on_progress = spec, store, fit, on_progress
        self.done, self.total = 0, spec.planned_runs()

    def _tick(self, label: str) -> None:
        self.done += 1
        if self.on_progress:
            self.on_progress(self.done, max(self.total, self.done), label)

    def _trial(self, key: str, bundle: LoadedDatasetBundle, config: dict[str, Any], seed: int,
               phase: str, scored_on: LoadedDatasetBundle | None = None) -> dict[str, Any]:
        trial_id = self.spec.trial_id(key, config, seed, phase)
        record = self.store.get(trial_id)
        if record is None or record["error"]:  # Finished trials are kept; failed ones are tried again.
            record = {"trial_id": trial_id, "fingerprint": self.spec.fingerprint(), "dataset": key, "phase": phase,
                      "config": config,
                      "config_label": config_label(config), "seed": int(seed), "metrics": {}, "error": None}
            try:
                _, scored, seconds = self.fit(scored_on or bundle, trial_params(self.spec, bundle, config, seed))
                record["metrics"] = {k: float(v) for k, v in scored["metrics"].items() if np.isfinite(v)}
                if scored.get("tau") is not None:
                    record["metrics"]["mean_earliness"] = float(np.mean(scored["tau"]))
                record["seconds"] = round(float(seconds), 3)
            except Exception as exc:  # noqa: BLE001 - a failed trial is a result row; the batch goes on
                record["error"] = f"{type(exc).__name__}: {exc}"
            record["finished"] = dt.datetime.now().isoformat(timespec="seconds")
            self.store.put(trial_id, record)
        self._tick(f"{key} | {record['config_label']} | seed {seed} | {phase}")
        return record

    def _matrix(self, key: str, bundle: LoadedDatasetBundle) -> None:
        for config in self.spec.configs():
            for seed in self.spec.seeds:
                self._trial(key, bundle, config, seed, "test")

    def _tune_then_test(self, key: str, bundle: LoadedDatasetBundle) -> None:
        horizon = trial_params(self.spec, bundle, {}, 0).get("horizon", 1)
        val = validation_bundle(bundle, self.spec.validation_fraction, int(horizon), self.spec.sample_seed)
        rows = [self._trial(key, bundle, c, self.spec.seeds[0], "validation", scored_on=val)
                for c in self.spec.configs()]
        usable = [r for r in rows if self.spec.metric in r["metrics"]]
        if not usable:
            self.total -= len(self.spec.seeds)
            return
        sign = -1.0 if scoring.HIGHER_IS_BETTER[self.spec.metric] else 1.0
        best = min(usable, key=lambda r: sign * r["metrics"][self.spec.metric])["config"]
        for seed in self.spec.seeds:
            self._trial(key, bundle, best, seed, "test")

    def run(self) -> list[dict[str, Any]]:
        for ref in self.spec.datasets:
            load_id = self.spec.trial_id(ref.label, {}, 0, "load")
            try:
                resolved = RESOLVERS[ref.kind](ref)
                if wrong := [k for k, b in resolved if b.task_type != self.spec.task_type]:
                    raise ValueError(f"{', '.join(wrong)} is not a {self.spec.task_type} dataset.")
            except Exception as exc:  # noqa: BLE001 - recorded; the other datasets still run
                self.store.put(load_id, {"trial_id": load_id, "fingerprint": self.spec.fingerprint(),
                                         "dataset": ref.label, "phase": "load", "config": {},
                                         "config_label": "", "seed": None, "metrics": {},
                                         "error": f"{type(exc).__name__}: {exc}"})
                self.total -= self.spec.planned_runs(1)
                continue
            self.store.discard(load_id)
            self.total += self.spec.planned_runs(len(resolved)) - self.spec.planned_runs(1)
            for key, bundle in resolved:
                {"matrix": self._matrix, "tune_then_test": self._tune_then_test}[self.spec.mode](key, bundle)
        return self.store.records(self.spec.fingerprint())
