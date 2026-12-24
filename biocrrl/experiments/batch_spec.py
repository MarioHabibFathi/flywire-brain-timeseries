"""Batch specifications: datasets x configurations x seeds, stored as JSON so a run can be resumed (v14.5 M1)."""

from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from biocrrl.experiments.benchmark_data import WORKSPACE_ROOT

BATCH_ROOT = WORKSPACE_ROOT / "artifacts" / "batch_runs"
SPEC_FILE = "batch_spec.json"
MAX_RANGE_VALUES = 1000
DatasetKind = Literal["ucr", "uea", "chaos", "monash", "file"]
Mode = Literal["matrix", "tune_then_test"]
MODES: dict[str, str] = {
    "matrix": "Mode A: benchmark matrix (datasets x configurations x seeds, train -> test)",
    "tune_then_test": "Mode B: tune on a validation split of TRAIN, then test the winner per dataset",
}


# ---------------------------------------------------------------- value lists and grids
def _number(token: str, integer: bool) -> float | int:
    try:
        value = float(token)
    except ValueError:
        raise ValueError(f"{token!r} is not a number.") from None
    if not math.isfinite(value):
        raise ValueError(f"{token!r} is not a finite number.")
    if integer and value != int(value):
        raise ValueError(f"{token!r} is not a whole number.")
    return int(value) if integer else value


def _expand_range(token: str, integer: bool) -> list[float | int]:
    """'start:stop:step' with both ends included, e.g. 0.1:0.5:0.1 -> 0.1, 0.2, 0.3, 0.4, 0.5."""
    parts = token.split(":")
    if len(parts) != 3:
        raise ValueError(f"{token!r}: a range is written start:stop:step.")
    start, stop, step = (_number(p.strip(), integer) for p in parts)
    if step <= 0 or stop < start:
        raise ValueError(f"{token!r}: the step must be positive and stop must not be below start.")
    count = math.floor((stop - start) / step + 1e-9) + 1
    if count > MAX_RANGE_VALUES:
        raise ValueError(f"{token!r} expands to {count} values (limit {MAX_RANGE_VALUES}).")
    values = [start + i * step for i in range(count)]
    return [round(v) for v in values] if integer else [float(f"{v:.12g}") for v in values]


def parse_values(text: str, *, integer: bool = False, low: float | None = None, high: float | None = None
                 ) -> list[float | int]:
    """Comma-separated numbers and start:stop:step ranges, duplicates dropped, checked against [low, high]."""
    values: list[float | int] = []
    for token in (t.strip() for t in text.split(",")):
        if token:
            values += _expand_range(token, integer) if ":" in token else [_number(token, integer)]
    if not values:
        raise ValueError("Give at least one value.")
    for v in values:
        if (low is not None and v < low) or (high is not None and v > high):
            raise ValueError(f"{v:g} is outside [{'-inf' if low is None else f'{low:g}'}, "
                             f"{'inf' if high is None else f'{high:g}'}].")
    return list(dict.fromkeys(values))


def grid_size(space: Mapping[str, Sequence[Any]]) -> int:
    """Number of combinations in the grid."""
    return math.prod(len(v) for v in space.values())


def search_configs(space: Mapping[str, Sequence[Any]], n_random: int | None, seed: int) -> list[dict[str, Any]]:
    """All grid combinations, or `n_random` distinct ones drawn without replacement."""
    names, axes = list(space), [list(v) for v in space.values()]
    if n_random is None:
        return [dict(zip(names, combo, strict=True)) for combo in itertools.product(*axes)]
    picks = random.Random(seed).sample(range(grid_size(space)), min(n_random, grid_size(space)))
    coords = (np.unravel_index(i, [len(a) for a in axes]) for i in picks)
    return [{n: a[int(j)] for n, a, j in zip(names, axes, c, strict=True)} for c in coords]


def portable_path(path: Path) -> str:
    """Workspace-relative when possible, so a batch folder can be moved with the workspace."""
    try:
        return path.resolve().relative_to(WORKSPACE_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def workspace_path(text: str) -> Path:
    path = Path(text)
    return path if path.is_absolute() else WORKSPACE_ROOT / path


def config_label(config: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(config.items())) or "(base settings)"


def _plain(value: Any) -> Any:
    """JSON form of values json cannot write itself: NumPy scalars as numbers, sets and tuples as lists."""
    if hasattr(value, "item"):
        return value.item()
    return list(value) if isinstance(value, (set, tuple, frozenset)) else str(value)


def _digest(payload: Any) -> str:
    """Same text before and after a save, so a reloaded specification finds its trials again."""
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=_plain).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- the specification
@dataclass(frozen=True)
class DatasetRef:
    """One dataset entry. ucr/uea: name (+ root); chaos: system + generator settings; monash: file name + `series`
    (indices) or `first_k`; file: a bundle saved with save_bundle (`path`, relative to the workspace)."""

    kind: DatasetKind
    name: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        shown = {k: v for k, v in self.params.items() if k not in ("root", "path", "download")}
        return f"{self.name} ({config_label(shown)})" if shown else self.name


@dataclass(frozen=True)
class BatchSpec:
    name: str
    task_type: str
    datasets: tuple[DatasetRef, ...]
    space: dict[str, list[Any]] = field(default_factory=dict)  # Parameter -> values to try.
    seeds: tuple[int, ...] = (42,)
    base_params: dict[str, Any] = field(default_factory=dict)  # Fixed settings (from the sidebar).
    mode: Mode = "matrix"
    n_random: int | None = None  # None: every grid combination.
    sample_seed: int = 0
    validation_fraction: float = 0.25
    metric: str = "accuracy"
    created: str = field(default_factory=lambda: dt.datetime.now().isoformat(timespec="seconds"))

    def configs(self) -> list[dict[str, Any]]:
        return search_configs(self.space, self.n_random, self.sample_seed) if self.space else [{}]

    def planned_runs(self, n_datasets: int | None = None) -> int:
        """Runs for n_datasets resolved datasets (one per entry by default; Monash first_k entries expand)."""
        n = len(self.datasets) if n_datasets is None else n_datasets
        per_dataset = len(self.configs()) * len(self.seeds) if self.mode == "matrix" else (
            len(self.configs()) + len(self.seeds))
        return n * per_dataset

    def fingerprint(self) -> str:
        """Everything except the dataset list and the grid: trials of an edited spec are not reused by mistake."""
        return _digest([self.task_type, self.base_params, self.mode, self.validation_fraction, self.sample_seed,
                        self.metric if self.mode == "tune_then_test" else None])

    def trial_id(self, dataset_key: str, config: Mapping[str, Any], seed: int, phase: str) -> str:
        return _digest([self.fingerprint(), dataset_key, dict(config), int(seed), phase])

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=_plain)

    @classmethod
    def from_json(cls, text: str) -> BatchSpec:
        raw = json.loads(text)
        raw["datasets"] = tuple(DatasetRef(**d) for d in raw["datasets"])
        raw["seeds"] = tuple(int(s) for s in raw["seeds"])
        return cls(**raw)

    @property
    def folder(self) -> Path:
        return BATCH_ROOT / self.name

    def save(self, folder: Path | None = None) -> Path:
        path = (folder or self.folder) / SPEC_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> BatchSpec:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
