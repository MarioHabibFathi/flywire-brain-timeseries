"""Dataset bundle shared by the workbench and headless runs: the bundle, validation splits, and .npz storage."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

TaskType = Literal["classification", "forecasting"]

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = WORKSPACE_ROOT / "data"
TMP_DIR = WORKSPACE_ROOT / ".tmp"
MIN_TRAIN_STEPS = 10


@dataclass(frozen=True)
class LoadedDatasetBundle:
    """One loaded dataset.

    Classification: X is (M, D, T) float32 or a list of (D, T_i); y is a 1D label array.
    Forecasting: X is None; y_train is (D, T_train) and y_test is (D, T_test), physical scale.
    metadata["test_observed_mask"] and ["train_observed_mask"] (bool, (1, T)), when present, are False at steps the
    source had no value for. y_test holds a filled-in value there, which must not be scored.
    """

    name: str
    task_type: TaskType
    X_train: Any
    y_train: np.ndarray
    X_test: Any
    y_test: np.ndarray
    official_baselines: dict[str, float] = field(default_factory=dict)
    seasonality: int | None = None
    dt_sample: float | None = None
    lyapunov_max: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def forecast_bundle(
    name: str, y_train: np.ndarray, y_test: np.ndarray, horizon: int, source: str, *, protocol: str = "A",
    warnings: list[str] | None = None, extra: dict[str, Any] | None = None, **fields_: Any,
) -> LoadedDatasetBundle:
    """Bundle a (D, T) train/test pair after checking that the horizon and training length are usable."""
    if horizon > y_test.shape[1]:
        raise ValueError(f"Horizon {horizon} is longer than the test part ({y_test.shape[1]} steps).")
    if y_train.shape[1] < MIN_TRAIN_STEPS:
        raise ValueError(f"Only {y_train.shape[1]} training steps are left; at least {MIN_TRAIN_STEPS} are needed.")
    return LoadedDatasetBundle(
        name=name, task_type="forecasting", X_train=None, y_train=y_train, X_test=None, y_test=y_test,
        metadata={"source": source, "horizon": horizon, "protocol": protocol, "warnings": warnings or [],
                  **(extra or {})}, **fields_)


# ---------------------------------------------------------------- validation carved from training data only
def validation_bundle(bundle: LoadedDatasetBundle, fraction: float, horizon: int, seed: int) -> LoadedDatasetBundle:
    """Derived bundle whose 'test' split is carved from the training data; the real test split is dropped."""
    return {"classification": _holdout_per_class, "forecasting": _holdout_last_block}[bundle.task_type](
        bundle, fraction, horizon, seed
    )


def _holdout_per_class(bundle: LoadedDatasetBundle, fraction: float, _: int, seed: int) -> LoadedDatasetBundle:
    y = np.asarray(bundle.y_train)
    labels, counts = np.unique(y, return_counts=True)
    small = [f"{lab} ({n})" for lab, n in zip(labels, counts, strict=True) if n < 2]
    if small:
        raise ValueError(
            "Cannot carve out a validation split: every class needs at least 2 training series. "
            f"Too small: {', '.join(small)}."
        )
    rng = np.random.default_rng(seed)
    held = np.zeros(y.shape[0], dtype=bool)
    for lab, n in zip(labels, counts, strict=True):
        n_val = min(max(1, round(fraction * int(n))), int(n) - 1)
        held[rng.permutation(np.flatnonzero(y == lab))[:n_val]] = True

    def _take(mask: np.ndarray) -> Any:
        if isinstance(bundle.X_train, np.ndarray):
            return bundle.X_train[mask]
        return [bundle.X_train[i] for i in np.flatnonzero(mask)]

    return replace(bundle, X_train=_take(~held), y_train=y[~held], X_test=_take(held), y_test=y[held])


def _holdout_last_block(bundle: LoadedDatasetBundle, _: float, horizon: int, __: int) -> LoadedDatasetBundle:
    y = np.atleast_2d(np.asarray(bundle.y_train))
    if y.shape[1] < 2 * horizon + 1:
        raise ValueError(
            f"Cannot hold out the last {horizon} training steps for validation: the training series has only "
            f"{y.shape[1]} steps and at least {2 * horizon + 1} are needed."
        )
    return replace(bundle, y_train=y[:, :-horizon], y_test=y[:, -horizon:])


# ---------------------------------------------------------------- .npz storage (no pickle)
_ARRAY_FIELDS = ("X_train", "y_train", "X_test", "y_test")


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


def save_bundle(bundle: LoadedDatasetBundle, path: str | Path) -> Path:
    """Write a bundle as one .npz: arrays as arrays (jagged inputs one per series), everything else as JSON."""
    arrays: dict[str, np.ndarray] = {}
    for name in _ARRAY_FIELDS:
        value = getattr(bundle, name)
        if value is None:
            continue
        if isinstance(value, np.ndarray):
            arrays[name] = value
        else:  # Variable-length classification input.
            arrays.update({f"{name}__{i}": np.asarray(item) for i, item in enumerate(value)})
            arrays[f"{name}__count"] = np.array(len(value))
    meta = {k: v for k, v in bundle.metadata.items() if not isinstance(v, np.ndarray)}
    arrays.update({f"meta__{k}": v for k, v in bundle.metadata.items() if isinstance(v, np.ndarray)})
    scalar = {f.name: getattr(bundle, f.name) for f in fields(bundle) if f.name not in (*_ARRAY_FIELDS, "metadata")}
    arrays["__json__"] = np.array(json.dumps({"fields": _jsonable(scalar), "metadata": _jsonable(meta)}))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        np.savez(fh, **arrays)
    return out


def load_bundle(path: str | Path) -> LoadedDatasetBundle:
    """Read a bundle written by save_bundle."""
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(str(data["__json__"]))
        values: dict[str, Any] = {}
        for name in _ARRAY_FIELDS:
            if name in data.files:
                values[name] = np.array(data[name])
            elif f"{name}__count" in data.files:
                values[name] = [np.array(data[f"{name}__{i}"]) for i in range(int(data[f"{name}__count"]))]
            else:
                values[name] = None
        metadata = dict(info["metadata"])
        metadata.update({k.removeprefix("meta__"): np.array(data[k]) for k in data.files if k.startswith("meta__")})
    if "class_labels" in metadata:
        metadata["class_labels"] = tuple(metadata["class_labels"])
    return LoadedDatasetBundle(**info["fields"], **values, metadata=metadata)
