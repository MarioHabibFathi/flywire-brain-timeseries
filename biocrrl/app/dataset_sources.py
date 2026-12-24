"""Pure dataset loading for the UI: one keyword-only loader per source, no streamlit."""

from __future__ import annotations

import csv
import io
import tempfile
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
from typing import Any

import numpy as np

from biocrrl import data
from biocrrl.app.contracts import TMP_DIR, LoadedDatasetBundle
from biocrrl.data import downloads
from biocrrl.data.monash import hold_last_value
from biocrrl.experiments.benchmark_data import MIN_TRAIN_STEPS, forecast_bundle
from biocrrl.experiments.dataset_loaders import (  # Shared with headless batch runs; re-exported for the panel.
    AEON_CACHE,
    MONASH_DIR,
    Stamp,
    file_stamp,
    load_archive,
    locate_archive,
    monash_gap_warnings,
    monash_series_bundle,
    read_monash_file,
    split_paths,
    ucr_reference,
)

__all__ = [
    "AEON_CACHE", "MIN_TRAIN_STEPS", "MONASH_DIR", "file_stamp", "forecast_bundle", "load_archive",
    "locate_archive", "monash_gap_warnings", "split_paths", "ucr_reference",
]
FIRST_COLUMN, LAST_COLUMN = "First column (UCR format)", "Last column"
_MISSING = frozenset({"", "?", "na", "nan", "null", "none"})
Part = tuple[list[np.ndarray], list[str]]  # (cases shaped (D, T_i), labels)


def scan_archive(root: str, suffix: str) -> list[str]:
    """Names of the sub-folders of root that hold a complete TRAIN/TEST pair."""
    return data.discover_local_ucr_datasets(root, suffix) if root else []


def download_aeon(name: str) -> None:
    """Download one UCR or UEA dataset into data/aeon_cache; aeon's temporary zip goes to .tmp, not C:."""
    downloads.download_classification(name, AEON_CACHE, TMP_DIR)


def download_monash(name: str, record: int) -> Path:
    """Download one Monash .tsf from Zenodo into data/monash."""
    return downloads.download_monash_tsf(name, record, MONASH_DIR, TMP_DIR)


@contextmanager
def _scratch_file(name: str, content: bytes) -> Iterator[Path]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="upload_", dir=TMP_DIR) as folder:
        path = Path(folder) / Path(name).name
        path.write_bytes(content)
        yield path


def _is_number(token: str) -> bool:
    try:
        float("nan" if token.lower() in _MISSING else token)
    except ValueError:
        return False
    return True


def _floats(tokens: list[str], where: str) -> np.ndarray:
    try:
        return np.array(["nan" if t.lower() in _MISSING else t for t in tokens], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc


def read_table(name: str, content: bytes) -> tuple[list[str] | None, list[list[str]]]:
    """Split CSV/TSV bytes into (header or None, rows). A header is a text cell above a numeric one."""
    try:
        lines = content.decode("utf-8-sig").strip("\r\n").splitlines()  # Inner blank lines are missing rows.
    except UnicodeDecodeError as exc:
        raise ValueError(f"{name} is not UTF-8 text.") from exc
    if not "".join(lines).strip():
        raise ValueError(f"{name} is empty.")
    delimiter = next((d for d in ("\t", ",", ";") if d in lines[0]), None)
    # Without a delimiter a .csv is a single column, while UCR-style .tsv files may be space-separated.
    undelimited = ([ln] if name.lower().endswith(".csv") else ln.split() for ln in lines)
    rows = [[c.strip() for c in row] for row in (csv.reader(lines, delimiter=delimiter) if delimiter else undelimited)]
    has_header = len(rows) > 1 and any(
        not _is_number(a) and b != "" and _is_number(b) for a, b in zip(rows[0], rows[1], strict=False))
    return (rows[0], rows[1:]) if has_header else (None, rows)


def _parse_table(name: str, content: bytes, label_column: str) -> dict[str, Part]:
    header, rows = read_table(name, content)
    positions = {**{column: i for i, column in enumerate(header or ())}, FIRST_COLUMN: 0, LAST_COLUMN: -1}
    if label_column not in positions:
        raise ValueError(f"{name} has no column named {label_column!r}.")
    position, cases, labels = positions[label_column], [], []
    for number, row in enumerate(rows, start=2 if header else 1):
        if len(row) < 2 or position >= len(row):
            raise ValueError(f"{name}, row {number}: needs a label and at least one value.")
        labels.append(row.pop(position))
        cases.append(_floats(row, f"{name}, row {number}")[None, :])
    return {"train": (cases, labels)}


def _parse_ts(name: str, content: bytes, label_column: str) -> dict[str, Part]:
    with _scratch_file(name, content) as path:
        X, y, _ = data.parse_uea_ts_file(path)
    if y is None:
        raise ValueError(f"{name} has no class labels (@classLabel true is required).")
    return {"train": (list(X), [str(v) for v in y])}


def _parse_npz(name: str, content: bytes, label_column: str) -> dict[str, Part]:
    try:
        with np.load(io.BytesIO(content), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
    except (ValueError, EOFError, AttributeError, zipfile.BadZipFile, TypeError) as exc:
        raise ValueError(f"{name} is not a plain .npz (pickled object arrays are refused): {exc}") from exc
    parts, tag = {}, "_train" if "X_train" in arrays else ""
    roles = (("train", f"X{tag}", f"y{tag}"), ("test", "X_test", "y_test"))
    for part, x_key, y_key in roles[: 1 + ("X_test" in arrays)]:
        if x_key not in arrays or y_key not in arrays:
            raise ValueError(f"{name} must hold X_train/y_train (plus X_test/y_test) or X/y; found {list(arrays)}.")
        X, y = arrays[x_key], arrays[y_key]
        X = X[:, None, :] if X.ndim == 2 else X
        if X.ndim != 3 or X.dtype.kind not in "fiub" or y.shape != (len(X),):
            raise ValueError(f"{name}: {x_key} must be numeric (M, T) or (M, D, T) with one {y_key} label per row.")
        parts[part] = (list(X.astype(np.float64)), [str(v) for v in y])
    return parts


UPLOAD_PARSERS: dict[str, Callable[[str, bytes, str], dict[str, Part]]] = {
    ".tsv": _parse_table, ".csv": _parse_table, ".ts": _parse_ts, ".npz": _parse_npz,
}


def _normalise_label(label: str) -> str:
    """Make '1', '1.0' and '1.0000e+00' the same class in every file."""
    if label.lower() in _MISSING:
        raise ValueError("Some rows have no class label.")
    return str(int(float(label))) if _is_number(label) and float(label).is_integer() else label


def _trim_padding(case: np.ndarray, where: str) -> np.ndarray:
    """Drop trailing all-NaN steps (the UCR padding convention for variable-length series)."""
    valid = np.flatnonzero(~np.isnan(case).all(axis=0))
    if valid.size == 0 or np.isinf(case).any():
        raise ValueError(f"{where} is empty, entirely missing, or contains infinite values.")
    return case[:, : valid[-1] + 1].astype(np.float32)


def stratified_split(labels: list[str], train_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeded per-class split: classes of 2+ appear on both sides, single-sample classes stay in train."""
    rng, y, train, test = np.random.default_rng(seed), np.asarray(labels), [], []
    for label in np.unique(y):
        members = rng.permutation(np.flatnonzero(y == label))
        cut = int(np.clip(round(train_ratio * members.size), 1, max(1, members.size - 1)))
        train.extend(members[:cut])
        test.extend(members[cut:])
    if not test:
        raise ValueError("Every class has a single sample, so no test split can be made. Upload a TEST file.")
    return np.sort(train), np.sort(test)


def random_split(labels: list[str], train_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeded split that ignores the classes; at least one series ends up on each side."""
    if len(labels) < 2:
        raise ValueError("A single series cannot be split into train and test. Upload a TEST file.")
    order = np.random.default_rng(seed).permutation(len(labels))
    cut = int(np.clip(round(train_ratio * len(labels)), 1, len(labels) - 1))
    return np.sort(order[:cut]), np.sort(order[cut:])


SPLITTERS: dict[bool, Callable[[list[str], float, int], tuple[np.ndarray, np.ndarray]]] = {
    True: stratified_split, False: random_split,
}


def load_classification_upload(
    *, train_name: str, train_bytes: bytes, test_name: str | None, test_bytes: bytes | None,
    label_column: str, train_ratio: float, seed: int, stratified: bool = True,
) -> LoadedDatasetBundle:
    """Validate uploaded file(s) and return a bundle, splitting a lone file into train/test."""
    parts, warnings = {}, []
    for role, name, content in (("train", train_name, train_bytes), ("test", test_name, test_bytes)):
        if name is None or content is None:
            continue
        if (suffix := Path(name).suffix.lower()) not in UPLOAD_PARSERS:
            raise ValueError(f"Unsupported file type {suffix!r}; use one of {sorted(UPLOAD_PARSERS)}.")
        if role in parts:
            raise ValueError(f"{train_name} already contains X_test; remove the separate TEST file.")
        parsed = UPLOAD_PARSERS[suffix](name, content, label_column)
        parts.update(parsed if role == "train" else {"test": parsed["train"]})
    splits = {part: ([_trim_padding(c, f"{part} series {i + 1}") for i, c in enumerate(cases)],
                   [_normalise_label(v) for v in labels]) for part, (cases, labels) in parts.items()}
    split_info = None
    if "test" not in splits:
        cases, labels = splits["train"]
        if stratified and (singles := sorted(v for v, n in Counter(labels).items() if n == 1)):
            warnings.append(f"Classes with one sample are in TRAIN only, never tested: {', '.join(singles)}.")
        for part, idx in zip(("train", "test"), SPLITTERS[stratified](labels, train_ratio, seed), strict=True):
            splits[part] = ([cases[i] for i in idx], [labels[i] for i in idx])
        for part, other in (("TRAIN", "train"), ("TEST", "test")):
            if not stratified and (missing := sorted(set(labels) - set(splits[other][1]))):
                warnings.append(f"The random split left class(es) {', '.join(missing)} out of {part}.")
        split_info = {"train_ratio": train_ratio, "stratified": stratified, "seed": seed}
    (X_tr, l_tr), (X_te, l_te) = splits["train"], splits["test"]
    if len({c.shape[0] for c in X_tr + X_te}) != 1:
        raise ValueError("All series must have the same number of channels in TRAIN and TEST.")
    if len(set(l_tr)) < 2:
        raise ValueError(f"TRAIN needs at least 2 classes, found {sorted(set(l_tr))}. Check the label column.")
    if len(set(l_tr)) == len(l_tr) > 2:
        warnings.append("Every TRAIN label is unique. The label column is probably wrong.")
    if unseen := sorted(set(l_te) - set(l_tr)):
        warnings.append(f"TEST classes absent from TRAIN can never be predicted: {', '.join(unseen)}.")
    classes = sorted({*l_tr, *l_te}, key=lambda v: (not _is_number(v), float(v) if _is_number(v) else 0.0, v))
    varlen = len({c.shape[1] for c in X_tr + X_te}) > 1
    X_train, X_test = (X_tr, X_te) if varlen else (np.stack(X_tr), np.stack(X_te))
    return LoadedDatasetBundle(
        name=Path(train_name).stem.removesuffix("_TRAIN"), task_type="classification",
        X_train=X_train, y_train=np.array([classes.index(v) for v in l_tr], dtype=np.int64),
        X_test=X_test, y_test=np.array([classes.index(v) for v in l_te], dtype=np.int64),
        metadata={"source": "Upload", "class_labels": tuple(classes), "n_classes": len(classes),
                  "is_variable_length": varlen, "has_missing": any(np.isnan(c).any() for c in X_tr + X_te),
                  "warnings": warnings, "split": split_info})


@lru_cache(maxsize=2)
def read_monash(path: str, stamp: Stamp, content: bytes | None, horizon: int | None) -> data.MonashForecastDataset:
    """Parse a .tsf once; content holds the bytes of an uploaded file, whose path is just its name."""
    if content is not None:
        with _scratch_file(path, content) as scratch:
            return read_monash.__wrapped__(str(scratch), (), None, horizon)
    return read_monash_file(path, horizon)


def load_monash(*, index: int, path: str, content: bytes | None, **file: Any) -> LoadedDatasetBundle:
    """Bundle one series with its observation masks. File arguments are those of read_monash."""
    ds = read_monash(path=path, content=content, **file)
    return monash_series_bundle(ds, index, official_horizon=file.get("horizon") is None)


def numeric_columns(name: str, content: bytes) -> dict[str, np.ndarray]:
    """Columns of an uploaded table in which every filled cell is a number (dates and text are left out)."""
    header, rows = read_table(name, content)
    cells = list(zip_longest(*rows, fillvalue=""))
    names = [(header[i] if header and i < len(header) else "") or f"column {i + 1}" for i in range(len(cells))]
    names = [n if names.count(n) == 1 else f"{n} ({i + 1})" for i, n in enumerate(names)]
    return {n: _floats(list(c), n) for n, c in zip(names, cells, strict=True)
            if all(map(_is_number, c)) and any(cell.lower() not in _MISSING for cell in c)}


def load_series_upload(
    *, file_name: str, content: bytes, columns: tuple[str, ...], n_test: int, horizon: int, seasonality: int | None
) -> LoadedDatasetBundle:
    """Hold out the last n_test rows. Training gaps are filled from the past only; test gaps are refused."""
    values = np.stack([v for n, v in numeric_columns(file_name, content).items() if n in columns])
    if np.isinf(values).any():
        raise ValueError("The selected columns contain infinite values.")
    cut, warnings = values.shape[1] - n_test, []
    y_train, y_test = values[:, : max(cut, 0)].copy(), values[:, max(cut, 0) :]
    if np.isnan(y_test).any() or (cut > 0 and np.isnan(y_train[:, 0]).any()):
        raise ValueError("Missing values in the test part or the first row cannot be filled without inventing data.")
    if gaps := int(np.isnan(y_train).sum()):
        y_train = np.stack([hold_last_value(row, row[0]) for row in y_train])
        warnings.append(f"{gaps} missing training values were replaced by the last known value.")
    return forecast_bundle(Path(file_name).stem, y_train, y_test, horizon, "Upload", warnings=warnings,
                            extra={"columns": columns}, seasonality=seasonality)
