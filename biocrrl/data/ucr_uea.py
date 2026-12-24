"""Native zero-aeon loaders for UCR univariate (.tsv) and UEA multivariate (.ts) datasets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from biocrrl.core import DataCorruptionError, ManifestMismatchError

_HTML_MARKERS: tuple[bytes, ...] = (b"<!doctype", b"<html", b"<script", b"404 not found")
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_UCR_SUMMARY = Path("data/reference/ucr_datasummary/DataSummary.csv")
DEFAULT_UCR_ROOT = Path("F:/Stage/UCRArchive_2018")


@dataclass(frozen=True)
class UCRSummaryEntry:
    """Metadata row parsed from the official UCR 128-dataset summary table."""

    dataset_id: int
    dataset_type: str
    name: str
    n_train: int
    n_test: int
    n_classes: int
    length: int | None
    ed_error: float | None
    dtw_learned_error: float | None
    dtw_100_error: float | None
    default_rate: float | None


@dataclass(frozen=True)
class ClassificationDataset:
    """Immutable train/test classification dataset in (M, D, T) or varlen list[(D, T_i)] layout."""

    name: str
    X_train: np.ndarray | list[np.ndarray]
    y_train: np.ndarray
    X_test: np.ndarray | list[np.ndarray]
    y_test: np.ndarray
    class_labels: tuple[str, ...]
    is_variable_length: bool
    has_missing: bool
    manifest: dict[str, Any]


def _parse_opt_int(val: Any) -> int | None:
    text = "" if pd.isna(val) else str(val).strip()
    return int(text) if text.isdigit() else None


def _parse_opt_float(val: Any) -> float | None:
    text = "" if pd.isna(val) else str(val).strip()
    if not text or text.lower() in {"nan", "na", "vary", "?"}:
        return None
    try:
        return float(text.split()[0])
    except ValueError:
        return None


def _parse_float_token(token: str) -> float:
    if token.strip().lower() in {"nan", "?"}:
        return float("nan")
    try:
        return float(token)
    except ValueError as exc:
        raise DataCorruptionError(f"Invalid numeric token '{token}' in dataset file.") from exc


def _sort_label_key(label: str) -> tuple[int, float, str]:
    try:
        return (0, float(label), label)
    except ValueError:
        return (1, 0.0, label)


def _read_utf8_lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise DataCorruptionError(f"Invalid UTF-8 encoding in {path}") from exc


def _build_dataset(
    name: str, X_train: np.ndarray | list[np.ndarray], X_test: np.ndarray | list[np.ndarray],
    train_labels: list[str], test_labels: list[str], train_sha: str, test_sha: str,
    n_channels: int, is_varlen: bool, has_missing: bool,
    ordered_classes: tuple[str, ...] | None = None, expected_n_classes: int | None = None,
) -> ClassificationDataset:
    observed = set(train_labels) | set(test_labels)
    if ordered_classes is not None and observed.issubset(set(ordered_classes)):
        class_labels = ordered_classes
    else:
        class_labels = tuple(sorted(observed, key=_sort_label_key))
    if expected_n_classes is not None and len(class_labels) != expected_n_classes:
        raise DataCorruptionError(f"Class count mismatch for {name}: {len(class_labels)} != {expected_n_classes}")
    mapping = {lbl: idx for idx, lbl in enumerate(class_labels)}
    y_train = np.array([mapping[lbl] for lbl in train_labels], dtype=np.int64)
    y_test = np.array([mapping[lbl] for lbl in test_labels], dtype=np.int64)
    manifest: dict[str, Any] = {
        "train_sha256": train_sha, "test_sha256": test_sha, "n_train": int(y_train.shape[0]),
        "n_test": int(y_test.shape[0]), "n_classes": len(class_labels), "D": int(n_channels),
        "is_variable_length": is_varlen, "has_missing": has_missing,
    }
    return ClassificationDataset(
        name=name, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        class_labels=class_labels, is_variable_length=is_varlen, has_missing=has_missing, manifest=manifest,
    )


def load_ucr_datasummary(csv_path: str | Path = _DEFAULT_UCR_SUMMARY) -> dict[str, UCRSummaryEntry]:
    """Load the UCR 128-dataset reference summary indexed by dataset name."""
    path = Path(csv_path) if Path(csv_path).is_absolute() else _REPO_ROOT / csv_path
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    entries: dict[str, UCRSummaryEntry] = {}
    for _, row in df.iterrows():
        name = str(row["Name"]).strip()
        entries[name] = UCRSummaryEntry(
            int(row["ID"]), str(row["Type"]).strip(), name, int(row["Train"]), int(row["Test"]),
            int(row["Class"]), _parse_opt_int(row["Length"]), _parse_opt_float(row["ED (w=0)"]),
            _parse_opt_float(row["DTW (learned_w)"]), _parse_opt_float(row["DTW (w=100)"]),
            _parse_opt_float(row["Default rate"]),
        )
    return entries


def validate_ucr_file_integrity(
    path: str | Path, expected_rows: int | None = None, expected_sha256: str | None = None,
) -> str:
    """Validate file existence, absence of binary/HTML corruption, SHA-256, and row count."""
    file_path = Path(path)
    if not file_path.is_file():
        raise DataCorruptionError(f"Dataset file does not exist: {file_path}")
    raw = file_path.read_bytes()
    if not raw or b"\x00" in raw:
        raise DataCorruptionError(f"Dataset file is empty or contains binary null bytes: {file_path}")
    raw_lower = raw.lower()
    if any(marker in raw_lower for marker in _HTML_MARKERS):
        raise DataCorruptionError(f"HTML/error payload marker detected in {file_path}")
    sha256 = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256.lower():
        raise ManifestMismatchError(f"SHA-256 mismatch for {file_path}: {sha256} != {expected_sha256.lower()}")
    if expected_rows is not None:
        line_count = sum(1 for ln in raw.splitlines() if ln.strip())
        if line_count != expected_rows:
            raise DataCorruptionError(f"Row count mismatch in {file_path}: {line_count} != {expected_rows}")
    return sha256


def _read_ucr_tsv_rows(path: Path) -> tuple[list[str], list[np.ndarray]]:
    labels, series_list = [], []
    for line in _read_utf8_lines(path):
        tokens = line.strip().split()
        if not tokens:
            continue
        if len(tokens) < 2:
            raise DataCorruptionError(f"Malformed TSV row with fewer than 2 columns in {path}")
        labels.append(tokens[0])
        series_list.append(np.array([_parse_float_token(tok) for tok in tokens[1:]], dtype=np.float32))
    if not series_list:
        raise DataCorruptionError(f"No data rows found in {path}")
    return labels, series_list


def _strip_trailing_nans(row: np.ndarray, path: Path) -> np.ndarray:
    valid_idx = np.flatnonzero(~np.isnan(row))
    if valid_idx.size == 0:
        raise DataCorruptionError(f"All-NaN variable-length row encountered in {path}")
    return row[: int(valid_idx[-1]) + 1].reshape(1, -1)


def _has_varying_nan_padding(rows: list[np.ndarray]) -> bool:
    """Whether rows end in different numbers of NaNs, which is how the archive pads variable-length series."""
    return len({int(np.argmin(np.isnan(row[::-1]))) for row in rows}) > 1


def load_ucr_tsv_split(
    train_path: str | Path, test_path: str | Path, dataset_name: str | None = None,
    summary_map: dict[str, UCRSummaryEntry] | None = None,
    expected_train_sha256: str | None = None, expected_test_sha256: str | None = None,
    validate_summary: bool = True,
) -> ClassificationDataset:
    """Load and integrity-check a UCR train/test .tsv split.

    Without `dataset_name` the name comes from the file (`<Name>_TRAIN.tsv`), so the summary checks still apply.
    """
    train_p, test_p = Path(train_path), Path(test_path)
    name = dataset_name or train_p.stem.removesuffix("_TRAIN")
    entry: UCRSummaryEntry | None = None
    if summary_map is not None:
        entry = summary_map.get(name)
    elif validate_summary and (_REPO_ROOT / _DEFAULT_UCR_SUMMARY).is_file():
        entry = load_ucr_datasummary(_REPO_ROOT / _DEFAULT_UCR_SUMMARY).get(name)

    train_sha = validate_ucr_file_integrity(train_p, entry.n_train if entry else None, expected_train_sha256)
    test_sha = validate_ucr_file_integrity(test_p, entry.n_test if entry else None, expected_test_sha256)
    train_labels, train_rows = _read_ucr_tsv_rows(train_p)
    test_labels, test_rows = _read_ucr_tsv_rows(test_p)
    row_lengths = {r.shape[0] for r in train_rows} | {r.shape[0] for r in test_rows}
    is_varlen = len(row_lengths) > 1 or (
        entry.length is None if entry is not None else _has_varying_nan_padding([*train_rows, *test_rows])
    )
    if is_varlen:
        X_train: np.ndarray | list[np.ndarray] = [_strip_trailing_nans(r, train_p) for r in train_rows]
        X_test: np.ndarray | list[np.ndarray] = [_strip_trailing_nans(r, test_p) for r in test_rows]
        has_missing = bool(any(np.isnan(x).any() for x in X_train) or any(np.isnan(x).any() for x in X_test))
    else:
        seq_len = next(iter(row_lengths))
        if entry is not None and entry.length is not None and seq_len != entry.length:
            raise DataCorruptionError(f"Series length mismatch for {name}: {seq_len} != {entry.length}")
        X_train = np.stack(train_rows, axis=0)[:, None, :].astype(np.float32, copy=False)
        X_test = np.stack(test_rows, axis=0)[:, None, :].astype(np.float32, copy=False)
        has_missing = bool(np.isnan(X_train).any() or np.isnan(X_test).any())
    return _build_dataset(
        name, X_train, X_test, train_labels, test_labels, train_sha, test_sha, 1,
        is_varlen, has_missing, expected_n_classes=entry.n_classes if entry else None,
    )


def discover_local_ucr_datasets(ucr_root: str | Path = DEFAULT_UCR_ROOT, suffix: str = ".tsv") -> list[str]:
    """Names of all folders under ucr_root that hold <Name>_TRAIN and <Name>_TEST files (UEA archives use .ts)."""
    root = Path(ucr_root)
    if not root.is_dir():
        return []
    return sorted(
        d.name for d in root.iterdir() if all((d / f"{d.name}_{part}{suffix}").is_file() for part in ("TRAIN", "TEST"))
    )


def load_ucr_dataset_by_name(name: str, ucr_root: str | Path = DEFAULT_UCR_ROOT) -> ClassificationDataset:
    """Load one integrity-checked dataset from a local UCR archive folder."""
    folder = Path(ucr_root) / name
    return load_ucr_tsv_split(folder / f"{name}_TRAIN.tsv", folder / f"{name}_TEST.tsv", dataset_name=name)


def parse_uea_ts_file(ts_path: str | Path) -> tuple[np.ndarray | list[np.ndarray], np.ndarray | None, dict[str, Any]]:
    """Parse a UEA/sktime .ts file natively without aeon."""
    path = Path(ts_path)
    meta: dict[str, Any] = {"sha256": validate_ucr_file_integrity(path)}
    lines = _read_utf8_lines(path)
    data_start = -1
    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if stripped.lower() == "@data":
            data_start = idx + 1
            break
        if not stripped.startswith("@"):
            continue
        parts = stripped.split()
        directive, args = parts[0].lower(), parts[1:]
        if directive == "@problemname" and args:
            meta["problem_name"] = " ".join(args)
        elif directive in {"@timestamps", "@missing", "@univariate", "@equallength", "@targetlabel"} and args:
            meta[directive[1:]] = args[0].strip().lower() == "true"
        elif directive in {"@dimensions", "@serieslength"} and args:
            meta[directive[1:]] = int(args[0])
        elif directive == "@classlabel" and args:
            meta["classlabel"] = args[0].strip().lower() == "true"
            if len(args) > 1:
                meta["class_values"] = tuple(args[1:])
    if data_start < 0:
        raise DataCorruptionError(f"Missing @data directive in .ts file: {path}")

    has_label = bool(meta.get("classlabel", False) or meta.get("targetlabel", False))
    expected_dims: int | None = meta.get("dimensions")
    cases, raw_labels = [], []
    for raw_line in lines[data_start:]:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        segments = stripped.split(":")
        if has_label:
            if len(segments) < 2:
                raise DataCorruptionError(f"Missing label segment in .ts row in {path}")
            raw_labels.append(segments[-1].strip())
        dim_segments = segments[:-1] if has_label else segments
        if expected_dims is not None and len(dim_segments) != expected_dims:
            raise DataCorruptionError(f"Expected {expected_dims} dimensions, got {len(dim_segments)} in {path}")
        expected_dims = len(dim_segments)
        channels = [
            np.array([_parse_float_token(t) for t in seg.split(",") if t.strip()], dtype=np.float32)
            for seg in dim_segments
        ]
        if any(ch.size == 0 for ch in channels) or len({ch.shape[0] for ch in channels}) != 1:
            raise DataCorruptionError(f"Empty or mismatched channel lengths in {path}")
        cases.append(np.stack(channels, axis=0))
    if not cases:
        raise DataCorruptionError(f"No data cases parsed from {path}")
    is_varlen = len({c.shape[1] for c in cases}) > 1
    X: np.ndarray | list[np.ndarray] = cases if is_varlen else np.stack(cases, axis=0).astype(np.float32, copy=False)
    has_missing = bool(any(np.isnan(c).any() for c in cases)) if is_varlen else bool(np.isnan(X).any())
    meta.update(n_cases=len(cases), D=cases[0].shape[0], is_variable_length=is_varlen, has_missing=has_missing)
    return X, (np.array(raw_labels, dtype=object) if has_label else None), meta


def load_uea_ts_split(
    train_path: str | Path, test_path: str | Path, dataset_name: str | None = None,
) -> ClassificationDataset:
    """Load a UEA multivariate train/test .ts split into a ClassificationDataset."""
    train_p, test_p = Path(train_path), Path(test_path)
    X_train, y_train_raw, train_meta = parse_uea_ts_file(train_p)
    X_test, y_test_raw, test_meta = parse_uea_ts_file(test_p)
    if y_train_raw is None or y_test_raw is None:
        raise DataCorruptionError(f"UEA .ts split requires @classlabel/@targetlabel in {train_p} and {test_p}")
    if train_meta["D"] != test_meta["D"]:
        raise DataCorruptionError(f"Channel count mismatch: {train_meta['D']} != {test_meta['D']}")
    is_varlen = isinstance(X_train, list) or isinstance(X_test, list) or (X_train.shape[2] != X_test.shape[2])
    X_tr_out = (X_train if isinstance(X_train, list) else list(X_train)) if is_varlen else X_train
    X_te_out = (X_test if isinstance(X_test, list) else list(X_test)) if is_varlen else X_test
    name = dataset_name or str(train_meta.get("problem_name") or train_p.stem.removesuffix("_TRAIN"))
    return _build_dataset(
        name, X_tr_out, X_te_out,
        [str(v) for v in y_train_raw.tolist()], [str(v) for v in y_test_raw.tolist()],
        train_meta["sha256"], test_meta["sha256"], int(train_meta["D"]), is_varlen,
        bool(train_meta["has_missing"] or test_meta["has_missing"]), ordered_classes=train_meta.get("class_values"),
    )
