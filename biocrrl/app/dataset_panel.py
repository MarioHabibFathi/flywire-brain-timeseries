"""Dataset selection panel: a registry of sources, each pairing its widgets with a cached loader."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from biocrrl.app import dataset_controls as dc
from biocrrl.app import dataset_sources as src
from biocrrl.app.contracts import DATA_DIR, LoadedDatasetBundle, TaskType
from biocrrl.core.exceptions import BioCRRLError
from biocrrl.data import downloads
from biocrrl.experiments.dataset_loaders import (  # Re-exported: tests and older callers import them from here.
    CHAOS_SYSTEMS,
    UCR_ROOTS,
    class_counts,
    load_chaos,
    load_synthetic,
)

__all__ = ["CHAOS_SYSTEMS", "SOURCES", "class_counts", "load_chaos", "load_synthetic", "render_dataset_panel"]
_KEY = "dataset_panel_"
_UCR_FAVOURITES = ("ECG200", "GunPoint")
_UEA_QUICK_PICKS = (
    "BasicMotions", "Epilepsy", "ERing", "HandMovementDirection", "JapaneseVowels", "Libras", "NATOPS",
    "RacketSports", "UWaveGestureLibrary",
)
_CUSTOM, _UPLOAD, _PATH = "Other (type a name)", "Upload a .tsf file", "Custom path"
_PERCENT, _LAST_ROWS = "Train / Test percentage", "Exact test length (last N rows)"
_USER_ERRORS = (BioCRRLError, ValueError, OSError)
Request = dict[str, Any]


# --- Widgets: each returns the loader's keyword arguments, or None while input is incomplete ------------------
def _int(st: Any, label: str, low: int, high: int, value: int, key: str, step: int = 1) -> int:
    return int(st.slider(label, low, high, value, step=step, key=_KEY + key))


def _scan(st: Any, root: str | Path, suffix: str) -> list[str]:
    return st.cache_data(ttl=60, show_spinner=False)(src.scan_archive)(str(root), suffix)


def _default_ucr_root() -> Path:
    return next((p for p in UCR_ROOTS if p.is_dir()), UCR_ROOTS[-1])


def _ucr_tags(name: str) -> str:
    entry = src.ucr_reference()[0].get(name)
    if entry is None:
        return "Not listed in the official UCR summary."
    return (f"{entry.n_classes} classes | {entry.n_train} train / {entry.n_test} test | "
            f"length {entry.length or 'varies'} | {entry.dataset_type}")


def _archive_request(name: str, roots: tuple[str | Path, ...]) -> Request | None:
    found = src.locate_archive(name, roots)
    if found is None:
        return None
    folder, suffix = found
    return {"root": str(folder), "name": name, "suffix": suffix, "stamp": src.file_stamp(*src.split_paths(folder, name, suffix))}


def _pick_archive(st: Any, label: str, names: list[str], local: set[str], favourites: tuple[str, ...], key: str) -> str:
    default = next((names.index(n) for n in favourites if n in names), 0)
    return st.selectbox(label, names, index=default, key=_KEY + key, format_func=lambda n: dc.availability(n, local))


def _fetch_archive(st: Any, name: str, roots: tuple[str | Path, ...], key: str) -> Request | None:
    """Locate a UCR/UEA dataset on disk, or offer to download it with aeon."""
    if found := _archive_request(name, roots):
        return found
    downloaded = dc.offer_download(st, name, str(src.AEON_CACHE), f"Download {name} with aeon", key,
                                   lambda: src.download_aeon(name) or True)
    if not downloaded:
        return None
    if not (found := _archive_request(name, roots)):
        raise ValueError(f"The download of {name} contained no {name}_TRAIN / _TEST pair.")
    return found


def _render_ucr(st: Any) -> Request | None:
    root = st.text_input("UCR Root Folder", str(_default_ucr_root()), key=_KEY + "ucr_root").strip()
    roots = (root, DATA_DIR / "ucr", src.AEON_CACHE)
    if root and not Path(root).is_dir():
        st.warning(f"{root} is not a folder; only downloaded datasets are available.")
    local = {*_scan(st, root, ".tsv"), *_scan(st, DATA_DIR / "ucr", ".tsv"), *_scan(st, src.AEON_CACHE, ".ts"),
             *_scan(st, src.AEON_CACHE, ".tsv")}
    names = sorted({*src.ucr_reference()[0], *local}, key=str.lower)
    name = _pick_archive(st, f"Choose UCR Dataset ({len(names)} available)", names, local, _UCR_FAVOURITES, "ucr_name")
    st.caption(_ucr_tags(name))
    return _fetch_archive(st, name, roots, "ucr_download")


def _render_uea(st: Any) -> Request | None:
    root = st.text_input("UEA Root Folder", str(DATA_DIR / "uea"), key=_KEY + "uea_root").strip()
    roots = (root, src.AEON_CACHE)
    local = {*_scan(st, root, ".ts"), *_scan(st, src.AEON_CACHE, ".ts")}
    official = st.cache_data(show_spinner=False)(downloads.uea_dataset_names)(_UEA_QUICK_PICKS)
    names = [*sorted({*official, *_scan(st, root, ".ts")}, key=str.lower), _CUSTOM]
    name = _pick_archive(st, f"Choose UEA Dataset ({len(names) - 1} listed)", names, local, ("BasicMotions",), "uea_name")
    if name == _CUSTOM:
        name = st.text_input("Dataset name", key=_KEY + "uea_custom").strip()
        if not name:
            return None
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Dataset names contain only letters, digits, '-' and '_'.")
    return _fetch_archive(st, name, roots, "uea_download")


def _render_upload(st: Any) -> Request | None:
    kinds = [suffix[1:] for suffix in src.UPLOAD_PARSERS]
    train = st.file_uploader("TRAIN file (or a single file to split)", type=kinds, key=_KEY + "up_train")
    test = st.file_uploader("TEST file (optional)", type=kinds, key=_KEY + "up_test")
    if train is None:
        st.caption("One series per row. .npz files hold X_train/y_train (optionally X_test/y_test), or X/y.")
        return None
    content, label_column = train.getvalue(), src.FIRST_COLUMN
    if train.name.lower().endswith((".csv", ".tsv")):
        header = src.read_table(train.name, content)[0] or []
        columns = dict.fromkeys([src.FIRST_COLUMN, src.LAST_COLUMN, *filter(None, header)])
        label_column = st.selectbox("Label Column", list(columns), key=_KEY + "up_label")
    ratio, seed, stratified = 0.8, 42, True
    if test is None:
        ratio = float(st.slider("Train/Test Split Ratio (train share)", 0.1, 0.9, 0.8, step=0.05, key=_KEY + "up_ratio"))
        stratified = bool(st.checkbox("Stratified split (preserve class imbalance)", True, key=_KEY + "up_stratified"))
        seed = int(st.number_input("Split seed", 0, 999_999, 42, key=_KEY + "up_seed"))
        st.caption("Ignored when an .npz already contains X_test.")
    return {"train_name": train.name, "train_bytes": content, "test_name": test.name if test else None,
            "test_bytes": test.getvalue() if test else None, "label_column": label_column,
            "train_ratio": ratio, "seed": seed, "stratified": stratified}


def _render_synthetic(st: Any) -> Request:
    return {
        "n_train": _int(st, "Train Samples", 20, 1000, 100, "syn_train"),
        "n_test": _int(st, "Test Samples", 10, 500, 50, "syn_test"),
        "length": _int(st, "Length T", 24, 500, 100, "syn_length"),
        "channels": _int(st, "Channels D", 1, 16, 1, "syn_channels"),
        "classes": _int(st, "Classes C", 2, 10, 2, "syn_classes"),
        "imbalance": float(st.slider("Class Imbalance Ratio (largest : smallest)", 1.0, 10.0, 1.0, step=0.5,
                                     key=_KEY + "syn_imbalance")),
        "noise_std": float(st.slider("Noise Std", 0.0, 2.0, 0.1, step=0.05, key=_KEY + "syn_noise")),
        "seed": int(st.number_input("Data seed", 0, 999_999, 42, key=_KEY + "syn_seed")),
    }


def _render_chaos(st: Any) -> Request:
    system = st.selectbox("Dynamical System", list(CHAOS_SYSTEMS), key=_KEY + "chaos_system")
    return {
        "system": system,
        "n_train": _int(st, "Train Length", 200, 5000, 1000, "chaos_train", step=50),
        "n_test": _int(st, "Test / Stream Length", 24, 2000, 200, "chaos_test"),
        "horizon": _int(st, "Forecast Horizon H", 1, 200, 24, "chaos_horizon"),
        **dc.render_controls(st, system),
    }


def _render_monash(st: Any) -> Request | None:
    folder = src.MONASH_DIR
    files = {p.name: str(p) for p in sorted(folder.glob("*.tsf"))}
    catalogue = {f"{n}.tsf": r for n, r in st.cache_data(show_spinner=False)(downloads.monash_catalogue)().items()}
    options = [*sorted({*files, *catalogue}, key=str.lower), _PATH, _UPLOAD]
    choice = st.selectbox("Monash File", options, key=_KEY + "monash_file", format_func=lambda n: (
        n if n in (_PATH, _UPLOAD) else dc.availability(n, set(files))))
    content = None
    if choice == _UPLOAD:
        upload = st.file_uploader("Monash .tsf file", type=["tsf"], key=_KEY + "monash_upload")
        path, content = (upload.name, upload.getvalue()) if upload else ("", None)
    elif choice in catalogue and choice not in files:
        name = choice.removesuffix(".tsf")
        fetched = dc.offer_download(st, choice, str(folder), f"Download {choice} from Monash Zenodo", "monash_download",
                                    lambda: src.download_monash(name, catalogue[choice]))
        if fetched is None:
            return None
        path = str(fetched)
    else:
        path = files.get(choice) or st.text_input("Path to a .tsf file", key=_KEY + "monash_path").strip()
    if not path:
        st.caption(f"Files placed in {folder} are listed automatically.")
        return None
    if content is None and not Path(path).is_file():
        raise ValueError(f"No file at {path}.")
    horizon = int(st.number_input("Horizon override (0 = official)", 0, 10_000, 0, key=_KEY + "monash_horizon"))
    file = {"path": path, "stamp": () if content is not None else src.file_stamp(path), "content": content,
            "horizon": horizon or None}
    last = len(src.read_monash(**file).series) - 1
    index = st.number_input(f"Series Index (0 .. {last})", 0, last, 0, key=f"{_KEY}monash_index_{path}_{last}")
    return {**file, "index": int(index)}


def _render_series_upload(st: Any) -> Request | None:
    upload = st.file_uploader("Time series table (rows in time order)", type=["csv", "tsv"], key=_KEY + "series_file")
    if upload is None:
        return None
    content = upload.getvalue()
    numeric = list(src.numeric_columns(upload.name, content))
    if not numeric:
        raise ValueError(f"{upload.name} has no numeric column.")
    columns = st.multiselect("Target Columns", numeric, default=numeric[:1], key=f"{_KEY}series_columns_{upload.name}")
    total = int(next(iter(src.numeric_columns(upload.name, content).values())).size)
    st.caption(f"Total rows in file: {total:,}")
    if total <= src.MIN_TRAIN_STEPS:
        raise ValueError(f"{upload.name} has {total} rows; more than {src.MIN_TRAIN_STEPS} are needed.")
    method = st.radio("Test split method", [_PERCENT, _LAST_ROWS], horizontal=True, key=_KEY + "series_method")
    if method == _PERCENT:
        share = int(st.slider("Train share (%)", 50, 95, 80, key=_KEY + "series_share"))
        n_test = max(1, round((1 - share / 100) * total))
    else:
        most = total - src.MIN_TRAIN_STEPS
        n_test = int(st.number_input("Test Length (last rows)", 1, most, min(24, most), key=_KEY + "series_test"))
    horizon = int(st.number_input("Forecast Horizon H", 1, 10_000, 24, key=_KEY + "series_horizon"))
    if horizon > n_test:
        st.warning(f"The horizon ({horizon}) is longer than the test part, so it is shortened to {n_test}.")
        horizon = n_test
    st.caption(f"Chronological split -> Train: {total - n_test:,} steps | Test: {n_test:,} steps | Horizon H: {horizon}")
    season = int(st.number_input("Seasonality for MASE (0 = none)", 0, 10_000, 0, key=_KEY + "series_season"))
    if not columns:
        st.info("Select at least one target column.")
        return None
    return {"file_name": upload.name, "content": content, "columns": tuple(columns), "n_test": n_test,
            "horizon": horizon, "seasonality": season or None}


@dataclass(frozen=True)
class DatasetSource:
    """Strategy for one source: render(st) -> loader kwargs or None; load(**kwargs) -> bundle."""

    render: Callable[[Any], Request | None]
    load: Callable[..., LoadedDatasetBundle]


SOURCES: dict[tuple[TaskType, str], DatasetSource] = {
    ("classification", "UCR Archive 2018 (Local)"): DatasetSource(_render_ucr, src.load_archive),
    ("classification", "UEA Multivariate / aeon Archive"): DatasetSource(_render_uea, src.load_archive),
    ("classification", "Upload Custom Dataset"): DatasetSource(_render_upload, src.load_classification_upload),
    ("classification", "Synthetic Benchmark Generator"): DatasetSource(_render_synthetic, load_synthetic),
    ("forecasting", "Chaotic Dynamical Systems"): DatasetSource(_render_chaos, load_chaos),
    ("forecasting", "Monash Forecasting Archive (.tsf)"): DatasetSource(_render_monash, src.load_monash),
    ("forecasting", "Upload Custom Time Series"): DatasetSource(_render_series_upload, src.load_series_upload),
}


def _dispatch(task_type: TaskType, label: str, request: Request) -> LoadedDatasetBundle:
    return SOURCES[task_type, label].load(**request)


def _load_cached(st: Any, task_type: TaskType, label: str, request: Request) -> LoadedDatasetBundle:
    """Return the session's bundle when nothing changed; otherwise go through st.cache_data."""
    key, held = (task_type, label, request), st.session_state.get(_KEY + "bundle")
    if held is None or held[0] != key:
        load = st.cache_data(max_entries=4, show_spinner="Loading dataset...")(_dispatch)
        held = st.session_state[_KEY + "bundle"] = (key, load(*key))
    return held[1]


def describe_bundle(bundle: LoadedDatasetBundle) -> str:
    """One-line summary of what was loaded."""
    meta = bundle.metadata
    if bundle.task_type == "classification":
        shape = (f"{len(bundle.y_train)} train / {len(bundle.y_test)} test, {len(meta['class_labels'])} classes, "
                 f"{bundle.X_train[0].shape[0]} channel(s)")
        text = shape + (", contains missing values" if meta.get("has_missing") else "")
        if split := meta.get("split"):
            share = round(100 * split["train_ratio"])
            text += (f". {share}% / {100 - share}% {'stratified' if split['stratified'] else 'random'} split -> "
                     f"{len(bundle.y_train)} train / {len(bundle.y_test)} test samples")
        return text
    text = (f"{bundle.y_train.shape[1]} train / {bundle.y_test.shape[1]} test steps, {bundle.y_train.shape[0]} "
            f"channel(s), horizon {meta['horizon']}, protocol {meta['protocol']}")
    if drift := meta.get("drift"):
        text += (f". {drift['parameter']} is {drift['train']:g} in training, jumps to {drift['stream_start']:.2f} at "
                 f"the forecast origin, then stays within {drift['stream_min']:.2f}-{drift['stream_max']:.2f}")
    return text


def render_dataset_panel(st: Any, task_type: TaskType) -> LoadedDatasetBundle | None:
    """Render the source picker and its inputs; return the loaded bundle, or None if there is none yet."""
    st.subheader("1. Dataset Selection")
    labels = [label for task, label in SOURCES if task == task_type]
    no_ucr = task_type == "classification" and not _default_ucr_root().is_dir()
    label = st.selectbox("Data Source", labels, index=len(labels) - 1 if no_ucr else 0, key=f"{_KEY}source_{task_type}")
    try:
        request = SOURCES[task_type, label].render(st)
        if request is None:
            return None
        bundle = _load_cached(st, task_type, label, request)
    except _USER_ERRORS as exc:
        st.error(f"Could not load the dataset: {exc}")
        return None
    st.caption(f"**{bundle.name}**: {describe_bundle(bundle)}")
    for warning in bundle.metadata["warnings"]:
        st.warning(warning)
    return bundle
