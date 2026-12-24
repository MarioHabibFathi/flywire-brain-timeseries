"""On-demand benchmark downloads into the workspace: UCR/UEA through aeon, Monash .tsf files from Zenodo."""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
import uuid
import zipfile
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

from biocrrl.core.exceptions import DataCorruptionError
from biocrrl.data.monash import _validate_tsf_bytes

ZENODO_FILE_URL = "https://zenodo.org/records/{record}/files/{name}.zip"
# Monash datasets with published results that aeon's catalogue lacks; record ids from forecastingdata.org, file
# names checked against the Zenodo API on 2026-12-22.
EXTRA_MONASH_RECORDS: dict[str, int] = {
    "bitcoin_dataset_with_missing_values": 5121965, "bitcoin_dataset_without_missing_values": 5122101,
    "rideshare_dataset_with_missing_values": 5122114, "rideshare_dataset_without_missing_values": 5122232,
    "temperature_rain_dataset_with_missing_values": 5129073,
    "temperature_rain_dataset_without_missing_values": 5129091,
    "vehicle_trips_dataset_with_missing_values": 5122535, "vehicle_trips_dataset_without_missing_values": 5122537,
}
_CHUNK = 1 << 20
_TIMEOUT_S = 60  # Per network read: a stalled connection fails instead of freezing the page.


@contextmanager
def _temp_dir_on(folder: Path) -> Any:
    """Point Python's temporary files at `folder` (aeon unpacks its zip through tempfile)."""
    folder.mkdir(parents=True, exist_ok=True)
    previous, tempfile.tempdir = tempfile.tempdir, str(folder)
    try:
        yield
    finally:
        tempfile.tempdir = previous


def download_classification(name: str, extract_path: str | Path, tmp_dir: str | Path) -> None:
    """Download one UCR or UEA dataset with aeon into extract_path/<name>/ (as <name>_TRAIN.ts and _TEST.ts)."""
    from aeon.datasets import load_classification

    with _temp_dir_on(Path(tmp_dir)):
        load_classification(name, extract_path=str(extract_path))


def uea_dataset_names(fallback: tuple[str, ...] = ()) -> list[str]:
    """The 30 official UEA multivariate datasets, from aeon when it is installed."""
    try:
        from aeon.datasets.tsc_datasets import multivariate
    except ImportError:
        return list(fallback)
    return sorted(multivariate)


def monash_catalogue() -> dict[str, int]:
    """Monash archive file names mapped to their Zenodo record ids (aeon's list plus EXTRA_MONASH_RECORDS)."""
    try:
        from aeon.datasets.tsf_datasets import tsf_all
    except ImportError:
        tsf_all = {}
    return dict(sorted({**tsf_all, **EXTRA_MONASH_RECORDS}.items()))


def download_monash_tsf(
    name: str, record: int, target_dir: str | Path, tmp_dir: str | Path,
    opener: Callable[[str], BinaryIO] | None = None,
) -> Path:
    """Fetch <name>.zip from Zenodo, keep only <name>.tsf, check it, and move it to target_dir/<name>.tsf.

    The archive is written under tmp_dir and removed afterwards; nothing is written elsewhere.
    """
    target = Path(target_dir) / f"{name}.tsf"
    scratch = Path(tmp_dir) / f"monash_{uuid.uuid4().hex}"
    scratch.mkdir(parents=True)
    try:
        archive = scratch / f"{name}.zip"
        url = ZENODO_FILE_URL.format(record=int(record), name=name)
        response_cm = opener(url) if opener else urllib.request.urlopen(url, timeout=_TIMEOUT_S)
        with response_cm as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out, _CHUNK)
        with zipfile.ZipFile(archive) as zf:
            members = [m for m in zf.namelist() if m.lower().endswith(".tsf") and not m.endswith("/")]
            wanted = next((m for m in members if Path(m).name == f"{name}.tsf"), members[0] if members else None)
            if wanted is None:
                raise ValueError(f"The Zenodo archive of {name} contains no .tsf file.")
            extracted = scratch / f"{name}.tsf"
            with zf.open(wanted) as src, extracted.open("wb") as out:  # Read by name: no path from the zip is used.
                shutil.copyfileobj(src, out, _CHUNK)
        text = _validate_tsf_bytes(extracted)[1]  # Rejects empty, binary and HTML error payloads.
        if not any(line.strip().lower() == "@data" for line in text.splitlines()):
            raise DataCorruptionError(f"{wanted} in the Zenodo archive of {name} has no @data section.")
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(extracted, target)
        return target
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
