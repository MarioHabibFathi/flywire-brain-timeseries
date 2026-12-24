"""v14.5 D1-D3: downloads (mocked, no network), upload split controls and chaos parameters."""

from __future__ import annotations

import io
import shutil
import tempfile
import uuid
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from biocrrl.app import dataset_sources as src
from biocrrl.core.exceptions import DataCorruptionError
from biocrrl.data import downloads
from biocrrl.experiments import dataset_loaders as dl

ROOT = Path(__file__).resolve().parents[1]
TSF = ("@relation toy\n@attribute series_name string\n@frequency daily\n@horizon 2\n@missing false\n"
       "@equallength true\n@data\nT1:1,2,3,4,5,6,7,8,9,10,11,12\n")


@pytest.fixture
def folder() -> Iterator[Path]:
    path = ROOT / ".tmp" / f"test_dl_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _zip(members: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, text in members.items():
            zf.writestr(name, text)
    return buf.getvalue()


def _opener(payload: bytes, urls: list[str]) -> Any:
    def opener(url: str) -> io.BytesIO:
        urls.append(url)
        return io.BytesIO(payload)

    return opener


# ---------------------------------------------------------------- D1
def test_d1_monash_download_keeps_only_the_checked_tsf(folder: Path) -> None:
    urls: list[str] = []
    payload = _zip({"nested/toy_dataset.tsf": TSF, "README.txt": "x"})
    out = downloads.download_monash_tsf("toy_dataset", 4656110, folder / "monash", folder / "tmp",
                                        opener=_opener(payload, urls))
    assert out == folder / "monash" / "toy_dataset.tsf" and out.read_text(encoding="utf-8") == TSF
    assert urls == ["https://zenodo.org/records/4656110/files/toy_dataset.zip"]
    assert list((folder / "tmp").iterdir()) == []  # The archive and its scratch folder are removed.
    assert dl.read_monash_file(out).series[0].y_train.size == 10


@pytest.mark.parametrize(("members", "error"), [
    ({"a.txt": "x"}, ValueError), ({"toy.tsf": "not a tsf"}, DataCorruptionError),
    ({"toy.tsf": "<html><body>Error 404</body></html>"}, DataCorruptionError),
])
def test_d1_bad_archives_leave_nothing_behind(folder: Path, members: dict[str, str], error: type) -> None:
    with pytest.raises(error):
        downloads.download_monash_tsf("toy", 1, folder / "monash", folder / "tmp", opener=_opener(_zip(members), []))
    assert not (folder / "monash" / "toy.tsf").exists() and list((folder / "tmp").iterdir()) == []


def test_d1_aeon_download_writes_its_temporary_files_on_d(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    import aeon.datasets

    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(aeon.datasets, "load_classification",
                        lambda name, extract_path: seen.append((tempfile.gettempdir(), extract_path)))
    before = tempfile.tempdir
    downloads.download_classification("ECG200", folder / "cache", folder / "tmp")
    assert seen == [(str(folder / "tmp"), str(folder / "cache"))] and tempfile.tempdir == before


def test_d1_catalogues() -> None:
    names = downloads.monash_catalogue()
    assert len(names) >= 61 and names["nn5_daily_dataset_with_missing_values"] == 4656110
    assert names["bitcoin_dataset_without_missing_values"] == 5122101  # Not in aeon's list.
    assert len(downloads.uea_dataset_names()) == 30 and "BasicMotions" in downloads.uea_dataset_names()


# ---------------------------------------------------------------- D2
def test_d2_random_split_is_seeded_and_never_empties_a_side() -> None:
    labels = ["a"] * 9 + ["b"]
    train, test = src.random_split(labels, 0.8, seed=3)
    assert (len(train), len(test)) == (8, 2) and not set(train) & set(test)
    np.testing.assert_array_equal(train, src.random_split(labels, 0.8, seed=3)[0])
    assert len(src.random_split(labels, 0.99, seed=0)[1]) == 1
    with pytest.raises(ValueError, match="single series"):
        src.random_split(["a"], 0.5, 0)


def test_d2_unstratified_upload_warns_about_missing_classes() -> None:
    labels = [b"rare"] + [b"a", b"b"] * 6
    rows = b"".join(b"%s,%d,%d\n" % (lab, i, i + 1) for i, lab in enumerate(labels))
    seen = []
    for seed in range(20):
        try:
            bundle = src.load_classification_upload(
                train_name="x.csv", train_bytes=rows, test_name=None, test_bytes=None, label_column=src.FIRST_COLUMN,
                train_ratio=0.5, seed=seed, stratified=False)
        except ValueError as exc:  # A split that leaves TRAIN with one class is refused, as it should be.
            assert "at least 2 classes" in str(exc)
            continue
        assert bundle.metadata["split"] == {"train_ratio": 0.5, "stratified": False, "seed": seed}
        seen += bundle.metadata["warnings"]
    assert any("left class(es) rare out of TRAIN" in w for w in seen)
    assert any("left class(es) rare out of TEST" in w for w in seen)


# ---------------------------------------------------------------- D3
def test_d3_chaos_parameters_reach_the_generator() -> None:
    base = dl.load_chaos(system="Mackey-Glass (Protocol A)", n_train=300, n_test=50, horizon=10)
    slow = dl.load_chaos(system="Mackey-Glass (Protocol A)", n_train=300, n_test=50, horizon=10, tau_stationary=30.0)
    assert base.lyapunov_max is not None and slow.lyapunov_max is None
    assert not np.allclose(base.y_train, slow.y_train) and slow.metadata["chaos_settings"]["tau_stationary"] == 30.0
    assert any("Valid Prediction Time is not reported" in w for w in slow.metadata["warnings"])
    wide = dl.load_chaos(system="Lorenz-96 (Protocol A)", n_train=200, n_test=30, horizon=5, dim=12)
    assert wide.y_train.shape == (12, 200)


def test_d3_drift_range_and_json_lists() -> None:
    drift = dl.load_chaos(system="Mackey-Glass (drifting tau, Protocol B)", n_train=300, n_test=400, horizon=10,
                          tau_drift_range=(20.0, 45.0))
    assert 20.0 <= drift.metadata["drift"]["stream_min"] and drift.metadata["drift"]["stream_max"] <= 45.0
    assert drift.metadata["drift"]["stream_max"] > 30.0
    listed = dl.load_chaos(system="Mackey-Glass (drifting tau, Protocol B)", n_train=300, n_test=50, horizon=10,
                           tau_drift_range=[17.0, 30.0])  # As read back from a batch JSON file.
    assert listed.lyapunov_max is not None


def _panel() -> None:
    import streamlit as st

    from biocrrl.app.dataset_panel import render_dataset_panel

    st.session_state["out"] = render_dataset_panel(st, "forecasting")


def test_d3_panel_controls_set_tau_and_dimension() -> None:
    app = AppTest.from_function(_panel, default_timeout=60).run()
    app.slider(key="dataset_panel_chaos_tau_stationary_Mackey-Glass (Protocol A)").set_value(30.0).run()
    assert not app.exception and app.session_state["out"].metadata["chaos_settings"]["tau_stationary"] == 30.0
    app.selectbox(key="dataset_panel_chaos_system").select("Lorenz-96 (Protocol A)").run()
    app.slider(key="dataset_panel_chaos_dim_Lorenz-96 (Protocol A)").set_value(10).run()
    assert app.session_state["out"].y_train.shape[0] == 10
