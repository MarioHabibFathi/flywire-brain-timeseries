"""Dataset panel: loaders, validation, caching and rendering for every source."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import pytest

from biocrrl.app import dataset_panel as panel
from biocrrl.app import dataset_sources as src
from biocrrl.app.contracts import TMP_DIR

UCR_ROOT = Path("F:/Stage/UCRArchive_2018")
needs_ucr = pytest.mark.skipif(not UCR_ROOT.is_dir(), reason="UCR archive is not mounted")
TS_TEXT = (
    "@problemName Toy\n@univariate false\n@dimensions 2\n@equalLength true\n@seriesLength 3\n@classLabel true a b\n"
    "@data\n1,2,3:4,5,6:a\n3,2,1:6,5,4:b\n"
)


@pytest.fixture
def workdir():
    TMP_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ds_panel_", dir=TMP_DIR) as folder:
        yield Path(folder)


def _write_pair(root: Path, name: str, suffix: str, text: str) -> None:
    (root / name).mkdir(parents=True)
    for path in src.split_paths(root, name, suffix):
        path.write_text(text, encoding="utf-8")


def _upload(train: tuple[str, bytes], test: tuple[str, bytes] | None = None, label: str = src.FIRST_COLUMN, **kw):
    return src.load_classification_upload(
        train_name=train[0], train_bytes=train[1], test_name=test[0] if test else None,
        test_bytes=test[1] if test else None, label_column=label, **{"train_ratio": 0.7, "seed": 1, **kw})


def _npz(**arrays) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


# --- Archives ---
@needs_ucr
def test_real_ucr_fixed_and_variable_length() -> None:
    names = src.scan_archive(str(UCR_ROOT), ".tsv")
    assert {"ECG200", "PLAID"} <= set(names) and len(names) == 128
    ecg = src.load_archive(root=str(UCR_ROOT), name="ECG200", suffix=".tsv", stamp=())
    assert ecg.X_train.shape == (100, 1, 96) and ecg.X_test.shape == (100, 1, 96)
    assert ecg.official_baselines["1-NN ED"] == pytest.approx(0.88)
    plaid = src.load_archive(root=str(UCR_ROOT), name="PLAID", suffix=".tsv", stamp=())
    assert isinstance(plaid.X_train, list) and len(plaid.X_train) == len(plaid.y_train) == 537
    assert len({x.shape[1] for x in plaid.X_train}) > 1 and not any(np.isnan(x).any() for x in plaid.X_train)


def test_ucr_name_is_passed_so_integrity_checks_run(workdir) -> None:
    _write_pair(workdir, "ECG200", ".tsv", "1\t0.1\t0.2\n2\t0.3\t0.4\n")
    with pytest.raises(panel.BioCRRLError, match="Row count"):
        src.load_archive(root=str(workdir), name="ECG200", suffix=".tsv", stamp=())


def test_uea_local_and_no_baseline_for_other_splits(workdir) -> None:
    _write_pair(workdir, "GunPoint", ".ts", TS_TEXT)
    bundle = src.load_archive(root=str(workdir), name="GunPoint", suffix=".ts", stamp=())
    assert bundle.X_train.shape == (2, 2, 3) and bundle.official_baselines == {}


def test_aeon_download_stays_off_c_drive(monkeypatch, workdir) -> None:
    import aeon.datasets

    seen = {}
    monkeypatch.setattr(src, "AEON_CACHE", workdir)
    monkeypatch.setattr(aeon.datasets, "load_classification",
                        lambda name, extract_path: seen.update(name=name, path=extract_path, tmp=tempfile.gettempdir()))
    before = tempfile.tempdir
    src.download_aeon("BasicMotions")
    assert seen == {"name": "BasicMotions", "path": str(workdir), "tmp": str(TMP_DIR)}
    assert tempfile.tempdir == before


# --- Classification upload ---
def test_upload_tables_labels_padding_and_named_column() -> None:
    train = ("My_TRAIN.csv", b"kind,t0,t1,t2\nb,1,2,3\na,4,5,\nb,1,2,3\n")
    bundle = _upload(train, ("My_TEST.csv", b"kind,t0,t1,t2\na,1,2,3\n"), "kind")
    assert bundle.name == "My" and bundle.metadata["class_labels"] == ("a", "b")
    assert [x.shape for x in bundle.X_train] == [(1, 3), (1, 2), (1, 3)]
    assert bundle.y_train.tolist() == [1, 0, 1] and bundle.y_test.tolist() == [0]
    last = _upload(("x.tsv", b"1\t2\t1.0\n3\t4\t2.0\n"), ("y.tsv", b"5\t6\t2\n"), src.LAST_COLUMN)
    assert last.metadata["class_labels"] == ("1", "2") and last.y_test.tolist() == [1]
    np.testing.assert_array_equal(last.X_train[:, 0], [[1, 2], [3, 4]])


def test_upload_ts_and_npz() -> None:
    ts = _upload(("a.ts", TS_TEXT.encode()), ("b.ts", TS_TEXT.encode()))
    assert ts.X_train.shape == (2, 2, 3)
    X, y = np.random.default_rng(0).normal(size=(6, 2, 9)), np.array([0, 1] * 3)
    both = _upload(("d.npz", _npz(X_train=X, y_train=y, X_test=X[:2], y_test=y[:2])))
    assert both.X_train.shape == (6, 2, 9) and both.X_test.shape == (2, 2, 9)
    alone = _upload(("d.npz", _npz(X=X[:, 0], y=y)))
    assert alone.X_train.shape[1:] == (1, 9) and len(alone.X_train) + len(alone.X_test) == 6


@pytest.mark.parametrize(("train", "test", "message"), [
    (("a.csv", b""), None, "is empty"),
    (("a.csv", b"1,2,3\n2,x,3\n"), None, "row 2"),
    (("a.csv", b"1,2,3\n1,4,3\n"), None, "at least 2 classes"),
    (("a.csv", b"1,2\n,3\n"), None, "no class label"),
    (("a.csv", b"1,2\n2,?\n"), None, "entirely missing"),
    (("a.csv", b"1,2\n2,inf\n"), None, "infinite"),
    (("a.csv", b"1,2\n2,3\n"), None, "single sample"),
    (("a.txt", b"1,2\n"), None, "Unsupported file type"),
    (("a.csv", "é,2\n".encode("latin-1")), None, "UTF-8"),
    (("a.npz", b"junk"), None, "plain .npz"),
    (("a.npz", _npz(X=np.array([{}, {}], dtype=object), y=np.arange(2))), None, "pickled"),
    (("a.npz", _npz(X_train=np.ones((2, 3)))), None, "must hold"),
    (("a.npz", _npz(X=np.ones((2, 3)), y=np.arange(3))), None, "one y label per row"),
    (("a.ts", TS_TEXT.encode()), ("b.csv", b"a,1,2\nb,1,2\n"), "same number of channels"),
])
def test_upload_errors_are_clear(train, test, message) -> None:
    with pytest.raises(ValueError, match=message):
        _upload(train, test)


def test_named_column_missing_in_test_and_unseen_class() -> None:
    with pytest.raises(ValueError, match="no column named"):
        _upload(("a.csv", b"k,v\na,1\nb,2\n"), ("b.csv", b"a,1\n"), "k")
    bundle = _upload(("a.csv", b"1,2\n2,3\n"), ("b.csv", b"3,2\n"))
    assert any("never be predicted" in w for w in bundle.metadata["warnings"])


def test_stratified_split_is_seeded_and_keeps_singletons_in_train() -> None:
    labels = ["a"] * 10 + ["b"] * 2 + ["c"]
    train, test = src.stratified_split(labels, 0.8, 3)
    assert sorted([*train, *test]) == list(range(13))
    assert {labels[i] for i in train} == {"a", "b", "c"} and {labels[i] for i in test} == {"a", "b"}
    assert sum(labels[i] == "a" for i in train) == 8
    np.testing.assert_array_equal(train, src.stratified_split(labels, 0.8, 3)[0])
    assert not np.array_equal(train, src.stratified_split(labels, 0.8, 4)[0])


# --- Generators ---
def test_synthetic_is_deterministic_balanced_and_complete() -> None:
    args = {"n_train": 110, "n_test": 22, "length": 24, "channels": 3, "classes": 2, "imbalance": 10.0,
            "noise_std": 0.1, "seed": 5}
    one, two = panel.load_synthetic(**args), panel.load_synthetic(**args)
    np.testing.assert_array_equal(one.X_train, two.X_train)
    assert one.X_train.shape == (110, 3, 24) and one.X_train.dtype == np.float32
    assert np.bincount(one.y_train).tolist() == [100, 10] and np.bincount(one.y_test).tolist() == [20, 2]
    assert not np.array_equal(one.X_train, panel.load_synthetic(**{**args, "seed": 6}).X_train)
    crowded = panel.load_synthetic(**{**args, "n_train": 20, "n_test": 10, "classes": 10})
    assert set(crowded.y_train) == set(crowded.y_test) == set(range(10))
    assert any("too small" in w for w in crowded.metadata["warnings"])


@pytest.mark.parametrize("n,classes,ratio", [(20, 2, 10), (57, 7, 3.5), (10, 10, 10), (1000, 5, 1)])
def test_class_counts(n, classes, ratio) -> None:
    counts = panel.class_counts(n, classes, ratio)
    assert counts.sum() == n and counts.min() >= 1 and np.all(np.diff(counts) <= 1)


@pytest.mark.parametrize("system", list(panel.CHAOS_SYSTEMS))
def test_chaos_is_continuous_with_exact_lengths(system) -> None:
    bundle = panel.load_chaos(system=system, n_train=203, n_test=31, horizon=12)
    assert bundle.y_train.shape[1] == 203 and bundle.y_test.shape[1] == 31
    path = np.concatenate([bundle.y_train, bundle.y_test], axis=1)
    steps = np.abs(np.diff(path, axis=1)).max(axis=0)
    assert steps[202] <= 1.5 * steps.max(initial=0.0, where=np.arange(steps.size) != 202)
    assert bundle.dt_sample > 0 and bundle.lyapunov_max > 0 and bundle.metadata["horizon"] == 12
    spec = panel.CHAOS_SYSTEMS[system]
    assert bundle.metadata["protocol"] == spec.protocol
    if spec.protocol == "B":
        # Same warm-up as a stationary run, then a parameter change from the first streamed step on.
        assert abs(bundle.metadata["drift"]["stream_start"] - spec.stationary) > 3
        still = spec.generate(protocol="A", n_samples_a=234)
        still = np.concatenate([still.u_train, still.u_val, still.u_test], axis=1)
        np.testing.assert_allclose(bundle.y_train, still[:, :203])
        assert not np.allclose(bundle.y_test, still[:, 203:])


def test_horizon_longer_than_test_is_refused() -> None:
    with pytest.raises(ValueError, match="longer than the test part"):
        panel.load_chaos(system=next(iter(panel.CHAOS_SYSTEMS)), n_train=200, n_test=24, horizon=25)


# --- Monash and series upload ---
def _tsf(*rows: str) -> bytes:
    head = "@relation Toy\n@attribute series_name string\n@frequency hourly\n@horizon 3\n@missing true\n@data\n"
    return (head + "\n".join(f"T{i}:{row}" for i, row in enumerate(rows)) + "\n").encode()


def test_monash_series_and_missing_value_warnings() -> None:
    base = [str(v) for v in range(1, 41)]

    def with_gap(*positions: int) -> str:
        return ",".join("?" if i in positions else v for i, v in enumerate(base))

    content = _tsf(",".join(base), with_gap(36), with_gap(38), with_gap(5), ",".join(["7"] * 40))
    load = [src.load_monash(path="toy.tsf", stamp=(), content=content, horizon=None, index=i) for i in range(5)]
    assert load[0].y_train.shape == (1, 37) and load[0].y_test.tolist() == [[38, 39, 40]]
    assert load[0].seasonality == 24 and load[0].metadata["horizon"] == 3 and load[0].metadata["warnings"] == []
    expected = ("1 missing training", "1 of 3 test", "1 missing training", "MASE")
    for bundle, text in zip(load[1:], expected, strict=True):
        assert len(bundle.metadata["warnings"]) == 1 and text in bundle.metadata["warnings"][0]
    longer = src.load_monash(path="toy.tsf", stamp=(), content=content, horizon=5, index=0)
    assert longer.y_test.shape == (1, 5)
    assert load[1].y_train[0, -1] == 36 and load[2].y_test.tolist() == [[38, 38, 40]]
    assert load[2].metadata["test_observed_mask"].tolist() == [[True, False, True]]
    assert load[1].metadata["train_observed_mask"].sum() == 36


def test_monash_blank_cells_and_empty_parts_are_reported() -> None:
    known = ",".join(map(str, range(12)))
    content = _tsf(f"1,,{known}", f"{known},,,", "?," * 12 + "1,2,3")
    blank, no_test, no_train = (
        src.load_monash(path="toy.tsf", stamp=(), content=content, horizon=None, index=i) for i in range(3))
    assert blank.y_train.shape == (1, 11) and "1 missing training" in blank.metadata["warnings"][0]
    assert no_test.y_test.shape == (1, 3) and "2 of 3 test" in no_test.metadata["warnings"][0]
    assert "Every training value is missing" in no_train.metadata["warnings"][0]
    content = _tsf(f"{known},?,?,?")
    empty = src.load_monash(path="toy.tsf", stamp=(), content=content, horizon=None, index=0)
    assert "cannot be scored" in empty.metadata["warnings"][0]


def test_monash_official_spec_from_file_name(workdir) -> None:
    path = workdir / "nn5_weekly_dataset.tsf"
    path.write_bytes(_tsf(",".join(map(str, range(80)))).replace(b"@horizon 3\n", b""))
    bundle = src.load_monash(path=str(path), stamp=src.file_stamp(path), content=None, horizon=None, index=0)
    assert bundle.seasonality == 52 and bundle.metadata["horizon"] == 8


def test_series_upload_fills_from_the_past_only() -> None:
    rows = ["date,a,b"] + [f"2024-01-{i + 1:02d},{i},{'' if i == 4 else i * 2}" for i in range(20)]
    content = "\n".join(rows).encode()
    assert list(src.numeric_columns("s.csv", content)) == ["a", "b"]
    args = {"file_name": "s.csv", "content": content, "columns": ("a", "b"), "n_test": 5, "horizon": 5,
            "seasonality": None}
    bundle = src.load_series_upload(**args)
    assert bundle.y_train.shape == (2, 15) and bundle.y_test.shape == (2, 5)
    assert bundle.y_train[1, 4] == 6 and "last known value" in bundle.metadata["warnings"][0]
    with pytest.raises(ValueError, match="Missing values in the test"):
        src.load_series_upload(**{**args, "n_test": 16, "horizon": 1})
    for n_test in (15, 20, 50):
        with pytest.raises(ValueError):
            src.load_series_upload(**{**args, "columns": ("a",), "n_test": n_test})


def test_single_column_keeps_blank_rows_as_gaps() -> None:
    values = src.numeric_columns("s.csv", b"my value\n1\n2\n\n4\n")["my value"]
    np.testing.assert_array_equal(values, [1, 2, np.nan, 4])


# --- Rendering ---
def _app(task: str = "classification") -> None:
    import streamlit as st

    from biocrrl.app.dataset_panel import render_dataset_panel

    bundle = render_dataset_panel(st, task)
    st.session_state["out"] = bundle


def _run(task: str, label: str | None = None):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_app, kwargs={"task": task}, default_timeout=60).run()
    if label is not None:
        app.selectbox(key=f"dataset_panel_source_{task}").select(label).run()
    assert not app.exception
    return app


def _labels(task: str) -> list[str]:
    return [label for kind, label in panel.SOURCES if kind == task]


def test_render_synthetic_and_reruns_do_not_reload() -> None:
    app = _run("classification", _labels("classification")[3])
    first = app.session_state["out"]
    assert first.X_train.shape == (100, 1, 100)
    assert app.run().session_state["out"] is first
    app.slider(key="dataset_panel_syn_length").set_value(48).run()
    assert app.session_state["out"].X_train.shape == (100, 1, 48)


def test_render_ucr_folder_error_and_real_default(workdir) -> None:
    app = _run("classification", _labels("classification")[0])
    if UCR_ROOT.is_dir():
        assert app.session_state["out"].name == "ECG200"
        assert any("2 classes | 100 train / 100 test" in c.value for c in app.caption)
    app.text_input(key="dataset_panel_ucr_root").set_value(str(workdir / "none")).run()
    # A missing folder no longer ends the panel: the official names stay listed and can be downloaded.
    assert not app.exception and "not a folder" in app.warning[0].value
    if not src.locate_archive("ECG200", (src.AEON_CACHE,)):
        assert app.session_state["out"] is None and app.button(key="dataset_panel_ucr_download")


def test_render_uea_downloads_only_on_click(monkeypatch, workdir) -> None:
    calls = []

    def fake_download(name: str) -> None:
        calls.append(name)
        _write_pair(workdir, name, ".ts", TS_TEXT)

    monkeypatch.setattr(src, "AEON_CACHE", workdir)
    monkeypatch.setattr(src, "download_aeon", fake_download)
    app = _run("classification", _labels("classification")[1])
    assert calls == [] and app.session_state["out"] is None
    app.button(key="dataset_panel_uea_download").click().run()
    assert calls == ["BasicMotions"] and app.session_state["out"].X_train.shape == (2, 2, 3)
    assert app.run().session_state["out"] is not None and calls == ["BasicMotions"]


def test_render_classification_upload() -> None:
    app = _run("classification", _labels("classification")[2])
    assert app.session_state["out"] is None
    rows = b"".join(b"%d,%d,%d\n" % (i % 2, i, i + 1) for i in range(20))
    app.file_uploader(key="dataset_panel_up_train").set_value(("mine.csv", rows, "text/csv")).run()
    assert not app.exception and app.session_state["out"].X_train.shape == (16, 1, 2)  # Default 80% train share.
    assert any("80% / 20% stratified split -> 16 train / 4 test samples" in c.value for c in app.caption)
    app.checkbox(key="dataset_panel_up_stratified").uncheck()
    app.slider(key="dataset_panel_up_ratio").set_value(0.5).run()
    assert app.session_state["out"].X_train.shape == (10, 1, 2)
    assert any("50% / 50% random split" in c.value for c in app.caption)
    app.file_uploader(key="dataset_panel_up_train").set_value(("bad.csv", b"1,2\n1,x\n", "text/csv")).run()
    assert not app.exception and "row 2" in app.error[0].value and app.session_state["out"] is None


def test_render_chaos_default_drift_and_bad_horizon() -> None:
    app = _run("forecasting")
    bundle = app.session_state["out"]
    assert bundle.y_train.shape == (1, 1000) and bundle.y_test.shape == (1, 200)
    system = app.selectbox(key="dataset_panel_chaos_system")
    system.select(system.options[1]).run()
    assert app.session_state["out"].metadata["protocol"] == "B"
    assert any("jumps to 23.50" in c.value for c in app.caption)
    app.slider(key="dataset_panel_chaos_horizon").set_value(200)
    app.slider(key="dataset_panel_chaos_test").set_value(50).run()
    assert "longer than the test part" in app.error[0].value and app.session_state["out"] is None


def test_render_monash_paths_upload_and_warning() -> None:
    app = _run("forecasting", _labels("forecasting")[1])
    picker = app.selectbox(key="dataset_panel_monash_file")
    picker.select("Custom path").run()
    app.text_input(key="dataset_panel_monash_path").set_value("Z:/none.tsf").run()
    assert not app.exception and "No file at" in app.error[0].value
    app.selectbox(key="dataset_panel_monash_file").select(panel._UPLOAD).run()
    content = _tsf(*[",".join("?" if i == 26 else str(i) for i in range(30))] * 2)
    app.file_uploader(key="dataset_panel_monash_upload").set_value(("toy.tsf", content, "text/plain")).run()
    assert not app.exception and "missing training values" in app.warning[0].value
    app.number_input[1].set_value(1).run()
    assert app.session_state["out"].name == "Toy [T1]"


def test_render_series_upload() -> None:
    app = _run("forecasting", _labels("forecasting")[2])
    assert app.session_state["out"] is None
    content = b"day,x,z\n" + b"".join(b"d%d,%d,%d\n" % (i, i, -i) for i in range(100))
    app.file_uploader(key="dataset_panel_series_file").set_value(("s.csv", content, "text/csv")).run()
    assert not app.exception and app.session_state["out"].y_train.shape == (1, 80)  # Default 80% train share.
    assert any("Total rows in file: 100" in c.value for c in app.caption)
    assert any("Train: 80 steps | Test: 20 steps | Horizon H: 20" in c.value for c in app.caption)
    assert "shortened to 20" in app.warning[0].value  # The default horizon of 24 is longer than the test part.
    app.multiselect[0].set_value(["x", "z"]).run()
    assert app.session_state["out"].y_test.shape == (2, 20)
    app.radio(key="dataset_panel_series_method").set_value("Exact test length (last N rows)").run()
    assert app.session_state["out"].y_test.shape == (2, 24) and not app.warning
