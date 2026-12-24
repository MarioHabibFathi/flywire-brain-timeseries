"""Unit tests for Tier 1D data loaders and chaotic dynamical-system benchmarks."""

from __future__ import annotations

import shutil
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

from biocrrl.core import DataCorruptionError
from biocrrl.data import (
    MONASH_OFFICIAL_SPECS,
    ChaosProtocolADataset,
    ChaosProtocolBDataset,
    MonashForecastDataset,
    generate_lorenz63,
    generate_lorenz96,
    generate_mackey_glass,
    load_ucr_datasummary,
    load_ucr_tsv_split,
    load_uea_ts_split,
    parse_monash_tsf,
    parse_uea_ts_file,
    validate_ucr_file_integrity,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TMP_ROOT = REPO_ROOT / ".tmp"


@pytest.fixture()
def tmp_work_dir() -> Path:
    """Create an isolated temporary directory under workspace .tmp/."""
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = TMP_ROOT / f"test_data_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        yield run_dir
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def test_load_ucr_datasummary() -> None:
    summary = load_ucr_datasummary()
    assert len(summary) == 128

    cx = summary["CricketX"]
    assert cx.n_train == 390
    assert cx.n_test == 390
    assert cx.n_classes == 12
    assert cx.length == 300
    assert cx.dtw_learned_error == pytest.approx(0.2282)

    plaid = summary["PLAID"]
    assert plaid.length is None
    assert plaid.n_train == 537
    assert plaid.n_test == 537
    assert plaid.n_classes == 11


def test_ucr_cricketx_corruption_guards(tmp_work_dir: Path) -> None:
    html_train = tmp_work_dir / "CricketX_TRAIN.tsv"
    valid_test = tmp_work_dir / "CricketX_TEST.tsv"
    html_train.write_text("<!DOCTYPE html><html><body>404 Not Found</body></html>", encoding="utf-8")
    valid_test.write_text("\n".join("1\t" + "\t".join(["0.1"] * 300) for _ in range(390)), encoding="utf-8")

    with pytest.raises(DataCorruptionError):
        validate_ucr_file_integrity(html_train, expected_rows=390)
    with pytest.raises(DataCorruptionError):
        load_ucr_tsv_split(html_train, valid_test, dataset_name="CricketX")

    mismatch_train = tmp_work_dir / "CricketX_MISMATCH_TRAIN.tsv"
    mismatch_train.write_text("\n".join("1\t" + "\t".join(["0.2"] * 300) for _ in range(479)), encoding="utf-8")
    with pytest.raises(DataCorruptionError):
        load_ucr_tsv_split(mismatch_train, valid_test, dataset_name="CricketX")


def test_ucr_tsv_fixed_and_varlen(tmp_work_dir: Path) -> None:
    tr_fixed = tmp_work_dir / "Fixed_TRAIN.tsv"
    te_fixed = tmp_work_dir / "Fixed_TEST.tsv"
    tr_fixed.write_text("1\t0.1\t0.2\t0.3\t0.4\n2\t1.0\t1.1\t1.2\t1.3\n1\t0.5\t0.6\t0.7\t0.8\n", encoding="utf-8")
    te_fixed.write_text("2\t2.0\t2.1\t2.2\t2.3\n1\t0.0\t0.1\t0.2\t0.3\n", encoding="utf-8")

    ds_fixed = load_ucr_tsv_split(tr_fixed, te_fixed, dataset_name="FixedSyn", validate_summary=False)
    assert not ds_fixed.is_variable_length
    assert not ds_fixed.has_missing
    assert isinstance(ds_fixed.X_train, np.ndarray) and ds_fixed.X_train.shape == (3, 1, 4)
    assert isinstance(ds_fixed.X_test, np.ndarray) and ds_fixed.X_test.shape == (2, 1, 4)
    assert ds_fixed.class_labels == ("1", "2")
    assert ds_fixed.y_train.tolist() == [0, 1, 0]

    tr_var = tmp_work_dir / "Vary_TRAIN.tsv"
    te_var = tmp_work_dir / "Vary_TEST.tsv"
    tr_var.write_text("0\t1.0\t2.0\t3.0\tNaN\tNaN\n1\t4.0\t5.0\t6.0\t7.0\t8.0\n", encoding="utf-8")
    te_var.write_text("1\t9.0\t8.0\tNaN\n0\t1.0\t2.0\t3.0\n", encoding="utf-8")

    ds_var = load_ucr_tsv_split(tr_var, te_var, dataset_name="VarySyn", validate_summary=False)
    assert ds_var.is_variable_length
    assert not ds_var.has_missing
    assert isinstance(ds_var.X_train, list)
    assert [x.shape for x in ds_var.X_train] == [(1, 3), (1, 5)]
    assert [x.shape for x in ds_var.X_test] == [(1, 2), (1, 3)]


def test_uea_ts_loader_zero_aeon(tmp_work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "aeon", None)  # Any attempt to import aeon now raises ImportError.
    header = (
        "@problemName SynthUEA\n"
        "@timestamps false\n"
        "@missing true\n"
        "@univariate false\n"
        "@dimensions 3\n"
        "@classLabel true alpha beta\n"
        "@data\n"
    )
    tr_ts = tmp_work_dir / "SynthUEA_TRAIN.ts"
    te_ts = tmp_work_dir / "SynthUEA_TEST.ts"
    tr_ts.write_text(
        header + "1,2,3,4:5,6,?,8:9,10,11,12:alpha\n2,3,4,5:6,7,8,9:10,11,12,13:beta\n",
        encoding="utf-8",
    )
    te_ts.write_text(
        header + "0,1,2,3:4,5,6,7:8,9,10,11:beta\n3,4,5,6:7,8,9,10:11,12,13,14:alpha\n",
        encoding="utf-8",
    )

    X_raw, y_raw, meta = parse_uea_ts_file(tr_ts)
    assert isinstance(X_raw, np.ndarray) and X_raw.shape == (2, 3, 4)
    assert y_raw is not None and y_raw.tolist() == ["alpha", "beta"]
    assert meta["has_missing"] is True

    ds = load_uea_ts_split(tr_ts, te_ts, dataset_name="SynthUEA")
    assert isinstance(ds.X_train, np.ndarray) and ds.X_train.shape == (2, 3, 4)
    assert isinstance(ds.X_test, np.ndarray) and ds.X_test.shape == (2, 3, 4)
    assert ds.has_missing is True
    assert np.isnan(ds.X_train[0, 1, 2])
    assert ds.class_labels == ("alpha", "beta")
    assert ds.y_train.tolist() == [0, 1]


def test_monash_tsf_parser_and_zero_denom(tmp_work_dir: Path) -> None:
    assert MONASH_OFFICIAL_SPECS["nn5_daily"] == (56, 7)
    tsf_path = tmp_work_dir / "nn5_daily.tsf"
    seasonal_vals = ",".join(str(float((i % 7) + 1 + 0.25 * i)) for i in range(80))
    const_vals = ",".join(["5.0"] * 80)
    tsf_path.write_text(
        "@relation nn5_daily\n"
        "@attribute series_name string\n"
        "@frequency daily\n"
        "@data\n"
        f"T1:{seasonal_vals}\n"
        f"T2:{const_vals}\n",
        encoding="utf-8",
    )

    ds = parse_monash_tsf(tsf_path)
    assert ds.horizon == 56
    assert ds.seasonality == 7
    assert len(ds.series) == 2
    assert ds.series[0].y_train.shape == (1, 24)
    assert ds.series[0].y_test.shape == (1, 56)
    assert ds.series[0].mase_denom_zero is False
    assert ds.series[1].mase_denom_zero is True
    assert ds.excluded_zero_denom_ids == ("T2",)


def _parse_toy(folder: Path, *rows: str, horizon: int = 3, seasonality: int = 1) -> MonashForecastDataset:
    path = folder / "toy.tsf"
    body = "\n".join(f"T{i}:{row}" for i, row in enumerate(rows))
    path.write_text(f"@relation toy\n@attribute series_name string\n@data\n{body}\n", encoding="utf-8")
    return parse_monash_tsf(path, horizon=horizon, seasonality=seasonality)


def test_monash_training_gap_is_never_filled_from_the_test_part(tmp_work_dir: Path) -> None:
    """A gap at the end of train followed by a jump to 1000: train must stay at its last known value."""
    record = _parse_toy(tmp_work_dir, "1,2,?,4,?,?,1000,1000,1000").series[0]
    assert record.y_train.tolist() == [[1, 2, 3, 4, 4, 4]]  # Inner gap interpolated, trailing gap held.
    assert record.train_observed_mask.tolist() == [[True, True, False, True, False, False]]
    assert record.y_test.tolist() == [[1000, 1000, 1000]] and record.test_observed_mask.all()


def test_monash_training_part_does_not_depend_on_test_values(tmp_work_dir: Path) -> None:
    train = ["?", "2", "", "5", "3", "?"]
    parsed = [_parse_toy(tmp_work_dir, ",".join([*train, *test])).series[0]
              for test in (["9", "9", "9"], ["?", "-1e6", "?"], ["?", "?", "?"])]
    for record in parsed[1:]:
        np.testing.assert_array_equal(record.y_train, parsed[0].y_train)


@pytest.mark.parametrize(("test", "held", "observed"), [
    ("7,?,9", [7, 7, 9], [True, False, True]),  # Held from the past, not interpolated to 8.
    ("?,,9", [2, 2, 9], [False, False, True]),  # A leading test gap starts from the last training value.
    ("7,?,?", [7, 7, 7], [True, False, False]),
    ("?,?,?", [2, 2, 2], [False, False, False]),
])
def test_monash_test_gaps_are_held_and_flagged(tmp_work_dir: Path, test: str, held: list, observed: list) -> None:
    ds = _parse_toy(tmp_work_dir, f"1,1,2,?,{test}")
    record = ds.series[0]
    assert record.y_test.tolist() == [held]
    assert record.test_observed_mask.dtype == bool and record.test_observed_mask.tolist() == [observed]
    assert ds.manifest["has_missing"] is True


def test_monash_blank_cells_keep_their_position(tmp_work_dir: Path) -> None:
    """Blank cells are missing values; only one trailing comma is formatting."""
    rows = ("1,,3,4,5,6", " , 2,3,4,5,6", "1,2,3,4,5,6,", "1,2,3,4,5,6,,", "1,2,3,4,5,6")
    ds = _parse_toy(tmp_work_dir, *rows)
    inner, leading, one_comma, two_commas, plain = ds.series
    assert inner.y_train.tolist() == [[1, 2, 3]] and inner.y_test.tolist() == [[4, 5, 6]]
    assert inner.train_observed_mask.tolist() == [[True, False, True]]
    assert leading.y_train.tolist() == [[2, 2, 3]] and not leading.train_observed_mask[0, 0]
    np.testing.assert_array_equal(one_comma.y_train, plain.y_train)
    np.testing.assert_array_equal(one_comma.y_test, plain.y_test)
    assert two_commas.y_train.shape == (1, 4) and two_commas.test_observed_mask.tolist() == [[True, True, False]]


def test_monash_series_missing_from_train_is_excluded_from_mase(tmp_work_dir: Path) -> None:
    ds = _parse_toy(tmp_work_dir, "?,?,,?,8,?,9", "1,2,3,4,5,6,7")
    empty, normal = ds.series
    assert empty.y_train.tolist() == [[0, 0, 0, 0]] and not empty.train_observed_mask.any()
    assert empty.y_test.tolist() == [[8, 8, 9]] and empty.test_observed_mask.tolist() == [[True, False, True]]
    assert empty.mase_denom_zero is True and normal.mase_denom_zero is False
    assert ds.excluded_zero_denom_ids == ("T0",)


@pytest.mark.parametrize("row", ["?,?,?,?,?", ",,,,", "", ","])
def test_monash_series_without_any_value_is_refused(tmp_work_dir: Path, row: str) -> None:
    with pytest.raises(DataCorruptionError):
        _parse_toy(tmp_work_dir, row)


def test_monash_large_offset_keeps_signal_and_mase(tmp_work_dir: Path) -> None:
    """float32 spacing at 1e8 is 8, so a +-1 oscillation survives only in float64."""
    values = [1e8 + (-1) ** t for t in range(40)]
    record = _parse_toy(tmp_work_dir, ",".join(map(repr, values))).series[0]
    assert record.mase_denom_zero is False
    assert record.y_train.dtype == record.y_test.dtype == np.float64
    assert np.concatenate([record.y_train, record.y_test], axis=1).tolist() == [values]


def test_mackey_glass_protocols() -> None:
    ds_a = generate_mackey_glass(protocol="A")
    assert isinstance(ds_a, ChaosProtocolADataset)
    assert ds_a.system == "mackey_glass"
    assert ds_a.u_train.dtype == np.float64
    assert ds_a.u_train.shape == (1, 17_500)
    assert ds_a.u_val.shape == (1, 2_500)
    assert ds_a.u_test.shape == (1, 5_000)
    assert ds_a.lyapunov_time_samples == pytest.approx(1.0 / 0.007)
    for arr in (ds_a.u_train, ds_a.u_val, ds_a.u_test):
        assert np.all(np.isfinite(arr))
        assert float(arr.min()) > 0.2 and float(arr.max()) < 2.0
    assert float(np.std(ds_a.u_train)) > 0.05

    ds_b = generate_mackey_glass(protocol="B")
    assert isinstance(ds_b, ChaosProtocolBDataset)
    assert ds_b.u_warmup.shape == (1, 5_000)
    assert ds_b.u_ref.shape == (1, 2_000)
    assert np.array_equal(ds_b.u_ref, ds_b.u_warmup[:, :2_000])
    assert ds_b.u_stream.shape == (1, 20_000)
    assert ds_b.drift_param_trace.shape == (20_000,)
    assert float(ds_b.drift_param_trace.min()) >= 17.0 - 1e-12
    assert float(ds_b.drift_param_trace.max()) <= 30.0 + 1e-12
    assert float(ds_b.drift_param_trace.max()) > 29.9
    assert np.all(np.isfinite(ds_b.u_stream))
    assert float(ds_b.u_stream.min()) > 0.2 and float(ds_b.u_stream.max()) < 2.0
    assert float(np.std(ds_b.u_stream)) > 0.05


def test_lorenz63_and_lorenz96_protocols() -> None:
    l63_a = generate_lorenz63(protocol="A", n_samples_a=1_000)
    assert isinstance(l63_a, ChaosProtocolADataset)
    assert l63_a.system == "lorenz63"
    assert l63_a.u_train.shape == (3, 700)
    assert l63_a.u_val.shape == (3, 100)
    assert l63_a.u_test.shape == (3, 200)
    assert l63_a.lyapunov_time_samples == pytest.approx(1.0 / (0.9056 * 0.02))
    assert np.all(np.isfinite(l63_a.u_train)) and float(np.abs(l63_a.u_train).max()) < 100.0

    l63_b = generate_lorenz63(protocol="B", n_warmup_b=2_500, n_stream_b=5_000)
    assert isinstance(l63_b, ChaosProtocolBDataset)
    assert l63_b.u_ref.shape == (3, 2_000)
    assert l63_b.u_stream.shape == (3, 5_000)
    assert float(l63_b.drift_param_trace.min()) >= 24.0 - 1e-12
    assert float(l63_b.drift_param_trace.max()) <= 32.0 + 1e-12
    assert np.all(np.isfinite(l63_b.u_stream)) and float(np.abs(l63_b.u_stream).max()) < 100.0

    l96_a = generate_lorenz96(protocol="A", dim=8, n_samples_a=1_000)
    assert isinstance(l96_a, ChaosProtocolADataset)
    assert l96_a.system == "lorenz96"
    assert l96_a.u_train.shape == (8, 700)
    assert np.all(np.isfinite(l96_a.u_train)) and float(np.abs(l96_a.u_train).max()) < 50.0

    l96_b = generate_lorenz96(protocol="B", dim=8, n_warmup_b=2_500, n_stream_b=5_000)
    assert isinstance(l96_b, ChaosProtocolBDataset)
    assert l96_b.u_ref.shape == (8, 2_000)
    assert l96_b.u_stream.shape == (8, 5_000)
    assert float(l96_b.drift_param_trace.min()) >= 6.0 - 1e-12
    assert float(l96_b.drift_param_trace.max()) <= 10.0 + 1e-12
    assert np.all(np.isfinite(l96_b.u_stream)) and float(np.abs(l96_b.u_stream).max()) < 50.0
