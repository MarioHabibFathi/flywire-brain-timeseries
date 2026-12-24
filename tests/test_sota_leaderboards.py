"""v14.5 S1-S3: published SOTA tables, leaderboards and classic forecasting baselines."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from biocrrl.data.downloads import monash_catalogue
from biocrrl.experiments import leaderboard as lb
from biocrrl.experiments import published_baselines as pub
from biocrrl.experiments.benchmark_data import LoadedDatasetBundle, forecast_bundle
from biocrrl.experiments.dataset_loaders import monash_base_name
from biocrrl.experiments.forecast_baselines import CLASSIC_FORECAST_BASELINES, compute_classic_forecast_baselines
from biocrrl.experiments.scoring import forecast_target


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*_: Any, **__: Any) -> dict:
        raise AssertionError("The offline table must answer without aeon.")

    monkeypatch.setattr(pub, "try_load_aeon_published_results", no_network)


# ---------------------------------------------------------------- S1: tables
def test_s1_classification_table_is_complete_and_strict_json() -> None:
    table = json.loads(pub.CLASSIFICATION_SOTA_PATH.read_text(encoding="utf-8"), parse_constant=pytest.fail)
    assert len(table["classifiers"]) == 40 and set(table["classifiers"]) == set(pub.PUBLISHED_CLASSIFIERS)
    assert table["split"].startswith("official") and table["uea_datasets_with_results"] == []
    assert len(table["results"]) >= 128
    assert table["results"]["ECG200"]["HC2"] == pytest.approx(0.86)
    assert table["results"]["GunPoint"]["1NN-DTW"] == pytest.approx(0.906667, abs=1e-6)


def test_s1_lookup_is_offline(offline: None) -> None:
    scores = pub.load_published_classification_sota("ECG200")
    assert len(scores) == 40 and all(0.0 <= v <= 1.0 for v in scores.values())
    assert pub.load_published_classification_sota("NotADataset") == {}


def test_s1_aeon_is_asked_with_its_real_keywords(monkeypatch: pytest.MonkeyPatch) -> None:
    import aeon.benchmarking.results_loaders as loaders

    seen: dict[str, Any] = {}

    def fake(**kwargs: Any) -> dict:
        seen.update(kwargs)
        return {"HC2": {"ECG200": 0.86, "Bad": float("nan")}}

    monkeypatch.setattr(loaders, "get_estimator_results", fake)
    pub._aeon_results.cache_clear()
    try:
        out = pub.try_load_aeon_published_results(["ECG200", "Bad"], ["HC2"])
    finally:
        pub._aeon_results.cache_clear()
    assert out == {"ECG200": {"HC2": 0.86}}
    assert seen["estimators"] == ["HC2"] and seen["datasets"] == ["ECG200", "Bad"] and seen["num_resamples"] == 1


def test_s1_aeon_fallback_only_without_the_table(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: Any) -> None:
    monkeypatch.setattr(pub, "CLASSIFICATION_SOTA_PATH", pub.CLASSIFICATION_SOTA_PATH.with_name("missing.json"))
    monkeypatch.setattr(pub, "try_load_aeon_published_results", lambda names: {names[0]: {"HC2": 0.5}})
    assert pub.load_published_classification_sota("ECG200") == {"HC2": 0.5}


def test_s3_monash_table_matches_the_spreadsheet() -> None:
    table = json.loads(pub.MONASH_SOTA_PATH.read_text(encoding="utf-8"), parse_constant=pytest.fail)
    assert {"SES", "Theta", "TBATS", "ETS", "(DHR-)ARIMA", "PR", "CatBoost", "FFNN", "DeepAR", "N-BEATS", "WaveNet",
            "Transformer"} <= set(table["models"])
    assert "FFORMA" not in table["models"] and "N-BEATS (global)" in table["models"]
    nn5 = table["results"]["nn5_daily"]["mean_mase"]
    assert (nn5["SES"], nn5["Theta"], nn5["N-BEATS"]) == (1.521, 0.885, 1.134)
    catalogue = {monash_base_name(n) for n in monash_catalogue()}
    assert set(table["results"]) <= catalogue  # Every published dataset can be downloaded.


# ---------------------------------------------------------------- S2: ranking
def _ref(published: dict[str, float], metric: str = "accuracy") -> lb.BenchmarkReference:
    return lb.BenchmarkReference(metric, published, {k: (k.upper(), "Family") for k in published})


def test_s2_standing_uses_competition_ranking() -> None:
    published = {f"m{i}": 0.95 - 0.05 * i for i in range(12)}  # 0.95, 0.90, ... 0.40
    place = lb.standing(0.90, published, "accuracy")
    assert (place.rank, place.n_published) == (2, 12)  # Only 0.95 is better; the tie with 0.90 is not.
    assert place.gap_to_first == pytest.approx(-0.05) and place.gap_to_cutoff == pytest.approx(0.90 - 0.50)
    assert lb.standing(0.5, {"a": 0.4, "b": 0.6}, "mase").rank == 2  # Lower MASE is better.
    assert lb.standing(0.5, {}, "accuracy") is None


def test_s2_rows_show_top_ten_pinned_classics_best_first() -> None:
    ref = _ref({f"m{i}": 0.95 - 0.05 * i for i in range(12)})
    rows = lb.leaderboard_rows(0.62, ref, pinned={"1-NN ED": 0.7})
    methods = [r["Method"] for r in rows]
    assert len(rows) == 12 and methods.index("This model") > methods.index("1-NN ED (classic)")
    model = next(r for r in rows if r["Method"] == "This model")
    assert model["Rank"] == 8 and [r["Score"] for r in rows] == sorted((r["Score"] for r in rows), reverse=True)
    assert len(lb.leaderboard_rows(0.62, ref, top_n=None)) == 13


def test_s2_classic_dtw_is_listed_once_only_when_it_matches_its_rerun() -> None:
    official = {"1-NN ED": 0.8, "1-NN DTW_1": 0.77, "1-NN DTW_w": 0.88}
    same = lb.classic_classification(_ref({"1NN-DTW": 0.772}), official)
    assert set(same) == {"1-NN ED", "1-NN DTW (learned w)"}
    differs = lb.classic_classification(_ref({"1NN-DTW": 0.70}), official)
    assert "1-NN DTW (w=100)" in differs


def _cls_bundle(name: str, official: bool) -> LoadedDatasetBundle:
    return LoadedDatasetBundle(name, "classification", None, np.array([0, 1]), None, np.array([0, 1]),
                               metadata={"official_split": official})


def test_s2_variant_results_come_with_a_note(offline: None) -> None:
    ref = lb.build_reference(_cls_bundle("GesturePebbleZ1", True), {"metrics": {"accuracy": 0.5}})
    assert ref.published and "GesturePebbleZ1_eq" in ref.note
    assert lb.build_reference(_cls_bundle("ECG200", False), {"metrics": {"accuracy": 0.5}}) is None


def _app(view: object) -> None:
    import streamlit as st

    from biocrrl.app import sota_view

    sota_view.render_classification(st, view, "k")


def test_s2_view_ranks_and_toggles_classics(offline: None) -> None:
    ref = lb.build_reference(_cls_bundle("ECG200", True), {"metrics": {"accuracy": 0.9}})
    view = SimpleNamespace(reference=ref, scored={"metrics": {"accuracy": 0.9}},
                           baselines={"1-NN ED": 0.88, "1-NN DTW_1": 0.77})
    app = AppTest.from_function(_app, kwargs={"view": view}, default_timeout=60).run()
    assert not app.exception and app.metric[0].label == "Rank among published"
    assert app.metric[0].value.endswith("of 41")
    shown = app.dataframe[0].value["Method"].tolist()
    assert "1-NN ED (classic)" in shown and "1-NN DTW (w=100) (classic)" not in shown  # Same as aeon's 1NN-DTW.
    assert len(shown) == 1 + 10 + 1
    app.checkbox(key="k_classic").uncheck().run()
    assert not any("(classic)" in m for m in app.dataframe[0].value["Method"].tolist())
    assert len(app.dataframe[1].value) == 41  # Expander: every published model and this one.


# ---------------------------------------------------------------- S3: classic forecasting baselines
def _series(m: int = 12, horizon: int = 12, n: int = 240) -> tuple[LoadedDatasetBundle, np.ndarray, np.ndarray]:
    t = np.arange(float(n))
    y = (t + np.sin(2 * np.pi * t / m))[None]
    bundle = forecast_bundle("toy", y[:, :200], y[:, 200:], horizon, "test", seasonality=m)
    return bundle, *forecast_target(bundle, horizon)


def test_s3_seasonal_naive_has_mase_one_on_a_seasonal_trend() -> None:
    bundle, target, observed = _series()
    scores = compute_classic_forecast_baselines(bundle, target, observed)
    assert list(scores) == [b.label for b in CLASSIC_FORECAST_BASELINES]
    assert scores["Seasonal naive"]["mase"] == pytest.approx(1.0)
    assert scores["Drift (linear extrapolation)"]["mase"] < scores["Naive (last value)"]["mase"]


def test_s3_baselines_follow_the_model_metrics_and_mask() -> None:
    bundle, target, observed = _series()
    no_season = forecast_bundle("toy", bundle.y_train, bundle.y_test, 12, "test")
    assert "Seasonal naive" not in compute_classic_forecast_baselines(no_season, target, observed)
    gaps = observed.copy()
    gaps[:, 5:] = False
    masked = compute_classic_forecast_baselines(bundle, target, gaps)
    assert masked["Seasonal naive"]["mase"] == pytest.approx(1.0)


def test_s3_reference_rows_and_published_monash(offline: None) -> None:
    bundle, target, _ = _series()
    meta = {**bundle.metadata, "monash_dataset": "nn5_daily", "official_horizon": True}
    official = LoadedDatasetBundle(**{**bundle.__dict__, "metadata": meta})
    scored = {"metrics": {"nrmse": 0.5, "smape": 3.0, "mase": 0.9}, "targets": target}
    ref = lb.build_reference(official, scored)
    assert ref.metric == "mase" and ref.published["SES"] == 1.521 and len(ref.classic) == 5
    rows = lb.classic_forecast_rows(scored["metrics"], ref)
    assert [r["mase"] for r in rows] == sorted(r["mase"] for r in rows)
    other = LoadedDatasetBundle(**{**bundle.__dict__, "metadata": {**meta, "official_horizon": False}})
    assert lb.build_reference(other, scored).published == {}
