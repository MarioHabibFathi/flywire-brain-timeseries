"""v14.5 M1 (batch automation and headless CLI) and W1 (console launcher). Fits are replaced by fast fakes."""

from __future__ import annotations

import json
import shutil
import uuid
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from biocrrl.app import cli_launch, sweeps
from biocrrl.experiments import batch_cli, batch_report, batch_runner, batch_spec
from biocrrl.experiments.batch_runner import BatchRunner, TrialStore, trial_params
from biocrrl.experiments.batch_spec import BatchSpec, DatasetRef, parse_values, search_configs
from biocrrl.experiments.benchmark_data import LoadedDatasetBundle, forecast_bundle, save_bundle

ROOT = Path(__file__).resolve().parents[1]
CHAOS = {"n_train": 300, "n_test": 60, "horizon": 12}


@pytest.fixture
def folder(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A scratch batch root on D:, so tests never write into artifacts/batch_runs."""
    path = ROOT / ".tmp" / f"test_batch_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    monkeypatch.setattr(batch_spec, "BATCH_ROOT", path)
    yield path
    shutil.rmtree(path, ignore_errors=True)


class FakeFit:
    """Score = alpha + seed / 100 (lower is better for nrmse); alpha 0.9 always fails."""

    def __init__(self) -> None:
        self.calls: list[tuple[LoadedDatasetBundle, dict[str, Any]]] = []

    def __call__(self, bundle: LoadedDatasetBundle, params: dict[str, Any]) -> tuple[None, dict[str, Any], float]:
        self.calls.append((bundle, params))
        if params.get("alpha") == 0.9:
            raise RuntimeError("boom")
        score = float(params.get("alpha", 0.5)) + params["seed"] / 100
        return None, {"metrics": {"nrmse": score, "smape": 1.0, "accuracy": 1 - score}}, 0.01


def _spec(**kw: Any) -> BatchSpec:
    base = {"name": "b", "task_type": "forecasting", "metric": "nrmse",
            "datasets": (DatasetRef("chaos", "Mackey-Glass (Protocol A)", CHAOS),
                         DatasetRef("chaos", "Lorenz-63 (drifting rho, Protocol B)", CHAOS)),
            "space": {"alpha": [0.1, 0.3]}, "seeds": (1, 2), "base_params": {"strategy": "static_ridge"}}
    return BatchSpec(**{**base, **kw})


# ---------------------------------------------------------------- value lists, grids, spec
@pytest.mark.parametrize(("text", "kw", "expected"), [
    ("0.1:0.5:0.1", {}, [0.1, 0.2, 0.3, 0.4, 0.5]), ("1e-5, 1e-4, 1e-3", {}, [1e-5, 1e-4, 1e-3]),
    ("42:46:2, 43", {"integer": True}, [42, 44, 46, 43]), ("0.2, 0.2,, 0.1", {}, [0.2, 0.1]),
])
def test_parse_values_accepts_lists_and_inclusive_ranges(text: str, kw: dict, expected: list) -> None:
    assert parse_values(text, **kw) == expected


@pytest.mark.parametrize(("text", "kw", "match"), [
    ("x", {}, "not a number"), ("0.5:0.1:0.1", {}, "stop must not be below"), ("0:1:0", {}, "step must be positive"),
    ("0:1e6:1", {}, "limit"), ("1.5", {"integer": True}, "whole number"), ("2", {"high": 1.0}, "outside"),
    (" , ", {}, "at least one"), ("nan", {}, "finite"),
])
def test_parse_values_rejects(text: str, kw: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_values(text, **kw)


def test_grid_helpers_are_shared_with_the_ablation_tab() -> None:
    assert sweeps.search_configs is search_configs and sweeps.grid_size is batch_spec.grid_size
    space = {"a": [1, 2, 3], "b": ["x", "y"]}
    assert len(search_configs(space, None, 0)) == 6
    picked = search_configs(space, 4, 7)
    assert len(picked) == 4 and len({tuple(c.items()) for c in picked}) == 4 and picked == search_configs(space, 4, 7)


def test_spec_round_trip_and_trial_ids() -> None:
    spec = _spec(mode="tune_then_test", n_random=1)
    again = BatchSpec.from_json(spec.to_json())
    assert again == spec and again.trial_id("d", {"alpha": 0.1}, 1, "test") == spec.trial_id("d", {"alpha": 0.1}, 1, "test")
    other = _spec(mode="tune_then_test", n_random=1, base_params={"strategy": "s2_plasticity"})
    assert other.trial_id("d", {"alpha": 0.1}, 1, "test") != spec.trial_id("d", {"alpha": 0.1}, 1, "test")
    assert spec.planned_runs() == 2 * (1 + 2) and _spec().planned_runs() == 2 * 2 * 2
    numpy_valued = _spec(base_params={"d_proj": np.int64(16), "lambda_grid": (1e-3, 1e-2)})
    reloaded = BatchSpec.from_json(numpy_valued.to_json())
    assert reloaded.trial_id("d", {}, 1, "test") == numpy_valued.trial_id("d", {}, 1, "test")  # Resume still matches.


# ---------------------------------------------------------------- runner
def test_store_writes_atomically_and_filters_by_spec(folder: Path) -> None:
    store = TrialStore(folder / "s")
    store.put("t1", {"fingerprint": "f1", "x": 1})
    store.put("t2", {"fingerprint": "f2", "x": 2})
    assert store.get("t1") == {"fingerprint": "f1", "x": 1} and store.get("nope") is None
    assert [r["x"] for r in store.records("f2")] == [2] and len(store.records()) == 2
    assert not list((folder / "s" / "trials").glob("*.tmp"))


def test_matrix_runs_resumes_and_retries_failures(folder: Path) -> None:
    fit = FakeFit()
    spec = _spec(space={"alpha": [0.1, 0.9]})
    records = BatchRunner(spec, TrialStore(spec.folder), fit=fit).run()
    assert len(fit.calls) == 8 and len(records) == 8
    assert {r["error"] for r in records if r["config"]["alpha"] == 0.9} == {"RuntimeError: boom"}
    first = fit.calls[0][1]
    assert (first["horizon"], first["protocol"], first["tracking"]) == (12, "A", ())  # From the dataset.
    assert fit.calls[-1][1]["protocol"] == "B"
    fit.calls.clear()
    BatchRunner(spec, TrialStore(spec.folder), fit=fit).run()
    assert [p["alpha"] for _, p in fit.calls] == [0.9] * 4  # Finished trials are kept; failed ones run again.


def test_tune_then_test_selects_on_a_split_of_train(folder: Path) -> None:
    fit = FakeFit()
    spec = _spec(mode="tune_then_test", space={"alpha": [0.3, 0.1, 0.9]}, seeds=(5, 6), datasets=_spec().datasets[:1])
    records = BatchRunner(spec, TrialStore(spec.folder), fit=fit).run()
    validation = [(b, p) for b, p in fit.calls if p["seed"] == 5][:3]
    assert all(b.y_train.shape[1] == CHAOS["n_train"] - CHAOS["horizon"] for b, _ in validation)  # Carved from TRAIN.
    tested = [r for r in records if r["phase"] == "test"]
    assert [r["config"] for r in tested] == [{"alpha": 0.1}] * 2 and [r["seed"] for r in tested] == [5, 6]
    assert all(b.y_train.shape[1] == CHAOS["n_train"] for b, p in fit.calls[3:])


def test_bad_dataset_is_recorded_and_the_rest_still_run(folder: Path) -> None:
    fit = FakeFit()
    spec = _spec(datasets=(DatasetRef("ucr", "NoSuchSet", {"download": False}), _spec().datasets[0]))
    records = BatchRunner(spec, TrialStore(spec.folder), fit=fit).run()
    load = [r for r in records if r["phase"] == "load"]
    assert len(load) == 1 and "FileNotFoundError" in load[0]["error"] and len(fit.calls) == 4


def test_saved_bundle_dataset_and_parameters_from_the_grid(folder: Path) -> None:
    y = np.sin(np.arange(200) / 5)[None]
    path = folder / "d" / "mine.npz"
    save_bundle(forecast_bundle("mine", y[:, :150], y[:, 150:], 7, "Upload", seasonality=10), path)
    fit = FakeFit()
    spec = _spec(datasets=(DatasetRef("file", "mine", {"path": batch_spec.portable_path(path)}),),
                 space={"horizon": [3]}, seeds=(1,))
    BatchRunner(spec, TrialStore(spec.folder), fit=fit).run()
    bundle, params = fit.calls[0]
    assert bundle.name == "mine" and params["horizon"] == 3 and params["protocol"] == "A"
    assert trial_params(spec, bundle, {}, 1)["horizon"] == 7


def test_report_means_ranks_and_wins() -> None:
    def rec(d: str, c: str, s: int, v: float | None) -> dict:
        return {"dataset": d, "phase": "test", "config_label": c, "seed": s, "error": None if v is not None else "x",
                "metrics": {} if v is None else {"accuracy": v}}

    records = [rec("A", "c1", 1, 0.8), rec("A", "c1", 2, 0.9), rec("A", "c2", 1, 0.85), rec("B", "c1", 1, 0.5),
               rec("B", "c2", 1, 0.5), rec("B", "c2", 2, None)]
    rows = batch_report.per_dataset(records, "accuracy")
    a1 = next(r for r in rows if (r["dataset"], r["configuration"]) == ("A", "c1"))
    assert a1["mean"] == pytest.approx(0.85) and a1["sd"] == pytest.approx(np.std([0.8, 0.9], ddof=1))
    board = {r["configuration"]: r for r in batch_report.across_datasets(rows, "accuracy", 4)}
    assert board["c1"]["mean rank"] == pytest.approx(1.25) and board["c1"]["datasets won"] == 2  # Tie on B.
    assert board["c2"]["datasets won"] == 1 and board["c2"]["completed"] == "2 / 4"


# ---------------------------------------------------------------- CLI and UI
def test_cli_runs_a_saved_spec_and_resumes(folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    fit = FakeFit()
    monkeypatch.setattr(batch_runner, "BatchRunner", partial(BatchRunner, fit=fit))
    path = _spec().save()
    assert batch_cli.main(["--spec", str(path)]) == 0 and len(fit.calls) == 8
    out = capsys.readouterr().out
    assert "[8/8]" in out and "Across datasets (nrmse)" in out and "8 trials finished, 0 failed" in out
    assert batch_cli.main(["--spec", str(path)]) == 0 and len(fit.calls) == 8
    assert batch_cli.main(["--spec", str(folder / "none.json")]) == 2


def _tab(selection: object) -> None:
    import streamlit as st

    from biocrrl.app.tab_ablation import render_ablation_tab

    render_ablation_tab(st, None, selection)


def test_ui_builds_saves_and_runs_a_batch(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from biocrrl.app import batch_automation
    from biocrrl.app.contracts import SidebarSelection

    fit = FakeFit()
    monkeypatch.setattr(batch_automation, "BatchRunner", partial(BatchRunner, fit=fit))
    selection = SidebarSelection("forecasting", "static_ridge", "both", {"alpha": 0.2, "horizon": 9, "seed": 4})
    app = AppTest.from_function(_tab, kwargs={"selection": selection}, default_timeout=60).run()
    app.radio(key="tab_ablation_workflow").set_value("batch").run()
    assert not app.exception and "Choose at least one dataset." in app.error[0].value
    app.text_input(key="batch_name").set_value("ui_test").run()
    app.multiselect(key="batch_chaos").set_value(["Mackey-Glass (Protocol A)"]).run()
    app.text_input(key="batch_tau_Mackey-Glass (Protocol A)").set_value("17, 30").run()
    app.multiselect(key="batch_params_forecasting").set_value(["alpha"]).run()
    app.text_input(key="batch_values_alpha").set_value("0.1:0.2:0.1").run()
    assert any("**4 runs** over 2 datasets, 2 configurations and 1 seed." in m.value for m in app.markdown)
    app.text_input(key="batch_seeds").set_value("1, 2").run()
    assert not app.exception and any("**8 runs** over 2 datasets" in m.value for m in app.markdown)
    assert 'batch_cli --spec "' in app.code[0].value and "ui_test" in app.code[0].value
    app.button(key="batch_run").click().run()
    saved = json.loads((folder / "ui_test" / "batch_spec.json").read_text(encoding="utf-8"))
    assert saved["base_params"]["backend"] == "pytorch" and "horizon" not in saved["base_params"]
    assert len(fit.calls) == 8
    assert {b.metadata["chaos_settings"]["tau_stationary"] for b, _ in fit.calls} == {17.0, 30.0}
    assert len(app.dataframe) >= 2 and not app.exception


def test_launcher_commands_and_port() -> None:
    assert cli_launch.main(["nope"]) == 2
    assert cli_launch._ui(["--server.port", "8600"])[-2:] == ["--server.port", "8600"]
    assert cli_launch._port(["--port=7000"], "--port", 5000) == "7000"
    assert cli_launch._mlflow([])[3].startswith("sqlite:///") and "\\" not in cli_launch._mlflow([])[3]
    assert cli_launch.fix_console() is True  # No console here: nothing to switch on or strip.
