"""Tests for the ablation tab: sweep logic, honest reporting, and rendering."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from biocrrl.app import runner, sweeps
from biocrrl.app.contracts import LoadedDatasetBundle, RunOutcome, SidebarSelection

SMALL = {"selection": "NO", "device": "cpu", "d_proj": 32, "max_steps": 64, "n_envs": 4, "rollout_steps": 8,
         "seed": 3, "tracking": ("mlflow",)}


def _classification(n: int = 24, jagged: bool = False) -> LoadedDatasetBundle:
    rng = np.random.default_rng(0)
    y = np.arange(n) % 2
    x = np.sin(np.linspace(0, 6, 30)[None, None] * (1 + 2 * y[:, None, None])) + 0.1 * rng.standard_normal((n, 1, 30))
    x = x.astype(np.float32)
    data: Any = [a[:, : 20 + i % 5] for i, a in enumerate(x)] if jagged else x
    return LoadedDatasetBundle("Toy", "classification", data, y, data[:10], y[:10])


def _forecasting(n: int = 120) -> LoadedDatasetBundle:
    series = np.sin(np.linspace(0, 30, n + 20))[None].astype(np.float32)
    return LoadedDatasetBundle("Sine", "forecasting", None, series[:, :n], None, series[:, n:])


def _selection(task: Any, **extra: Any) -> SidebarSelection:
    return SidebarSelection(task, "static_ridge", "pytorch", {**SMALL, **extra})


def _outcome(bundle: LoadedDatasetBundle, params: dict[str, Any], metrics: dict[str, float]) -> RunOutcome:
    tau = np.full(4, 0.4) if params["strategy"] == "s1_active_rl" else None
    return RunOutcome(bundle.name, bundle.task_type, params, metrics, np.zeros(1), np.zeros(1), 0.1, {}, tau=tau)


@pytest.fixture
def fake_fit(monkeypatch: pytest.MonkeyPatch) -> list[tuple[LoadedDatasetBundle, dict[str, Any]]]:
    """Replace fitting; the score is alpha for classification, and the 'ws' null always fails."""
    calls: list[tuple[LoadedDatasetBundle, dict[str, Any]]] = []

    def _fit(bundle: LoadedDatasetBundle, params: dict[str, Any], **_: Any) -> RunOutcome:
        calls.append((bundle, params))
        if params.get("null_model") == "ws":
            raise RuntimeError("boom")
        alpha = float(params.get("alpha", 0.5))
        scores = {"accuracy": alpha} if bundle.task_type == "classification" else {"nrmse": alpha, "smape": 1.0}
        return _outcome(bundle, params, scores)

    def _resolve(_: str, params: dict[str, Any]) -> SimpleNamespace:
        whole_brain = params.get("selection") == "ALL" or params["null_model"] == "none"
        return SimpleNamespace(root_ids=np.array([3, 1, 2] if whole_brain else [1, 2, 4]))

    monkeypatch.setattr(runner, "fit_and_evaluate", _fit)
    monkeypatch.setattr(runner, "resolve_circuit", _resolve)
    return calls


@pytest.mark.parametrize(("text", "name", "match"), [
    ("0.1, x", "alpha", "not a number"), ("1.5", "alpha", "out of range"), ("0", "alpha", "out of range"),
    ("-0.1", "c_wait", "out of range"), ("nan", "c_wait", "out of range"), (" , ", "alpha", "at least one"),
    ("inf", "gamma_in", "out of range"),
])
def test_parse_float_list_rejects(text: str, name: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        sweeps.parse_float_list(text, name)


def test_parse_float_list_accepts_zero_cost_and_drops_duplicates() -> None:
    assert sweeps.parse_float_list("0.0, 0.1,0.10, 1e-3,", "c_wait") == [0.0, 0.1, 1e-3]


def test_base_params_filters_and_disables_tracking() -> None:
    selection = SidebarSelection("classification", "static_ridge", "both", {**SMALL, "horizon": 5})
    params, dropped = sweeps.base_params(selection, track=False)
    assert dropped == ["horizon"]
    assert (params["tracking"], params["backend"], params["strategy"]) == ((), "pytorch", "static_ridge")
    assert sweeps.base_params(selection, track=True)[0]["tracking"] == ("mlflow",)


def test_failed_trial_is_a_row_and_the_rest_still_run(fake_fit: list) -> None:
    progress: list[tuple[int, int]] = []
    rows = sweeps.run_sweep(
        _classification(), {"seed": 3, "strategy": "static_ridge"}, sweeps.SweepPlan(sweeps.topology_trials(2)),
        on_progress=lambda done, total, _: progress.append((done, total)),
    )
    assert [r["null_model"] for r in rows] == ["none", "er", "er", "ws", "ws", "ms", "ms", "snowball", "snowball"]
    assert {r["error"] for r in rows if r["null_model"] == "ws"} == {"RuntimeError: boom"}
    assert all(r["error"] is None for r in rows if r["null_model"] != "ws")
    assert progress[0] == (0, 9) and progress[-1] == (9, 9)


def test_whole_brain_snowball_is_skipped_and_left_out_of_the_summary(fake_fit: list) -> None:
    params = {"seed": 3, "strategy": "static_ridge", "selection": "ALL"}
    rows = sweeps.run_sweep(_classification(), params, sweeps.SweepPlan(sweeps.topology_trials(2)))
    snowballs = [r for r in rows if r["null_model"] == "snowball"]
    assert len(snowballs) == 2 and all("Not a surrogate" in r["skipped"] and "accuracy" not in r for r in snowballs)
    assert "snowball" not in {params["null_model"] for _, params in fake_fit}
    entry = next(s for s in sweeps.summarise_topologies(rows, "accuracy") if s["null_model"] == "snowball")
    assert (entry["graphs"], entry["skipped"], entry["failed"], entry["mean"]) == (0, 2, 0, None)


def test_null_replicates_vary_the_index_and_never_the_seed() -> None:
    trials = sweeps.topology_trials(3)
    assert [t.overrides["null_index"] for t in trials if t.overrides["null_model"] == "er"] == [0, 1, 2]
    assert not any("seed" in t.overrides for t in trials)


@pytest.mark.parametrize(("metric", "as_good", "first"), [("accuracy", 1, "ms"), ("nrmse", 2, "er")])
def test_topology_summary_respects_metric_direction(metric: str, as_good: int, first: str) -> None:
    def _row(kind: str, value: float) -> dict[str, Any]:
        return {"null_model": kind, metric: value, "error": None}

    rows = [_row("none", 0.5), _row("er", 0.4), _row("er", 0.6), _row("er", 0.3), _row("ms", 0.9)]
    summary = sweeps.summarise_topologies(rows, metric)
    er = next(s for s in summary if s["null_model"] == "er")
    assert er["graphs as good as real"] == as_good
    assert er["sd"] == pytest.approx(np.std([0.4, 0.6, 0.3], ddof=1))
    assert next(s for s in summary if s["null_model"] == "ms")["sd"] is None
    assert summary[0]["null_model"] == first and summary[-1]["mean"] is None


def test_truncate_bundle_handles_jagged_and_fixed_length() -> None:
    cut, earliness = sweeps.truncate_bundle(_classification(), 0.1)
    assert cut.X_train.shape == (24, 1, 3) and earliness == pytest.approx(0.1)
    jagged = _classification(jagged=True)
    cut, earliness = sweeps.truncate_bundle(jagged, 0.5)
    assert [a.shape[1] for a in cut.X_test[:5]] == [10, 11, 11, 12, 12]
    assert 0.5 <= earliness < 0.53
    assert jagged.X_test[0].shape == (1, 20)


def test_pareto_auc_supports_both_rules_and_needs_a_point() -> None:
    points = [{"mean_earliness": 0.5, "accuracy": 0.9}]
    assert sweeps.pareto_auc(points, 0.5) == pytest.approx(0.5 * 0.7 + 0.5 * 0.9)
    assert sweeps.pareto_auc(points, 0.5, "step") == pytest.approx(0.5 * 0.5 + 0.5 * 0.9)
    assert sweeps.pareto_auc([], 0.5) is None


@pytest.mark.parametrize("jagged", [False, True])
def test_classification_validation_split_is_stratified_and_from_training(jagged: bool) -> None:
    bundle = _classification(jagged=jagged)
    val = sweeps.validation_bundle(bundle, 0.25, 24, 0)
    assert np.bincount(val.y_test).tolist() == [3, 3] and len(val.X_train) == 18
    train = {np.asarray(a).tobytes() for a in bundle.X_train}
    fit, held = ({np.asarray(a).tobytes() for a in part} for part in (val.X_train, val.X_test))
    assert fit | held == train and not fit & held


def test_validation_split_error_messages() -> None:
    bundle = _classification(3)
    with pytest.raises(ValueError, match=r"at least 2 training series.*1 \(1\)"):
        sweeps.validation_bundle(bundle, 0.25, 24, 0)
    with pytest.raises(ValueError, match="last 80 training steps"):
        sweeps.validation_bundle(_forecasting(), 0.25, 80, 0)


def test_forecast_validation_is_the_last_training_block() -> None:
    bundle = _forecasting()
    val = sweeps.validation_bundle(bundle, 0.25, 24, 0)
    assert np.array_equal(np.concatenate([val.y_train, val.y_test], axis=1), bundle.y_train)
    assert val.y_test.shape == (1, 24)


def test_random_search_is_distinct_seeded_and_capped() -> None:
    space = {"selection": ["CX", "MB"], "alpha": [0.1, 0.2, 0.3]}
    grid = sweeps.search_configs(space, None, 0)
    drawn = sweeps.search_configs(space, 4, 7)
    assert len(grid) == 6 and drawn == sweeps.search_configs(space, 4, 7)
    assert len({tuple(c.values()) for c in drawn}) == 4 and all(c in grid for c in drawn)
    assert len(sweeps.search_configs(space, 99, 7)) == 6


def test_search_tests_only_the_validation_winner_on_the_full_bundle(fake_fit: list) -> None:
    bundle = _forecasting()
    val = sweeps.validation_bundle(bundle, 0.25, 24, 0)
    plan = sweeps.search_plan(val, [{"alpha": a} for a in (0.5, 0.2, 0.7)], "nrmse")
    rows = sweeps.run_sweep(bundle, {"strategy": "static_ridge"}, plan)
    assert [r["split"] for r in rows] == ["validation"] * 3 + ["test"]
    assert rows[-1]["alpha"] == 0.2
    assert [b is bundle for b, _ in fake_fit] == [False, False, False, True]


# --- Rendering ---------------------------------------------------------------------------------------


def _app(bundle, selection):  # unannotated: AppTest runs this source without the module imports
    import streamlit as st

    from biocrrl.app.tab_ablation import render_ablation_tab

    render_ablation_tab(st, bundle, selection)


def _open(bundle: Any, selection: SidebarSelection, workflow: str | None = None) -> AppTest:
    at = AppTest.from_function(_app, args=(bundle, selection), default_timeout=100).run()
    if workflow:
        at.radio(key="tab_ablation_workflow").set_value(workflow).run()
    assert not at.exception
    return at


def _texts(elements: Any) -> str:
    return " ".join(str(e.value) for e in elements)


def test_render_without_bundle_and_with_mismatched_task() -> None:
    assert "Load a dataset" in _open(None, _selection("classification")).info[0].value
    assert "sidebar task is classification" in _open(_forecasting(), _selection("classification")).error[0].value
    assert "only for classification" in _open(_forecasting(), _selection("forecasting"), "pareto").info[0].value


def test_render_topology_reports_failures_and_no_significance(fake_fit: list) -> None:
    at = _open(_classification(), _selection("classification", weight_norm="in_strength"))
    assert not at.warning and "5 runs" in at.button[0].label
    at.button(key="tab_ablation_topology_run").click().run()
    assert not at.exception
    assert "1 of 5 runs failed" in _texts(at.warning)
    assert "nothing about significance" in _texts(at.caption)
    assert all(params["tracking"] == () for _, params in fake_fit)
    at.run()
    assert len(fake_fit) == 5 and "Results on Toy" in _texts(at.markdown)


def test_render_skipped_snowball_and_seed_note(fake_fit: list) -> None:
    at = _open(_classification(), _selection("classification", selection="ALL"))
    assert "only the graph changes" in _texts(at.caption)
    at.button(key="tab_ablation_topology_run").click().run()
    assert not at.exception and "Skipped 1 runs. Not a surrogate" in _texts(at.warning)


@pytest.mark.parametrize("workflow", ["topology", "pareto", "search"])
@pytest.mark.parametrize("query", ["", "NOT_A_REGION"])
def test_render_invalid_sidebar_selection_blocks_the_run(workflow: str, query: str) -> None:
    at = _open(_classification(), _selection("classification", selection=query), workflow)
    assert len(at.error) == 1 and not at.button


def test_render_search_and_invalid_input(fake_fit: list) -> None:
    at = _open(_classification(), _selection("classification"), "search")
    at.text_input(key="tab_ablation_alpha").set_value("0.1, 2").run()
    assert "alpha: 2 is out of range" in at.error[0].value and not at.button
    at.text_input(key="tab_ablation_alpha").set_value("0.1, 0.3").run()
    at.button(key="tab_ablation_search_run").click().run()
    assert not at.exception
    assert [m.value for m in at.metric] == ["0.3000", "0.3000"]
    assert "Best validation accuracy" in at.metric[0].label and "Test accuracy" in at.metric[1].label


def test_interrupted_sweep_keeps_finished_rows(fake_fit: list, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.runtime.scriptrunner import StopException

    inner = runner.fit_and_evaluate

    def _stop_on_third(*args: Any, **kwargs: Any) -> RunOutcome:
        if len(fake_fit) == 2:
            raise StopException
        return inner(*args, **kwargs)

    monkeypatch.setattr(runner, "fit_and_evaluate", _stop_on_third)
    at = _open(_classification(), _selection("classification"))
    at.button(key="tab_ablation_topology_run").click().run()
    at.run()
    assert "2 of 5 runs finished" in _texts(at.warning)


def test_real_pareto_sweep_on_jagged_input() -> None:
    at = _open(_classification(jagged=True), _selection("classification"), "pareto")
    at.text_input(key="tab_ablation_c_wait").set_value("0.1").run()
    at.text_input(key="tab_ablation_prefixes").set_value("0.5").run()
    at.button(key="tab_ablation_pareto_run").click().run()
    assert not at.exception
    rows = at.session_state["tab_ablation_results"]["pareto"]["rows"]
    assert [r["error"] for r in rows] == [None, None]
    assert all(0.0 < r["mean_earliness"] <= 1.0 for r in rows)
    assert "trapezoid" in at.metric[0].label and "Step rule: " in _texts(at.caption)


def test_real_forecast_search() -> None:
    at = _open(_forecasting(), _selection("forecasting", horizon=8), "search")
    at.text_input(key="tab_ablation_alpha").set_value("0.2, 0.6").run()
    at.button(key="tab_ablation_search_run").click().run()
    assert not at.exception
    rows = at.session_state["tab_ablation_results"]["search"]["rows"]
    assert [(r["split"], r["error"]) for r in rows] == [("validation", None)] * 2 + [("test", None)]
