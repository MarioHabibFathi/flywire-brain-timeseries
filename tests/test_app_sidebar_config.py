"""Sidebar configuration: parameter table honesty, selection parsing, and rendered behaviour."""

from __future__ import annotations

import itertools
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from biocrrl.app import runner
from biocrrl.app import sidebar_config as sc
from biocrrl.app.contracts import LoadedDatasetBundle
from biocrrl.app.param_specs import ESTIMATE_PARAMS, PARAM_SPECS, SECTIONS, SpecContext
from biocrrl.core.config import BioCRRLConfig
from biocrrl.strategies.factory import ClassificationStrategyFactory

TASKS = ("classification", "forecasting")
STRATEGIES = ClassificationStrategyFactory.available()
SPECS = {s.name: s for s in PARAM_SPECS}


def _ctx(task: str, strategy: str, **values: Any) -> SpecContext:
    return SpecContext(task, strategy, {**{s.name: sc.param_defaults(task)[s.name] for s in PARAM_SPECS}, **values})


def _live(task: str, strategy: str, **values: Any) -> set[str]:
    core = sc.CoreSelection(task, strategy, "pytorch", 42)
    return set(sc.collect_params(core, "NO", _ctx(task, strategy, **values)))


def _bundle(name: str = "a", horizon: int = 12, protocol: str = "A", steps: int = 30) -> LoadedDatasetBundle:
    y = np.sin(np.arange(200.0 + steps))[None, :]
    return LoadedDatasetBundle(name, "forecasting", None, y[:, :200], None, y[:, 200:],
                               metadata={"horizon": horizon, "protocol": protocol})


@pytest.mark.parametrize(("task", "strategy"), list(itertools.product(TASKS, STRATEGIES)))
def test_params_accepted_for_every_option(task: str, strategy: str) -> None:
    core = sc.CoreSelection(task, strategy, "both", 7)
    base = _ctx(task, strategy)
    for spec in PARAM_SPECS:
        for option in spec.allowed_options(base) or (base.values[spec.name],):
            option = (option,) if spec.kind == "flags" else option
            ctx = replace(base, values={**base.values, spec.name: option})
            params = sc.collect_params(core, "NO", ctx)
            est = runner.build_estimator(task, params)
            cfg = BioCRRLConfig.from_flat_params(task_type=task, **est.get_params())
            assert cfg.strategy.name == strategy
    assert params["backend"] == "pytorch" and params["seed"] == 7


def test_table_is_consistent() -> None:
    assert len(SPECS) == len(PARAM_SPECS)
    assert {s.section for s in PARAM_SPECS} == {s.key for s in SECTIONS}
    assert {s.kind for s in PARAM_SPECS} <= set(sc.WIDGETS)
    assert set(next(s for s in sc.CORE_SPECS if s.name == "strategy").options) == set(STRATEGIES)
    assert set(sc.SUPER_REGION_ROLES) == set(sc._taxonomy().super_regions)
    assert set(ESTIMATE_PARAMS) <= set(SPECS) | {"selection", "strategy", "backend", "seed"}
    for task, spec in itertools.product(TASKS, PARAM_SPECS):
        default = sc.param_defaults(task)[spec.name]
        assert spec.coerce(default, _ctx(task, "static_ridge"), None) == default, spec.name


EARLY_AND_PLASTIC = ("s1_active_rl", "s2_plasticity", "s3_hybrid")


def test_label_permutation_is_not_offered_for_forecasting() -> None:
    options = SPECS["permutation_control"].allowed_options
    assert "label_permute" not in options(_ctx("forecasting", "s1_active_rl"))
    assert "label_permute" in options(_ctx("classification", "s1_active_rl"))


def test_controls_the_backend_ignores_are_not_sent() -> None:
    for task, strategy in itertools.product(TASKS, STRATEGIES):
        assert "routing_variant" not in _live(task, strategy)
        assert ("reward_type" in _live(task, strategy)) == ((task, strategy) == ("classification", "s2_plasticity"))
        assert ("obs_probe_logits" in _live(task, strategy)) == ((task, strategy) == ("classification", "s1_active_rl"))
        assert ("permutation_control" in _live("forecasting", strategy)) == (strategy in EARLY_AND_PLASTIC)
        assert "sigma_noise" in _live(task, strategy)  # v14.5 F6: also feeds the Tab 3 SNR diagnostic.
        early = task == "classification" and strategy in ("s1_active_rl", "s3_hybrid")
        assert ("early_norm_mode" in _live(task, strategy)) == early
    assert "permutation_control" in _live("classification", "s1_active_rl")
    assert "lambda_rls" not in _live("classification", "s2_plasticity")
    assert "eta" not in _live("forecasting", "s2_plasticity", protocol="B")
    assert "eta_online" in _live("forecasting", "s2_plasticity", protocol="B")
    assert "lambda_rls" not in _live("forecasting", "static_ridge")
    assert "lambda_rls" in _live("forecasting", "static_ridge", forecast_mode="adaptive")
    assert "d_proj" not in _live("classification", "static_ridge")
    assert "d_proj" in _live("classification", "static_ridge", pooling="projected_mean")
    assert "ppo_gamma" not in _live("forecasting", "s1_active_rl")
    assert not {"ppo_lr", "c_switch", "route_every"} & _live("forecasting", "s5_routing")


def test_resolve_selection() -> None:
    ok = sc.resolve_selection("CX+MB")
    assert ok.error is None and len(ok.resolved.neuropils) == 12 and ok.resolved.canonical_layer == 4
    for bad in ("", "FOO", "CX+", "CX-CX"):
        status = sc.resolve_selection(bad)
        assert status.resolved is None and status.error


def test_dataset_identity_and_bounds() -> None:
    assert sc.dataset_token(_bundle()) == sc.dataset_token(_bundle())
    assert sc.dataset_token(_bundle()) != sc.dataset_token(_bundle(horizon=6))
    assert sc.forecast_steps(None) is None and sc.forecast_steps(_bundle()) == 30
    assert SPECS["horizon"].coerce(99, SpecContext("forecasting", "static_ridge", {}, 30), 24) == 30
    params = {"selection": "NO", "d_proj": 128}
    assert sc.estimate_key(_bundle(), params) != sc.estimate_key(_bundle(), {**params, "d_proj": 256})
    assert sc.estimate_key(_bundle(), params) == sc.estimate_key(_bundle(), {**params, "eta": 0.1})


def _app() -> None:
    import streamlit as st

    from biocrrl.app import sidebar_config

    core = sidebar_config.render_core_selectors(st)
    st.session_state["result"] = sidebar_config.render_sidebar_config(st, core, st.session_state.get("bundle"))


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> Any:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(sc, "hardware_label", lambda: ("Test GPU", True))
    return AppTest.from_function(_app, default_timeout=60)


def _run(app: Any) -> Any:
    app.run()
    assert not app.exception, app.exception
    return app.session_state["result"]


def _set(app: Any, kind: str, name: str, value: Any) -> Any:
    getattr(app, kind)(key=f"sidebar_config_{name}").set_value(value)
    return _run(app)


def test_render_without_bundle(app: Any) -> None:
    result = _run(app)
    assert not result.run_clicked and app.button(key="sidebar_config_run").disabled
    assert app.button(key="sidebar_config_estimate").disabled
    assert result.estimator_params["selection"] == "CX"


def test_render_every_task_and_strategy(app: Any) -> None:
    _run(app)
    for task, strategy in itertools.product(TASKS, STRATEGIES):
        _set(app, "selectbox", "task_type", task)
        result = _set(app, "selectbox", "strategy", strategy)
        assert (result.task_type, result.strategy) == (task, strategy)
        runner.build_estimator(task, result.estimator_params)


def test_invalid_selection_blocks_run(app: Any) -> None:
    app.session_state["bundle"] = _bundle()
    app.session_state["sidebar_config_task_type"] = "forecasting"
    _run(app)
    _set(app, "selectbox", "selection_mode", "Custom expression (+/-)")
    result = _set(app, "text_input", "expression", "CX+NOPE")
    assert "NOPE" in app.error[0].value
    assert not result.run_clicked and app.button(key="sidebar_config_run").disabled
    _set(app, "text_input", "expression", "NO")
    app.button(key="sidebar_config_run").click()
    assert _run(app).run_clicked
    assert not _run(app).run_clicked


def test_horizon_and_protocol_follow_dataset(app: Any) -> None:
    app.session_state["bundle"] = _bundle()
    app.session_state["sidebar_config_task_type"] = "forecasting"
    assert _run(app).estimator_params["horizon"] == 12
    assert app.number_input(key="sidebar_config_horizon").max == 30
    assert _set(app, "number_input", "horizon", 20).estimator_params["horizon"] == 20
    assert _set(app, "slider", "alpha", 0.5).estimator_params["horizon"] == 20
    app.session_state["bundle"] = _bundle("b", horizon=50, protocol="B", steps=40)
    params = _run(app).estimator_params
    assert (params["horizon"], params["protocol"], params["alpha"]) == (40, "B", 0.5)


def test_edits_survive_hiding_and_backend_both(app: Any) -> None:
    _run(app)
    _set(app, "selectbox", "strategy", "s4_feedback")
    _set(app, "slider", "k_refine", 5)
    _set(app, "selectbox", "strategy", "static_ridge")
    assert _set(app, "selectbox", "strategy", "s4_feedback").estimator_params["k_refine"] == 5
    result = _set(app, "selectbox", "backend", "both")
    assert result.backend == "both" and result.estimator_params["backend"] == "pytorch"
    assert _set(app, "checkbox", "tracking_mlflow", True).estimator_params["tracking"] == ("mlflow",)
    _set(app, "selectbox", "null_model", "snowball")
    _set(app, "selectbox", "selection_mode", "Full brain (ALL)")
    assert "not a surrogate" in app.warning[0].value


def test_estimate_is_on_demand_cached_and_marked_stale(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_build(task: str, params: dict[str, Any]) -> Any:
        if params.get("null_model") == "er":
            raise ValueError("no circuit")
        return SimpleNamespace(estimate_resources=lambda data: calls.append(params) or SimpleNamespace(
            vram_mb=10.0, ram_mb=20.0))

    app.session_state["bundle"] = _bundle()
    app.session_state["sidebar_config_task_type"] = "forecasting"
    _run(app)
    monkeypatch.setattr(runner, "build_estimator", fake_build)
    _run(app)
    assert calls == [] and not app.metric
    app.button(key="sidebar_config_estimate").click()
    _run(app)
    assert len(calls) == 1 and [m.value for m in app.metric] == ["10", "20"]
    _set(app, "selectbox", "d_proj", 1024)
    assert len(calls) == 1 and any("Out of date" in c.value for c in app.caption)
    _set(app, "selectbox", "d_proj", 512)
    assert not any("Out of date" in c.value for c in app.caption)
    _set(app, "selectbox", "null_model", "er")
    app.button(key="sidebar_config_estimate").click()
    _run(app)
    assert "no circuit" in app.error[0].value


def test_real_estimate_on_small_circuit() -> None:
    core = sc.CoreSelection("forecasting", "static_ridge", "pytorch", 42)
    params = sc.collect_params(core, "NO", _ctx("forecasting", "static_ridge", device="cpu"))
    estimate = runner.build_estimator("forecasting", params).estimate_resources(_bundle().y_train)
    assert estimate.vram_mb == 0.0 and estimate.ram_mb > 0.0
