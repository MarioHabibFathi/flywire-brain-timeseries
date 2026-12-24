"""Data Explorer and Connectome tab: pure builders, facade, and Streamlit render tests."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from streamlit.testing.v1 import AppTest

from biocrrl.app import explorer_figures as xf
from biocrrl.app import tab_explorer as tab
from biocrrl.app.contracts import LoadedDatasetBundle, SidebarSelection
from biocrrl.connectome.taxonomy import TaxonomyRegistry

PARAMS = {"selection": "NO", "device": "cpu", "d_proj": 32, "tracking": ()}


def _tiny_circuit() -> SimpleNamespace:
    """W[post, pre]: neuron 0 drives 1 and 2, neuron 1 inhibits 2. Neuron 2 drives nothing."""
    dense = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.4, -0.3, 0.0]])
    return SimpleNamespace(
        w_init_csr_cpu=dense.to_sparse_csr(), n_neurons=3, n_edges=3, primary_neuropils=np.array(["A", "B", "C"]),
        spectral_radius_raw=0.0, spectral_radius_scaled=1.0, esp_delta=0.5, esp_passed=False,
        kc_mbon_map=SimpleNamespace(csr_val_idx=torch.empty(0)),
    )


def _bundle(task: str, channels: int = 1) -> LoadedDatasetBundle:
    rng = np.random.default_rng(0)
    if task == "forecasting":
        y = np.sin(np.arange(160) / 7.0 + np.arange(channels)[:, None])
        return LoadedDatasetBundle("series", "forecasting", None, y[:, :120], None, y[:, 120:])
    X = [rng.standard_normal((channels, 30 + i)).astype(np.float32) for i in range(6)]
    X[0][0, 3] = np.nan
    y = np.array(["a", "a", "a", "a", "b", "b"])
    return LoadedDatasetBundle("cls", "classification", X, y, X[:2], np.array(["a", "c"]))


def test_csr_orientation_gives_in_degree_from_rows() -> None:
    w = _tiny_circuit().w_init_csr_cpu
    k_in, k_out = xf.degrees(w.crow_indices().numpy(), w.col_indices().numpy(), 3)
    assert k_in.tolist() == [0, 1, 2]
    assert k_out.tolist() == [2, 1, 0]


def test_circuit_analysis_and_cards_on_tiny_matrix() -> None:
    circuit = _tiny_circuit()
    a = xf.analyse_circuit(circuit)
    assert a.grid_counts.tolist() == [[0, 0, 0], [1, 0, 0], [1, 1, 0]]
    assert (a.n_excitatory, a.n_inhibitory, a.zero_degree, a.max_degree) == (2, 1, (1, 1), (2, 2))
    assert a.weight_hist.sum() == 3
    cards = {label: value for label, value, _ in xf.circuit_cards(circuit, a, None)}
    assert cards["Density"] == "50%"
    assert cards["Dale E : I ratio"] == "2.00 : 1"
    assert cards["Scaled spectral radius"] == cards["Sensory pool (tier)"] == "not available"
    assert "failed" in cards["ESP delta"]


def test_bin_adjacency_conserves_edges_when_bins_are_uneven() -> None:
    dense = np.random.default_rng(1).random((10, 10)) < 0.4
    crow, col = np.concatenate([[0], dense.sum(1).cumsum()]), np.nonzero(dense)[1]
    counts, capacity = xf.bin_adjacency(crow, col, np.arange(10), grid=4)
    assert counts.shape == (4, 4) and counts.sum() == dense.sum() and capacity.sum() == 100


def test_analysis_is_ordered_by_neuropil() -> None:
    circuit = _tiny_circuit()
    circuit.primary_neuropils = np.array(["C", "B", "A"])
    assert xf.analyse_circuit(circuit).grid_counts.tolist() == [[0, 1, 1], [0, 0, 1], [0, 0, 0]]


def test_decimation_keeps_spikes_ends_and_tolerates_gaps() -> None:
    y = np.zeros(50_000)
    y[12_345], y[30_001], y[40_000:41_000] = 9.0, -9.0, np.nan
    idx = xf.decimate_indices(y, 1000)
    assert idx.size <= 1002 and {0, 12_345, 30_001, 49_999} <= set(idx.tolist())
    assert np.isnan(y[idx]).any()


def test_dataset_summaries() -> None:
    b = _bundle("classification")
    assert xf.class_balance(b.y_train, b.y_test) == [
        {"class": "a", "train": 4, "test": 1}, {"class": "b", "train": 2, "test": 0},
        {"class": "c", "train": 0, "test": 1},
    ]
    s = xf.collection_summary("train", b.X_train)
    assert (s["min length"], s["max length"], s["samples"]) == (30, 35, 6)
    assert s["% missing"] == pytest.approx(100 / sum(a.size for a in b.X_train))
    stats = xf.series_stats("t", np.array([[1.0, np.nan, 3.0, 2.0], [np.nan] * 4]))
    assert (stats[0]["mean"], stats[0]["% missing"]) == (2.0, 25.0)
    assert (stats[1]["mean"], stats[1]["% missing"]) == (None, 100.0)


@pytest.mark.parametrize("dark", [False, True])
def test_figures_build_in_both_themes(dark: bool) -> None:
    b, y = _bundle("classification", 2), np.random.default_rng(0).standard_normal((3, 9000))
    assert len(xf.class_waveform_figure(b.X_train, b.y_train, ["a", "b"], 1, dark=dark).data) == 5
    assert len(xf.forecast_split_figure(y, y, [0, 2], dark).data) == 4
    assert len(xf.phase_portrait_figure(y, dark).data[0].x) <= 4000
    a = xf.analyse_circuit(_tiny_circuit())
    for build in (xf.adjacency_figure, xf.degree_figure, xf.weight_figure):
        assert build(a, dark).data


def test_directory_covers_taxonomy_without_invented_roles() -> None:
    rows = tab.neuropil_directory(TaxonomyRegistry())
    roles = {r["neuropil"]: r["roles"] for r in rows}
    assert len(roles) == 79 and len({r["super-region"] for r in rows}) == 11
    assert roles["AL_L"] == "sensory (olfactory)" and roles["GNG"] == "none listed"
    assert not any("premotor" in r for r in roles.values())


def test_fingerprint_tracks_only_circuit_settings() -> None:
    base = tab.circuit_fingerprint("classification", PARAMS, 1)
    assert tab.circuit_fingerprint("classification", {**PARAMS, "lambda0": 0.5}, 1) == base
    assert tab.circuit_fingerprint("classification", {**PARAMS, "rho_target": 0.5}, 1) != base
    assert tab.circuit_fingerprint("classification", PARAMS, 3) != base


@pytest.mark.parametrize("task, channels", [("classification", 2), ("forecasting", 3)])
def test_propagation_uses_the_inspected_circuit(task: str, channels: int) -> None:
    b, params = _bundle(task, channels), {**PARAMS, "sigma_noise": 0.0}
    if task == "classification":
        params["append_observed_mask"] = True
    found = tab.inspect_circuit(task, params, tab.input_channels(b, params))
    stepper = tab.build_probe_stepper(b, params, found.circuit)
    spec = stepper.encoder.spec
    assert stepper.circuit is found.circuit
    assert spec.n_channels == tab.input_channels(b, params)
    assert (spec.resolved_sensory_pool, spec.fallback_tier) == found.pool
    result = tab.run_propagation(b, params, found.circuit, 0, 10)
    assert result["steps"] == 10 and result["k_sub"] == (3 if task == "classification" else 1)
    assert sum(r["neurons"] for r in result["rows"]) == found.circuit.n_neurons
    assert all(r["SNR (dB)"] is None for r in result["rows"])
    assert xf.propagation_figure(result["rows"]).data


def test_propagation_hides_the_numeric_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    b, circuit = _bundle("forecasting"), _tiny_circuit()
    stepper = SimpleNamespace(reservoir_cfg=SimpleNamespace(sigma_noise=1e-5), seeds=SimpleNamespace(master_seed=1),
                              encoder=SimpleNamespace(spec=SimpleNamespace(n_injected=1)))
    monkeypatch.setattr(tab, "build_probe_stepper", lambda *_: stepper)
    monkeypatch.setattr(tab, "compute_perturbation_and_snr_diagnostics", lambda *_, **__: {
        "arrival_latency_by_neuropil": {"A": 1, "B": 4, "C": None}, "mean_active_signal_fraction": 0.5,
        "snr_db_by_neuropil": {"A": 40.0, "B": -3.0, "C": -190.0}, "mean_saturation_fraction": 0.0})
    rows = tab.run_propagation(b, PARAMS, circuit, 0, 10)["rows"]
    assert [r["SNR (dB)"] for r in rows] == [40.0, -3.0, None]
    assert [r["status"] for r in rows] == ["detected", "detected", "not detected"]


def _app(bundle, selection) -> None:  # type: ignore[no-untyped-def]
    import streamlit as st

    from biocrrl.app import tab_explorer

    tab_explorer.render_data_tab(st, bundle)
    tab_explorer.render_connectome_tab(st, bundle, selection)


def _run(task: str, params: dict, with_bundle: bool = True, channels: int = 1) -> AppTest:
    bundle = _bundle(task, channels) if with_bundle else None
    selection = SidebarSelection(task, "static_ridge", "pytorch", params)
    return AppTest.from_function(_app, args=(bundle, selection), default_timeout=60).run()


def test_render_without_dataset() -> None:
    at = _run("classification", PARAMS, with_bundle=False)
    assert not at.exception and "Load a dataset" in at.info[0].value
    at.button(key="explorer_inspect").click().run()
    assert not at.exception and not at.error
    assert {m.label: m.value for m in at.metric}["Sensory pool (tier)"] == "not available"


@pytest.mark.parametrize("task, channels", [("classification", 2), ("forecasting", 5)])
def test_render_inspect_propagate_then_stale(task: str, channels: int) -> None:
    at = _run(task, dict(PARAMS), channels=channels)
    assert not at.exception and not at.error
    at.button(key="explorer_inspect").click().run()
    assert {m.label: m.value for m in at.metric}["Neurons (N)"] == "834"
    at.button(key="explorer_run_propagation").click().run()
    assert not at.exception and not at.error
    assert any(m.label == "Neuropils reached" for m in at.metric)
    at.session_state["explorer_inspection"] = tab.Inspection("old", *[
        getattr(at.session_state["explorer_inspection"], f) for f in ("circuit", "analysis", "pool")])
    at.run()
    assert any("Out of date" in w.value for w in at.warning)
    assert at.button(key="explorer_run_propagation").disabled


def test_render_reports_bad_selection() -> None:
    at = _run("classification", {**PARAMS, "selection": "NOT_A_REGION"})
    at.button(key="explorer_inspect").click().run()
    assert not at.exception and "Cannot inspect this circuit" in at.error[0].value
