"""Data Explorer and Connectome tabs: a facade over the runner and the pure builders in explorer_figures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from biocrrl import preprocessing as prep
from biocrrl.app import explorer_figures as xf
from biocrrl.app import runner
from biocrrl.app.contracts import LoadedDatasetBundle, SidebarSelection, TaskType
from biocrrl.connectome.taxonomy import TaxonomyRegistry
from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExtractedCircuit
from biocrrl.core.exceptions import BioCRRLError
from biocrrl.core.hardware import resolve_k_sub
from biocrrl.core.seeds import SeedRegistry
from biocrrl.reservoir import InputEncoder, compute_perturbation_and_snr_diagnostics

MAX_SHOWN, MAX_PROBE_STEPS = 6, 1000  # classes or channels drawn; input steps in one diagnostic
NO_SIGNAL_DB = -100.0  # below this the backend is reporting its numeric floor for zero signal, not a measurement
_CIRCUIT_KEY = "explorer_inspection"
_PROBE_KEY = "explorer_propagation"
_USER_ERRORS = (ValueError, RuntimeError, OSError, MemoryError, BioCRRLError)

# A cheap static readout: only the reservoir and input encoder it builds are used afterwards.
_PROBE_OVERRIDES: dict[str, Any] = {
    "strategy": "static_ridge", "backend": "pytorch", "tracking": (), "population": "all", "use_cv": False,
    "class_weight": "none", "calibrate_temperature": False, "pooling": "projected_mean", "d_proj": 32,
    "forecast_mode": "direct", "horizon": 1, "k_sub": 1,
}


# --- facade (no Streamlit) -------------------------------------------------------------------
@dataclass(frozen=True)
class Inspection:
    """One inspected circuit together with the settings that produced it."""

    fingerprint: str
    circuit: ExtractedCircuit
    analysis: xf.CircuitAnalysis
    pool: tuple[str, int] | None


def input_channels(bundle: LoadedDatasetBundle | None, params: dict[str, Any]) -> int | None:
    """Channels the reservoir receives, counting the observation masks the classifier can append."""
    if bundle is None:
        return None
    if bundle.task_type == "forecasting":
        return int(np.atleast_2d(bundle.y_train).shape[0])
    first = bundle.X_train[0]
    return int(np.atleast_2d(first).shape[0]) * (2 if params.get("append_observed_mask") else 1)


def circuit_fingerprint(task_type: TaskType, params: dict[str, Any], n_channels: int | None) -> str:
    """The settings that affect the circuit or its input, as one string, so unrelated edits do not mark it stale."""
    cfg = BioCRRLConfig.from_flat_params(task_type=task_type, **params)
    parts = [getattr(cfg, s).model_dump_json() for s in ("connectome", "selection", "reservoir", "input")]
    return "|".join([*parts, str(cfg.seed), str(n_channels)])


def inspect_circuit(task_type: TaskType, params: dict[str, Any], n_channels: int | None) -> Inspection:
    """Resolve the configured circuit and reduce it to displayable summaries."""
    circuit, pool = runner.resolve_circuit(task_type, params), None
    if n_channels is not None:  # the pool choice only depends on one versus several channels
        cfg = BioCRRLConfig.from_flat_params(task_type=task_type, **params)
        spec = InputEncoder.build(circuit, min(n_channels, 2), cfg.input, SeedRegistry(cfg.seed)).spec
        pool = (spec.resolved_sensory_pool, spec.fallback_tier)
    return Inspection(circuit_fingerprint(task_type, params, n_channels), circuit, xf.analyse_circuit(circuit), pool)


def probe_input(bundle: LoadedDatasetBundle, params: dict[str, Any], sample: int) -> tuple[np.ndarray, int]:
    """(preprocessed (D, T) input, micro-steps per input step), prepared as the estimators prepare it."""
    if bundle.task_type == "forecasting":
        y = np.atleast_2d(np.asarray(bundle.y_train, dtype=np.float64))
        if not np.isfinite(y).all():
            raise ValueError("The training series has missing values, which the forecaster does not accept.")
        u, median_length = np.asarray(prep.ForecastStandardScaler().fit(y).transform(y)), y.shape[1]
    else:
        items = prep.normalize_input_collection(bundle.X_train)
        filled, mask = prep.impute_missing_temporal([items[sample]], bool(params.get("append_observed_mask")))
        u = prep.znormalise_series(filled, channel_is_mask=mask)[0]
        median_length = float(np.median([a.shape[1] for a in items]))
    cfg = BioCRRLConfig.from_flat_params(task_type=bundle.task_type, **params)
    return u.astype(np.float32), resolve_k_sub(cfg.reservoir.k_sub, median_length)


def build_probe_stepper(bundle: LoadedDatasetBundle, params: dict[str, Any], circuit: ExtractedCircuit) -> Any:
    """Fit a tiny static readout on the given circuit and return the reservoir stepper it built."""
    accepted = runner.accepted_params(bundle.task_type)
    merged = {**params, **{k: v for k, v in _PROBE_OVERRIDES.items() if k in accepted}}
    est = runner.build_estimator(bundle.task_type, merged)
    if bundle.task_type == "forecasting":
        est.fit(np.atleast_2d(bundle.y_train)[:, :64], circuit=circuit)
    else:
        few = [a[:, :16] for a in prep.normalize_input_collection(bundle.X_train[:2])]
        est.fit(few, np.asarray(bundle.y_train)[: len(few)], circuit=circuit)
    stepper = est.strategy_.stepper_
    if stepper.circuit.cache_key != circuit.cache_key:
        raise RuntimeError("The diagnostic reservoir does not match the inspected circuit.")
    return stepper


def run_propagation(bundle: LoadedDatasetBundle, params: dict[str, Any], circuit: ExtractedCircuit,
                    sample: int, steps: int) -> dict[str, Any]:
    """Per-neuropil arrival step and SNR; neuropils that never cross the threshold have arrival None."""
    u, k_sub = probe_input(bundle, params, sample)
    stepper = build_probe_stepper(bundle, params, circuit)
    raw = compute_perturbation_and_snr_diagnostics(stepper, u[:, :steps], k_sub=k_sub, seed=stepper.seeds.master_seed)
    noisy = float(stepper.reservoir_cfg.sigma_noise) > 0.0
    regions, rows = TaxonomyRegistry().neuropil_to_super_region, []
    for name, count in zip(*(a.tolist() for a in np.unique(circuit.primary_neuropils, return_counts=True))):
        arrival, snr = raw["arrival_latency_by_neuropil"][name], raw["snr_db_by_neuropil"][name]
        rows.append({
            "neuropil": name or "(none)", "super-region": regions.get(name, "not in taxonomy"), "neurons": count,
            "status": "not detected" if arrival is None else "detected", "arrival step": arrival,
            "SNR (dB)": snr if noisy and snr > NO_SIGNAL_DB else None,
        })
    rows.sort(key=lambda r: (r["arrival step"] is None, r["arrival step"] or 0, r["neuropil"]))
    return {
        "rows": rows, "noisy": noisy, "k_sub": k_sub, "steps": min(steps, u.shape[1]),
        "direct": stepper.encoder.spec.n_injected == circuit.n_neurons,
        "active": raw["mean_active_signal_fraction"], "saturated": raw["mean_saturation_fraction"],
    }


def neuropil_directory(taxonomy: TaxonomyRegistry) -> list[dict[str, str]]:
    """One row per neuropil with only the roles the taxonomy file defines."""
    roles = {k if k == "relay_fallback" else f"sensory ({k})": v for k, v in taxonomy.sensory_periphery.items()}
    roles["associative_feedback"] = taxonomy.associative_neuropils
    return [
        {"super-region": region, "neuropil": name,
         "roles": ", ".join(role for role, pool in roles.items() if name in pool) or "none listed"}
        for region, members in taxonomy.super_regions.items() for name in members
    ]


# --- rendering -------------------------------------------------------------------------------
def _is_dark(st: Any) -> bool:
    return getattr(getattr(st.context, "theme", None), "type", None) == "dark"


def _chart(st: Any, fig: Any, key: str) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, key=f"explorer_{key}")


def _table(st: Any, rows: list[dict[str, Any]], key: str, **options: Any) -> None:
    st.dataframe(rows, width="stretch", hide_index=True, key=f"explorer_{key}", **options)


def _downsampling_note(st: Any, length: int) -> None:
    if length > xf.MAX_POINTS:
        st.caption(f"Series longer than {xf.MAX_POINTS} steps are downsampled for display; peaks are kept.")


def _render_classification(st: Any, bundle: LoadedDatasetBundle) -> None:
    train, test = prep.normalize_input_collection(bundle.X_train), prep.normalize_input_collection(bundle.X_test)
    y = np.asarray(bundle.y_train)
    classes = np.unique(y).tolist()
    n_channels, dark = int(train[0].shape[0]), _is_dark(st)
    tag = f"{bundle.name}_{n_channels}_{len(classes)}"
    left, right = st.columns([3, 1])
    shown = left.multiselect("Classes", classes, default=classes[:MAX_SHOWN], max_selections=MAX_SHOWN,
                             key=f"explorer_classes_{tag}")
    channel = right.selectbox("Channel", range(n_channels), key=f"explorer_channel_{tag}")
    st.subheader("Sample waveforms")
    if shown:
        _chart(st, xf.class_waveform_figure(train, y, shown, channel, dark=dark), "waveforms")
        st.caption("The first three training samples of each class, unnormalised.")
    else:
        st.info("Choose at least one class.")
    _downsampling_note(st, max(a.shape[1] for a in train))
    st.subheader("Class balance")
    balance = xf.class_balance(y, bundle.y_test)
    ratio = max(r["train"] for r in balance) / min(r["train"] for r in balance if r["train"])
    st.caption(f"Largest to smallest training class: {ratio:.1f} to 1" + (" (imbalanced)." if ratio >= 1.5 else "."))
    _chart(st, xf.class_balance_figure(balance, dark), "balance")
    _table(st.expander("Class counts"), balance, "balance_table")
    _table(st, [xf.collection_summary("train", train), xf.collection_summary("test", test)], "lengths")


def _render_forecasting(st: Any, bundle: LoadedDatasetBundle) -> None:
    y_tr, y_te = (np.atleast_2d(np.asarray(y, dtype=np.float64)) for y in (bundle.y_train, bundle.y_test))
    n_channels, dark = y_tr.shape[0], _is_dark(st)
    channels = list(range(min(n_channels, 3)))
    if n_channels > 3:
        channels = st.multiselect("Channels", range(n_channels), default=channels, max_selections=MAX_SHOWN,
                                  key=f"explorer_channels_{bundle.name}_{n_channels}")
    st.subheader("Training and test series")
    if channels:
        _chart(st, xf.forecast_split_figure(y_tr, y_te, sorted(channels), dark), "split")
        st.caption(f"The vertical line marks the end of training, after {y_tr.shape[1]:,} steps.")
    else:
        st.info("Choose at least one channel.")
    _downsampling_note(st, max(y_tr.shape[1], y_te.shape[1]))
    if n_channels == 3:
        st.subheader("Phase portrait (training series, at most 4,000 points)")
        _chart(st, xf.phase_portrait_figure(y_tr, dark, max_points=4000), "phase")
    st.subheader("Summary statistics")
    _table(st, xf.series_stats("train", y_tr) + xf.series_stats("test", y_te), "stats")


_DATA_VIEWS = {"classification": _render_classification, "forecasting": _render_forecasting}


def render_data_tab(st: Any, bundle: LoadedDatasetBundle | None) -> None:
    """Render the Time-Series Data Explorer for the active dataset."""
    if bundle is None:
        st.info("Load a dataset in the sidebar to explore it here.")
        return
    try:
        _DATA_VIEWS[bundle.task_type](st, bundle)
    except _USER_ERRORS as exc:
        st.error(f"Cannot display this dataset: {exc}")


def _render_directory(st: Any) -> None:
    taxonomy = TaxonomyRegistry()
    rows = neuropil_directory(taxonomy)
    st.subheader("Super-regions and neuropils")
    region = st.selectbox("Super-region", ["All", *taxonomy.super_regions], key="explorer_region")
    chosen = [r for r in rows if region in ("All", r["super-region"])]
    _table(st, chosen, "directory", height=300)
    st.caption(f"{len(chosen)} of {len(rows)} neuropils. The taxonomy file does not define premotor roles.")


def _render_circuit(st: Any, found: Inspection) -> None:
    a, dark = found.analysis, _is_dark(st)
    cards = xf.circuit_cards(found.circuit, a, found.pool)
    for start in range(0, len(cards), 3):
        for col, (label, value, note) in zip(st.columns(3), cards[start : start + 3]):
            col.metric(label, value, help=note)
    st.markdown("**Connectivity**")
    _chart(st, xf.adjacency_figure(a, dark), "adjacency")
    g = a.grid_counts.shape[0]
    st.caption(f"Neurons are ordered by primary neuropil in {g} x {g} bins. Blank cells have no connection.")
    left, right = st.columns(2)
    left.markdown("**Degree distribution**")
    _chart(left, xf.degree_figure(a, dark), "degree")
    left.caption(f"Largest in-degree {a.max_degree[0]:,}, out-degree {a.max_degree[1]:,}. Not drawn: "
                 f"{a.zero_degree[0]:,} neurons without inputs and {a.zero_degree[1]:,} without outputs.")
    right.markdown("**Signed weights (Dale's law)**")
    _chart(right, xf.weight_figure(a, dark), "weights")


def _render_propagation(st: Any, bundle: LoadedDatasetBundle | None, selection: SidebarSelection,
                        found: Inspection, stale: bool) -> None:
    st.subheader("Signal propagation")
    if bundle is None:
        st.info(f"Load a {selection.task_type} dataset to run this diagnostic.")
        return
    left, right = st.columns(2)
    sample, length = 0, np.atleast_2d(bundle.y_train).shape[-1]
    if bundle.task_type == "classification":
        last = len(bundle.X_train) - 1
        sample = int(left.number_input("Training sample", 0, last, 0, key=f"explorer_sample_{last}"))
        length = np.atleast_2d(bundle.X_train[sample]).shape[-1]
    limit = min(length, MAX_PROBE_STEPS)
    steps = int(right.number_input("Input steps", 1, limit, min(limit, 200), key=f"explorer_steps_{limit}"))
    token = (found.fingerprint, bundle.name, sample, steps, length)
    label = "📡 Run Signal Propagation Latency & SNR Diagnostic"
    if st.button(label, key="explorer_run_propagation", disabled=stale):
        st.session_state.pop(_PROBE_KEY, None)
        try:
            with st.spinner("Propagating the sample through the circuit..."):
                result = run_propagation(bundle, selection.estimator_params, found.circuit, sample, steps)
            st.session_state[_PROBE_KEY] = (token, result)
        except _USER_ERRORS as exc:
            st.error(f"The diagnostic failed: {exc}")
    if _PROBE_KEY not in st.session_state:
        return
    made_with, result = st.session_state[_PROBE_KEY]
    if made_with != token or stale:
        st.warning("These results are from earlier settings. Run the diagnostic again.")
    rows, silent = result["rows"], sum(r["arrival step"] is None for r in result["rows"])
    reached, *others = st.columns(3)
    reached.metric("Neuropils reached", f"{len(rows) - silent} of {len(rows)}")
    for col, share in zip(others, ("active", "saturated")):
        col.metric(f"Mean {share} neurons", f"{100 * result[share]:.1f}%")
    notes = (
        (True, f"PyTorch run over {result['steps']} input steps, {result['k_sub']} reservoir update(s) per step."),
        (silent, f"{silent} neuropil(s) not detected: their mean activity never exceeded 1e-6."),
        (result["direct"], "Every neuron receives input directly here, so arrival steps do not show propagation."),
        (not result["noisy"], "SNR is not available because the reservoir noise is set to zero."),
        (result["noisy"] and any(r["SNR (dB)"] is None for r in rows), "A blank SNR means no signal arrived."),
    )
    st.caption(" ".join(text for applies, text in notes if applies))
    _chart(st, xf.propagation_figure(rows, _is_dark(st)), "propagation")
    _table(st, rows, "propagation_table")


def render_connectome_tab(st: Any, bundle: LoadedDatasetBundle | None, selection: SidebarSelection) -> None:
    """Render the neuropil directory, circuit inspector, and propagation diagnostic."""
    _render_directory(st)
    st.subheader("Active circuit")
    params = selection.estimator_params
    bundle = bundle if bundle is not None and bundle.task_type == selection.task_type else None
    try:
        channels = input_channels(bundle, params)
        current = circuit_fingerprint(selection.task_type, params, channels)
        if st.button("🔬 Inspect Active Extracted Circuit", key="explorer_inspect"):
            st.session_state.pop(_CIRCUIT_KEY, None)
            st.session_state.pop(_PROBE_KEY, None)
            with st.spinner("Extracting the circuit; the first load can take a while..."):
                st.session_state[_CIRCUIT_KEY] = inspect_circuit(selection.task_type, params, channels)
    except _USER_ERRORS as exc:
        st.error(f"Cannot inspect this circuit: {exc}")
        return
    found = st.session_state.get(_CIRCUIT_KEY)
    if found is None:
        st.info("Inspect the circuit chosen in the sidebar to see its size, structure, and weights.")
        return
    stale = found.fingerprint != current
    if stale:
        st.warning(f"Out of date: {found.circuit.selection_query!r} from earlier settings. Inspect again.")
    _render_circuit(st, found)
    _render_propagation(st, bundle, selection, found, stale)
