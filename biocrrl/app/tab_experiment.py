"""Tab 1: run one experiment (or both backends), show its result, and save or reload checkpoints."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from biocrrl.app import experiment_figures as figs
from biocrrl.app import runner, sota_view
from biocrrl.app.contracts import LoadedDatasetBundle, SidebarSelection
from biocrrl.estimators import UIProgressObserver
from biocrrl.experiments.leaderboard import BenchmarkReference, build_reference

_LOG = logging.getLogger(__name__)
_RUN_KEY, _UPLOAD_KEY = "tab_experiment_record", "tab_experiment_upload_record"
_CONTEXT_STEPS = 200
_BACKEND_LABELS = {"pytorch": "PyTorch", "tensorflow": "TensorFlow", "both": "PyTorch vs TensorFlow"}


@dataclass(frozen=True)
class ResultView:
    """What the result sections need, from a fresh run or from a reloaded checkpoint."""

    task_type: str
    strategy: str
    scored: dict[str, Any]
    diagnostics: dict[str, Any]
    wall_time_s: float | None
    train_tail: np.ndarray | None
    baselines: dict[str, float]
    reference: BenchmarkReference | None = None  # Published and classic scores for the dataset (v14.5 S2/S3).


@dataclass(frozen=True)
class RunRecord:
    """A finished or failed action, together with the settings that produced it."""

    dataset_name: str
    fingerprint: tuple[Any, ...]
    backend: str
    params: dict[str, Any]
    result: Any = None  # ResultView, or DualBackendComparisonResult when backend == "both".
    checkpoint: bytes | None = None
    error: str | None = None
    notes: tuple[str, ...] = ()
    log: tuple[str, ...] = ()


def is_stale(record: RunRecord, bundle: LoadedDatasetBundle, selection: SidebarSelection) -> bool:
    """True when the current sidebar or dataset no longer matches the shown result."""
    current = (figs.bundle_fingerprint(bundle), selection.backend, dict(selection.estimator_params))
    return current != (record.fingerprint, record.backend, record.params)


def make_view(
    bundle: LoadedDatasetBundle, strategy: str, scored: dict[str, Any], diagnostics: dict[str, Any],
    wall_time_s: float | None = None,
) -> ResultView:
    """Freeze the dataset context next to the scores: the sidebar may load other data later."""
    is_series = bundle.task_type == "forecasting"
    tail = np.array(np.atleast_2d(bundle.y_train)[:, -_CONTEXT_STEPS:], dtype=np.float64) if is_series else None
    return ResultView(bundle.task_type, strategy, scored, diagnostics, wall_time_s, tail,
                      dict(bundle.official_baselines), build_reference(bundle, scored))


def checkpoint_notes(est: Any, bundle: LoadedDatasetBundle) -> tuple[str, ...]:
    """Reject an incompatible checkpoint; return caveats for one that can be scored."""
    task = est.config_.task
    if task.type != bundle.task_type:
        raise ValueError(f"This is a {task.type} checkpoint, but the loaded dataset is for {bundle.task_type}.")
    expected, found = int(est.strategy_.n_channels_), figs.channel_count(bundle)
    if task.type == "classification" and est.config_.input.append_observed_mask:
        expected //= 2  # The fitted count includes one observed-mask channel per input channel.
    if expected != found:
        raise ValueError(f"The checkpoint expects {expected} channel(s), but the loaded dataset has {found}.")
    if task.type == "classification":
        unknown = sorted(set(np.unique(bundle.y_test).tolist()) - set(np.asarray(est.classes_).tolist()), key=str)
        return (f"The checkpoint never saw these test labels: {unknown}. They always count as errors.",) * bool(unknown)
    notes = []
    train_mean = np.mean(np.atleast_2d(np.asarray(bundle.y_train, dtype=np.float64)), axis=1)
    if not np.allclose(est.strategy_.scaler_.mean_, train_mean, rtol=1e-4, atol=1e-6):
        notes.append("This model was trained on a different series. Its forecast continues that series, not the "
                     "loaded one, so the scores below are not meaningful.")
    return tuple(notes)


# ---------------------------------------------------------------- result sections (registry)
def _is_dark(st: Any) -> bool:
    return getattr(getattr(st.context, "theme", None), "type", None) == "dark"


def _cards(st: Any, cards: Iterable[tuple[str, str, str | None]]) -> None:
    items = tuple(cards)
    for col, (label, value, help_text) in zip(st.columns(len(items)), items, strict=True):
        col.metric(label, value, help=help_text)


def _chart(st: Any, fig: Any, rows: list[dict[str, Any]], key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=f"{key}_chart")
    with st.expander("Show as table"):
        st.dataframe(rows, hide_index=True, width="stretch", key=f"{key}_table")


def _render_metrics(st: Any, view: ResultView, key: str) -> None:
    specs = [(*figs.METRIC_SPECS.get(k, (k, ".4g", None)), v) for k, v in view.scored["metrics"].items()]
    if view.wall_time_s is not None:
        specs.append(("Wall time (s)", ".2f", "Circuit loading, training, and test scoring.", view.wall_time_s))
    _cards(st, ((label, format(value, fmt), help_text) for label, fmt, help_text, value in specs))


def _render_confusion(st: Any, view: ResultView, key: str) -> None:
    labels, counts = figs.confusion_table(view.scored["targets"], view.scored["predictions"])
    rows = [{"True class": n, **dict(zip(labels, r.tolist(), strict=True))} for n, r in zip(labels, counts, strict=True)]
    _chart(st, figs.confusion_figure(labels, counts, _is_dark(st)), rows, key)


def _render_earliness(st: Any, view: ResultView, key: str) -> None:
    tau = view.scored["tau"]  # Already the full-sequence fraction, washout included.
    st.metric("Mean earliness", f"{float(np.mean(tau)):.1%}", help="Average share of a series read. Lower is earlier.")
    _chart(st, figs.earliness_figure(tau, _is_dark(st)), figs.earliness_table(tau), key)


def _render_s5_routing(st: Any, view: ResultView, key: str) -> None:
    diag = view.diagnostics
    _cards(st, ((label, f"{diag[k]:.4f}" if k in diag else "n/a", tip) for k, label, tip in figs.S5_CARDS))
    usage, names = diag.get("expert_usage_fractions"), diag.get("expert_names")
    if usage is not None and names is not None and len(usage) == len(names):
        rows = figs.region_weight_rows(names, usage)
        st.caption("Share of routing decisions given to each brain region, on the training series.")
        _chart(st, figs.region_weight_figure(rows, _is_dark(st), x_title="Share of routing decisions"), rows,
               f"{key}_usage")
    if controls := diag.get("controls"):
        rows = figs.s5_control_rows(diag.get("train_accuracy"), controls)
        st.dataframe(rows, hide_index=True, width="stretch", key=f"{key}_controls",
                     column_config={"Accuracy": st.column_config.NumberColumn(format="%.4f")})
        st.caption("Measured on the training series with cross-fitted experts, not on the test split.")
        if reason := diag.get("isolated_region_reason"):
            st.info(f"The isolated-region control was not run. {reason}")


def _render_region_weights(st: Any, view: ResultView, key: str) -> None:
    rows = figs.region_weight_rows(view.diagnostics["expert_names"], view.diagnostics["region_weights"])
    st.caption("S5 forecasting mixes its experts with fixed weights; it does not route step by step.")
    _chart(st, figs.region_weight_figure(rows, _is_dark(st)), rows, key)


def _render_trajectory(st: Any, key: str, data: dict[str, Any], context: np.ndarray | None) -> None:
    target, forecast = np.atleast_2d(data["targets"]), np.atleast_2d(data["predictions"])
    channels = range(target.shape[0])
    ch = st.selectbox("Channel", channels, format_func="Channel {}".format, key=f"{key}_ch") if len(channels) > 1 else 0
    tail = None if context is None else context[ch]
    _chart(st, figs.trajectory_figure(target[ch], forecast[ch], tail, _is_dark(st)),
           figs.trajectory_rows(target[ch], forecast[ch]), key)


def _render_stream(st: Any, view: ResultView, key: str) -> None:
    if reason := view.scored.get("stream_error"):
        st.error(f"The streaming forecast could not run: {reason}")
        return
    stream = view.scored["stream"]
    if "observation_rate" in stream:
        st.metric("Observation rate", f"{float(stream['observation_rate'][0]):.1%}",
                  help="Forecast decisions per stream step.")
    _render_trajectory(st, key, stream, None)


@dataclass(frozen=True)
class ResultSection:
    """One block of the result page: shown when applies(view) is true."""

    title: str
    applies: Callable[[ResultView], bool]
    render: Callable[[Any, ResultView, str], None]


SECTIONS: tuple[ResultSection, ...] = (
    ResultSection("Metrics", lambda v: True, _render_metrics),
    ResultSection("Confusion matrix", lambda v: v.task_type == "classification", _render_confusion),
    ResultSection("Published leaderboard", lambda v: v.task_type == "classification" and v.reference is not None,
                  sota_view.render_classification),
    ResultSection("Baselines and published results", lambda v: v.task_type == "forecasting" and v.reference is not None,
                  sota_view.render_forecasting),
    ResultSection("Early stopping", lambda v: v.scored.get("tau") is not None, _render_earliness),
    ResultSection("Region routing", lambda v: v.task_type == "classification" and v.strategy == "s5_routing",
                  _render_s5_routing),
    ResultSection("Region mixture weights", lambda v: "region_weights" in v.diagnostics, _render_region_weights),
    ResultSection("Forecast", lambda v: v.task_type == "forecasting",
                  lambda st, v, key: _render_trajectory(st, key, v.scored, v.train_tail)),
    ResultSection("Streaming forecast", lambda v: bool(v.scored.get("stream") or v.scored.get("stream_error")),
                  _render_stream),
)


def _render_view(st: Any, view: ResultView, key: str) -> None:
    for idx, section in enumerate(SECTIONS):
        if section.applies(view):
            st.subheader(section.title)
            section.render(st, view, f"{key}_{idx}")


def _render_dual(st: Any, record: RunRecord) -> None:
    res = record.result
    _cards(st, figs.dual_cards(res))
    rows = figs.dual_rows(res.pytorch_metrics, res.tensorflow_metrics)
    st.dataframe(rows, hide_index=True, width="stretch", key="tab_experiment_dual_table")
    st.caption("The comparison returns summary metrics only. Run a single backend for plots and a checkpoint.")
    places = {"tensorboard": res.tensorboard_dir, "mlflow": res.mlflow_tracking_uri}
    tracked = [f"- {name}: `{places[name]}`" for name in record.params.get("tracking", ()) if name in places]
    st.markdown("Both runs were tracked in:\n" + "\n".join(tracked) if tracked else "Tracking was off for both runs.")


# ---------------------------------------------------------------- actions
def _run_single(bundle: LoadedDatasetBundle, pending: RunRecord, progress: figs.ProgressLog) -> RunRecord:
    out = runner.fit_and_evaluate(
        bundle, pending.params, observers=(UIProgressObserver(on_event=progress.handle),), with_checkpoint=True)
    scored = {k: getattr(out, k) for k in ("metrics", "predictions", "targets", "tau", "stream", "stream_error")}
    view = make_view(bundle, str(out.params.get("strategy", "static_ridge")), scored, out.diagnostics, out.wall_time_s)
    return replace(pending, result=view, checkpoint=out.checkpoint_bytes)


def _run_both(bundle: LoadedDatasetBundle, pending: RunRecord, progress: figs.ProgressLog) -> RunRecord:
    progress.publish("Running PyTorch, then TensorFlow. The comparison does not report training steps.")
    shared = {k: v for k, v in pending.params.items() if k != "backend"}
    circuit = runner.resolve_circuit(bundle.task_type, shared)  # Loaded first so PyTorch is not charged for it.
    return replace(pending, result=runner.compare_backends(bundle, pending.params, circuit=circuit))


def _evaluate_upload(bundle: LoadedDatasetBundle, pending: RunRecord, blob: bytes) -> RunRecord:
    est = runner.load_checkpoint(blob, pending.backend)
    notes = checkpoint_notes(est, bundle)
    view = make_view(bundle, est.config_.strategy.name, runner.evaluate_fitted(est, bundle), est.diagnostics_)
    return replace(pending, result=view, notes=notes, params=est.get_params(deep=False))


def _perform(st: Any, slot: str, pending: RunRecord, action: Callable[[], RunRecord],
             log: Callable[[], tuple[str, ...]] = tuple) -> bool:
    """Replace the slot's old record before starting, so a failure can never show an older result."""
    st.session_state[slot] = replace(pending, error="It was interrupted before it finished.")
    try:
        record = action()
    except Exception as exc:  # noqa: BLE001 - UI boundary: every backend failure is shown.
        _LOG.exception("Experiment tab action failed")
        record = replace(pending, error=f"{type(exc).__name__}: {exc}")
    st.session_state[slot] = replace(record, log=log())
    return record.error is None


def _run(st: Any, bundle: LoadedDatasetBundle, selection: SidebarSelection) -> None:
    pending = RunRecord(bundle.name, figs.bundle_fingerprint(bundle), selection.backend, dict(selection.estimator_params))
    with st.status("Running the experiment", expanded=True) as status:
        progress = figs.ProgressLog(st.empty().text)
        progress.publish("Loading the connectome circuit")
        action = _run_both if selection.backend == "both" else _run_single
        ok = _perform(st, _RUN_KEY, pending, lambda: action(bundle, pending, progress), progress.lines)
        status.update(label="Run finished" if ok else "Run failed", state="complete" if ok else "error", expanded=False)


def _render_record(st: Any, record: RunRecord, key: str, stale: str | None) -> None:
    st.caption(f"Dataset: {record.dataset_name} | Strategy: {record.params.get('strategy', 'n/a')} | "
               f"Backend: {_BACKEND_LABELS[record.backend]} | Seed: {record.params.get('seed', 'n/a')}")
    for warning in filter(None, (stale, *record.notes)):
        st.warning(warning)
    if record.error:
        st.error(f"This run has no result. {record.error}")
    elif record.backend == "both":
        _render_dual(st, record)
    else:
        _render_view(st, record.result, key)
    if record.checkpoint:
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{record.dataset_name}_{record.result.strategy}_{record.backend}")
        st.download_button("Download .biocrrl checkpoint", record.checkpoint, f"{stem}.biocrrl", "application/zip",
                           key=f"{key}_download", on_click="ignore")
    with st.expander("Settings and log"):
        st.json({k: list(v) if isinstance(v, tuple) else v for k, v in record.params.items()}, expanded=False)
        st.text("\n".join(record.log) or "No training events were reported.")


def _render_upload(st: Any, bundle: LoadedDatasetBundle) -> None:
    with st.expander("Evaluate a saved .biocrrl checkpoint", expanded=_UPLOAD_KEY in st.session_state):
        upload = st.file_uploader("Checkpoint file", type=["biocrrl"], key="tab_experiment_upload_file")
        backend = st.radio("Load onto", ["pytorch", "tensorflow"], format_func=_BACKEND_LABELS.get, horizontal=True,
                           key="tab_experiment_upload_backend")
        clicked = st.button("Evaluate on the loaded dataset", disabled=upload is None, key="tab_experiment_upload_run")
        if clicked and upload:
            pending = RunRecord(bundle.name, figs.bundle_fingerprint(bundle), backend, {})
            with st.spinner("Loading and scoring the checkpoint"):
                _perform(st, _UPLOAD_KEY, pending, lambda: _evaluate_upload(bundle, pending, upload.getvalue()))
        if record := st.session_state.get(_UPLOAD_KEY):
            old = record.fingerprint != figs.bundle_fingerprint(bundle)
            _render_record(st, record, "tab_experiment_upload", "Scored on an earlier dataset." if old else None)


def render_experiment_tab(st: Any, bundle: LoadedDatasetBundle | None, selection: SidebarSelection) -> None:
    """Render Tab 1: dataset header, run, result, and checkpoint reload."""
    if bundle is None:
        st.info("Load a dataset in the sidebar to run an experiment.")
        return
    _cards(st, ((label, value, None) for label, value in figs.dataset_summary(bundle, selection.estimator_params)))
    if bundle.task_type != selection.task_type:
        st.error(f"The loaded dataset is for {bundle.task_type}, but the sidebar is set to {selection.task_type}.")
    elif selection.run_clicked:
        _run(st, bundle, selection)
    record = st.session_state.get(_RUN_KEY)
    if record is None:
        st.info("Set the parameters in the sidebar, then run the experiment.")
    else:
        stale = is_stale(record, bundle, selection)
        _render_record(st, record, "tab_experiment_run",
                       "This result is from earlier settings or an earlier dataset." if stale else None)
    _render_upload(st, bundle)
