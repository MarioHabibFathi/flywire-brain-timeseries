"""Tab 4 workflow: batches over several datasets, configurations and seeds that resume after a stop (v14.5 M1)."""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

from biocrrl.app import dataset_controls as dc
from biocrrl.app import dataset_sources as src
from biocrrl.app import sweeps
from biocrrl.app.contracts import LoadedDatasetBundle, SidebarSelection
from biocrrl.app.param_specs import PARAM_SPECS, ParamSpec
from biocrrl.app.sidebar_config import CORE_SPECS
from biocrrl.connectome import TaxonomyRegistry
from biocrrl.core.exceptions import SelectionValidationError
from biocrrl.data import downloads
from biocrrl.experiments import batch_report, batch_spec, scoring
from biocrrl.experiments import dataset_loaders as dl
from biocrrl.experiments.batch_runner import BatchRunner, TrialStore
from biocrrl.experiments.batch_spec import MODES, SPEC_FILE, BatchSpec, DatasetRef, parse_values
from biocrrl.experiments.benchmark_data import DATA_DIR, save_bundle

TITLE = "Multi-dataset & hyperparameter batch automation"
_KEY = "batch"
_MAX_RUNS = 5000
_METRICS = {"classification": ("accuracy", "balanced_accuracy", "macro_f1"), "forecasting": ("nrmse", "smape", "mase")}
# Settings that describe the machine or the run, not the model, are never swept.
_FIXED = {"seed", "tracking", "task_type", "experiment_name", "run_name", "device", "vram_gb", "ram_gb",
          "enable_fallbacks", "tensorboard_dir", "mlflow_tracking_uri", "mlflow_artifact_location"}
_FROM_DATASET = ("horizon", "protocol")  # Forecasting: each dataset's own value unless the grid sets one.


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def cli_command(spec: BatchSpec) -> str:
    return (r".\.venv\Scripts\python.exe -m biocrrl.experiments.batch_cli "
            f'--spec "{batch_spec.portable_path(spec.folder / SPEC_FILE)}"')


def _scan(st: Any, root: Any, suffix: str) -> set[str]:
    return set(st.cache_data(ttl=60, show_spinner=False)(src.scan_archive)(str(root), suffix))


def _classification_refs(st: Any) -> list[DatasetRef]:
    local_ucr = {*_scan(st, dl.UCR_ROOTS[0], ".tsv"), *_scan(st, DATA_DIR / "ucr", ".tsv"),
                 *_scan(st, src.AEON_CACHE, ".ts"), *_scan(st, src.AEON_CACHE, ".tsv")}
    ucr = st.multiselect("UCR datasets", sorted({*src.ucr_reference()[0], *local_ucr}, key=str.lower),
                         key=f"{_KEY}_ucr", format_func=lambda n: dc.availability(n, local_ucr))
    local_uea = {*_scan(st, DATA_DIR / "uea", ".ts"), *_scan(st, src.AEON_CACHE, ".ts")}
    uea = st.multiselect("UEA datasets", downloads.uea_dataset_names(), key=f"{_KEY}_uea",
                         format_func=lambda n: dc.availability(n, local_uea))
    return [DatasetRef("ucr", n) for n in ucr] + [DatasetRef("uea", n) for n in uea]


def _forecasting_refs(st: Any) -> list[DatasetRef]:
    refs: list[DatasetRef] = []
    if systems := st.multiselect("Chaotic systems", list(dl.CHAOS_SYSTEMS), key=f"{_KEY}_chaos"):
        cols = st.columns(3)
        sizes = {name: int(col.number_input(label, low, high, value, key=f"{_KEY}_chaos_{name}"))
                 for col, (name, label, low, high, value) in zip(cols, (
                     ("n_train", "Train length", 200, 5000, 1000), ("n_test", "Test length", 24, 2000, 200),
                     ("horizon", "Horizon H", 1, 200, 24)), strict=True)}
        for system in systems:
            variants: list[dict[str, Any]] = [{}]
            if system.startswith("Mackey-Glass"):
                taus = parse_values(st.text_input(f"{system}: delay tau values (e.g. 17, 23, 30)", "17",
                                                  key=f"{_KEY}_tau_{system}"), low=5, high=100)
                variants = [{"tau_stationary": float(t)} for t in taus]
            refs += [DatasetRef("chaos", system, {**sizes, **v}) for v in variants]
    local = {p.stem for p in src.MONASH_DIR.glob("*.tsf")}
    names = sorted({*local, *downloads.monash_catalogue()}, key=str.lower)
    if monash := st.multiselect("Monash datasets", names, key=f"{_KEY}_monash",
                                format_func=lambda n: dc.availability(n, local)):
        first_k = int(st.number_input("Series per Monash dataset (the first K)", 1, 10_000, 1, key=f"{_KEY}_k"))
        refs += [DatasetRef("monash", n, {"first_k": first_k}) for n in monash]
    return refs


def _sweepable(task: str) -> dict[str, ParamSpec]:
    accepted = scoring.accepted_params(task)
    return {s.name: s for s in (*CORE_SPECS, *PARAM_SPECS)
            if s.name in accepted and s.name not in _FIXED and s.kind not in ("flags", "text")}


def _values(st: Any, spec: ParamSpec, current: Any) -> list[Any]:
    key = f"{_KEY}_values_{spec.name}"
    if spec.kind in ("select", "select_slider", "checkbox"):
        options = [True, False] if spec.kind == "checkbox" else [o for o in spec.options if o != "both"]
        values = st.multiselect(spec.label, options, default=[current] if current in options else options[:1],
                                format_func=lambda o: spec.labels.get(o, str(o)), key=key)
    else:
        integer = isinstance(spec.step, int)
        values = parse_values(st.text_input(f"{spec.label}: values or start:stop:step",
                                            "" if current is None else f"{current:g}", key=key),
                              integer=integer, low=spec.low, high=spec.high)
    if not values:
        raise ValueError(f"Choose at least one value for {spec.label}.")
    return values


def _space(st: Any, task: str, params: dict[str, Any]) -> dict[str, list[Any]]:
    specs = _sweepable(task)
    names = st.multiselect("Parameters to vary", ["selection", *sorted(specs)], key=f"{_KEY}_params_{task}",
                           format_func=lambda n: "Selection" if n == "selection" else f"{specs[n].label} ({n})")
    space: dict[str, list[Any]] = {}
    for name in names:
        if name == "selection":
            current = [str(params.get("selection", "ALL"))]
            options = list(dict.fromkeys([*current, *TaxonomyRegistry().super_regions, "ALL"]))
            space[name] = st.multiselect("Selections (type to add an expression such as CX+MB)", options,
                                         default=current, accept_new_options=True, key=f"{_KEY}_values_selection")
            sweeps.check_selections(space[name])
        else:
            space[name] = _values(st, specs[name], params.get(name))
    return space


def _active_ref(st: Any, bundle: LoadedDatasetBundle | None, task: str, batch: str) -> DatasetRef | None:
    """The sidebar dataset, copied into the batch folder when the batch is saved so the CLI can load it too."""
    if bundle is None or bundle.task_type != task:
        return None
    if not st.checkbox(f"Include the dataset loaded in the sidebar ({bundle.name})", key=f"{_KEY}_active"):
        return None
    slug = re.sub(r"[^A-Za-z0-9]+", "_", bundle.name).strip("_") or "dataset"
    path = batch_spec.BATCH_ROOT / batch / "datasets" / f"{slug}.npz"
    return DatasetRef("file", f"{bundle.name} (sidebar)", {"path": batch_spec.portable_path(path)})


def _save(spec: BatchSpec, bundle: LoadedDatasetBundle | None) -> None:
    """Write the specification, and the sidebar dataset when the batch uses it, into the batch folder."""
    for ref in spec.datasets:
        if ref.kind == "file":
            assert bundle is not None
            save_bundle(bundle, batch_spec.workspace_path(ref.params["path"]))
    spec.save()


def _build(st: Any, bundle: LoadedDatasetBundle | None, selection: SidebarSelection) -> BatchSpec:
    task = selection.task_type
    name = st.text_input("Batch name (folder under artifacts/batch_runs)", f"batch_{dt.date.today():%Y%m%d}",
                         key=f"{_KEY}_name").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("Batch names contain only letters, digits, '.', '-' and '_'.")
    st.markdown("**Datasets**")
    refs = _classification_refs(st) if task == "classification" else _forecasting_refs(st)
    if active := _active_ref(st, bundle, task, name):
        refs.append(active)
    if not refs:
        raise ValueError("Choose at least one dataset.")
    params, _ = sweeps.base_params(selection, track=False)
    st.markdown("**Configurations**")
    space = _space(st, task, params)
    seeds = [int(s) for s in parse_values(st.text_input("Seeds (e.g. 42, 43, 44 or 42:46:1)", "42",
                                                        key=f"{_KEY}_seeds"), integer=True, low=0)]
    left, right = st.columns(2)
    n_random = None
    if left.radio("Sampling", ["Grid (all combinations)", "Random search"], key=f"{_KEY}_sampling") != "Grid (all combinations)":
        n_random = int(left.number_input("Configurations to sample", 1, _MAX_RUNS, 10, key=f"{_KEY}_n_random"))
    mode = right.radio("Execution mode", list(MODES), format_func=MODES.get, key=f"{_KEY}_mode")
    fraction = 0.25
    if mode == "tune_then_test" and task == "classification":
        fraction = right.slider("Validation share of TRAIN", 0.1, 0.5, 0.25, 0.05, key=f"{_KEY}_val")
    metric = st.selectbox("Metric for summaries and tuning", _METRICS[task], key=f"{_KEY}_metric_{task}")
    fixed = {k: v for k, v in params.items() if k not in space and k != "seed" and
             not (task == "forecasting" and k in _FROM_DATASET)}
    return BatchSpec(name, task, tuple(refs), space, tuple(seeds), fixed, mode, n_random, 0, fraction, metric)


def _render_results(st: Any, spec: BatchSpec) -> None:
    import pandas as pd

    records = TrialStore(spec.folder).records(spec.fingerprint())
    if not records:
        return
    st.markdown(f"#### Results of '{spec.name}' ({len(records)} stored trials)")
    if failed := [r for r in records if r.get("error")]:
        st.warning(f"{len(failed)} trials or datasets failed; see the error column.")
    rows = batch_report.per_dataset(records, spec.metric)
    if rows:
        st.markdown(f"**Across datasets** ({'higher' if scoring.HIGHER_IS_BETTER[spec.metric] else 'lower'} "
                    f"{spec.metric} is better; ranks are computed within each dataset)")
        st.dataframe(batch_report.across_datasets(rows, spec.metric), hide_index=True, width="stretch")
        st.markdown("**Per dataset** (test split, mean and sample SD over seeds)")
        st.dataframe(rows, hide_index=True, width="stretch")
    frame = pd.DataFrame(batch_report.tidy_rows(records))
    with st.expander("All trials", expanded=not rows):
        st.dataframe(frame, hide_index=True, width="stretch")
    st.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8-sig"), f"{spec.name}.csv", "text/csv",
                       key=f"{_KEY}_csv")


def render_batch_automation(st: Any, bundle: LoadedDatasetBundle | None, selection: SidebarSelection) -> None:
    st.caption("Every finished trial is written to disk at once. Starting the same batch again skips finished "
               "trials, so an interrupted batch resumes where it stopped. Sidebar settings that are not varied below "
               "are fixed for every run" + (", except the horizon and protocol, which each dataset brings." if
                                           selection.task_type == "forecasting" else "."))
    try:
        spec = _build(st, bundle, selection)
    except (ValueError, SelectionValidationError) as exc:
        st.error(str(exc))
        return
    n_datasets = sum(int(r.params.get("first_k", 1)) for r in spec.datasets)
    runs = spec.planned_runs(n_datasets)
    st.markdown(f"**{runs} runs** over {_count(n_datasets, 'dataset')}, {_count(len(spec.configs()), 'configuration')} "
                f"and {_count(len(spec.seeds), 'seed')}.")
    if runs > _MAX_RUNS:
        st.error(f"That is more than {_MAX_RUNS} runs. Use fewer values, random search, or several batches.")
        return
    left, right = st.columns(2)
    if left.button("Save specification", key=f"{_KEY}_save"):
        _save(spec, bundle)
        st.success(f"Saved {spec.folder / SPEC_FILE}")
    if right.button(f"Start / Resume {runs} runs here", type="primary", key=f"{_KEY}_run"):
        _save(spec, bundle)
        bar = st.progress(0.0, text="Starting")
        BatchRunner(spec, TrialStore(spec.folder), on_progress=lambda done, total, label: bar.progress(
            min(1.0, done / max(1, total)), text=f"{done}/{total}: {label}")).run()
    st.markdown("To run it without the browser (for example overnight), save it and run in PowerShell:")
    st.code(cli_command(spec), language="powershell")
    _render_results(st, spec)

