"""Tab 4: topology ablation, S1 Pareto sweep, and hyperparameter search on the active dataset."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from biocrrl.app import batch_automation, sweeps
from biocrrl.app.contracts import LoadedDatasetBundle, SidebarSelection
from biocrrl.connectome import TaxonomyRegistry
from biocrrl.core.exceptions import SelectionValidationError

_KEY = "tab_ablation"
_RESULTS = f"{_KEY}_results"
_SEARCH_PARAMS = ("alpha", "gamma_in", "rho_target", "lambda0")
_MAX_RUNS = 2000
_COLORS = {
    "light": {"main": "#257de0", "second": "#f47230", "muted": "#8c8c8c"},
    "dark": {"main": "#338ced", "second": "#e76624", "muted": "#8c8c8c"},
}


@dataclass(frozen=True)
class Draft:
    """Validated controls: the number of runs, and a builder called only when the user starts."""

    n_runs: int
    build: Callable[[], sweeps.SweepPlan]


@dataclass(frozen=True)
class Workflow:
    """The two steps a workflow supplies; everything else lives in _render_workflow."""

    title: str
    task_types: frozenset[str]
    controls: Callable[[Any, LoadedDatasetBundle, dict[str, Any]], Draft]
    view: Callable[[Any, dict[str, Any]], None]


def _palette(st: Any) -> dict[str, str]:
    return _COLORS["dark" if st.context.theme.type == "dark" else "light"]


def _show_chart(st: Any, fig: Any, key: str, **layout: Any) -> None:
    fig.update_layout(height=380, margin={"l": 10, "r": 10, "t": 30, "b": 10}, **layout)
    st.plotly_chart(fig, width="stretch", key=f"{_KEY}_{key}")


def _metric_picker(st: Any, rows: list[dict[str, Any]], key: str) -> str | None:
    names = [m for m in sweeps.HIGHER_IS_BETTER if sweeps.rank_rows(rows, m)]
    if not names:
        st.error("No run produced a usable score. See the error column below.")
        return None
    return st.selectbox("Metric", names, format_func=_directed, key=f"{_KEY}_{key}_metric")


def _directed(metric: str) -> str:
    return f"{metric} ({'higher' if sweeps.HIGHER_IS_BETTER[metric] else 'lower'} is better)"


def _topology_controls(st: Any, bundle: LoadedDatasetBundle, params: dict[str, Any]) -> Draft:
    n_null = int(st.number_input("Graphs per null model", 1, 100, 1, key=f"{_KEY}_n_null"))
    sweeps.check_selections([str(params.get("selection", "ALL"))])
    st.caption("Replicates vary null_index and keep the seed, so only the graph changes, not the model's own randomness. "
               "Scores are on the test split.")
    trials = sweeps.topology_trials(n_null)
    return Draft(len(trials), lambda: sweeps.SweepPlan(trials))


def _topology_view(st: Any, result: dict[str, Any]) -> None:
    import plotly.graph_objects as go

    rows = result["rows"]
    metric = _metric_picker(st, rows, "topology")
    if metric is None:
        return
    summary = sweeps.summarise_topologies(rows, metric)
    shown = [s for s in summary if s["mean"] is not None]
    colors = _palette(st)
    fig = go.Figure(go.Bar(
        x=[s["topology"] for s in shown], y=[s["mean"] for s in shown], width=0.5,
        marker={"color": [colors["main" if s["null_model"] == "none" else "muted"] for s in shown], "cornerradius": 4},
        error_y={"type": "data", "array": [s["sd"] for s in shown], "visible": any(s["sd"] for s in shown)},
        text=[f"{s['mean']:.3g}" for s in shown], textposition="inside", insidetextanchor="start",
        hovertemplate="%{x}<br>" + metric + ": %{y:.4f}<extra></extra>",
    ))
    _show_chart(st, fig, "topology_chart", yaxis_title=_directed(metric))
    st.dataframe(summary, width="stretch", hide_index=True)
    if max(s["graphs"] for s in summary if s["null_model"] != "none") > 1:
        st.caption(
            "Bars are means; error bars are the sample SD across null graphs. The real circuit is a single run. "
            "This is descriptive: no significance test is applied."
        )
    else:
        st.caption(
            "At most one graph per null model finished, so there is no estimate of spread. Differences here say "
            "nothing about significance; raise the number of graphs per null model."
        )


def _pareto_controls(st: Any, bundle: LoadedDatasetBundle, params: dict[str, Any]) -> Draft:
    waits = st.text_input("c_wait values", "0.0, 0.02, 0.05, 0.1, 0.2, 0.4", key=f"{_KEY}_c_wait")
    fracs = st.text_input("Fixed-prefix baseline fractions", "0.25, 0.5, 0.75, 1.0", key=f"{_KEY}_prefixes")
    st.caption("The strategy is forced to s1_active_rl. Baselines are static ridge trained and tested on prefixes.")
    sweeps.check_selections([str(params.get("selection", "ALL"))])
    c_waits = sweeps.parse_float_list(waits, "c_wait")
    fractions = sweeps.parse_float_list(fracs, "prefix fraction")
    return Draft(len(c_waits) + len(fractions), lambda: sweeps.pareto_plan(bundle, c_waits, fractions))


def _pareto_view(st: Any, result: dict[str, Any]) -> None:
    import plotly.graph_objects as go

    rows, prior, colors = result["rows"], result["meta"]["class_prior"], _palette(st)
    fig = go.Figure()
    series = (("s1", "S1 (one point per c_wait)", "main", "circle"),
              ("prefix", "Fixed-prefix static ridge", "second", "diamond"))
    for col, (method, name, color, symbol) in zip(st.columns(2), series, strict=True):
        points = sweeps.pareto_points(rows, method)
        auc, step_auc = (sweeps.pareto_auc(points, prior, rule) for rule in ("trapezoid", "step"))
        col.metric(f"AUC_Pareto (trapezoid): {name}", "no result" if auc is None else f"{auc:.4f}")
        col.caption(("" if step_auc is None else f"Step rule: {step_auc:.4f}. ") + f"From {len(points)} of {sum(r['method'] == method for r in rows)} runs.")
        fig.add_scatter(
            x=[p["mean_earliness"] for p in points], y=[p["accuracy"] for p in points], name=name,
            mode="markers" if method == "s1" else "lines+markers", line={"color": colors[color], "width": 2},
            marker={"color": colors[color], "size": 10, "symbol": symbol}, text=[p["trial"] for p in points],
            hovertemplate="%{text}<br>earliness %{x:.3f}<br>accuracy %{y:.3f}<extra></extra>",
        )
    fig.add_hline(y=prior, line={"color": colors["muted"], "dash": "dot", "width": 1},
                  annotation_text="majority-class share (training)", annotation_position="bottom right")
    _show_chart(st, fig, "pareto_chart", legend={"orientation": "h", "y": 1.12},
                xaxis={"title": "Mean fraction of the full series observed (lower is earlier)", "range": [0, 1.03]},
                yaxis={"title": "Test accuracy", "range": [0, 1.05]})
    st.caption(
        "Both areas start at the training majority-class share. The trapezoid joins the points with straight lines; the "
        "step rule holds each best-so-far accuracy until the next point. They depend on how many points were swept, so "
        "compare only the same rule on the same lists. All points are scored on the test split."
    )
    st.caption(
        "S1 normalises with statistics of the steps it has already read, and each prefix baseline with those of its "
        "prefix, so neither uses later values."
    )


def _search_controls(st: Any, bundle: LoadedDatasetBundle, params: dict[str, Any]) -> Draft:
    current = str(params.get("selection", "ALL"))
    default = [current] if current.strip() else []
    options = list(dict.fromkeys([*default, *TaxonomyRegistry().super_regions, "ALL"]))
    space: dict[str, list[Any]] = {"selection": st.multiselect(
        "Selections (type to add an expression such as CX+MB)", options, default=default,
        accept_new_options=True, key=f"{_KEY}_selections",
    )}
    defaults = {"alpha": 0.2, "gamma_in": 0.1, "rho_target": 1.0, "lambda0": 1e-4}
    texts = {
        name: col.text_input(name, f"{params.get(name, defaults[name]):g}", key=f"{_KEY}_{name}")
        for name, col in zip(_SEARCH_PARAMS, st.columns(len(_SEARCH_PARAMS)), strict=True)
    }
    mode = st.radio("Search", ["Grid", "Random"], horizontal=True, key=f"{_KEY}_mode")
    n_random = None
    if mode == "Random":
        n_random = int(st.number_input("Random trials", 1, _MAX_RUNS, 10, key=f"{_KEY}_n_random"))
    seed, horizon, fraction = int(params.get("seed", 42)), int(params.get("horizon", 24)), 0.25
    if bundle.task_type == "classification":
        metrics = ["accuracy", "balanced_accuracy", "macro_f1"]
        fraction = st.slider("Validation share of the training data", 0.1, 0.5, 0.25, 0.05, key=f"{_KEY}_val_share")
        held = "a stratified part of the training data"
    else:
        metrics = ["nrmse", "smape"]
        held = f"the last {horizon} steps of the training series"
    metric = st.selectbox("Rank by", metrics, format_func=_directed, key=f"{_KEY}_rank_{bundle.task_type}")
    st.caption(
        f"Configurations are ranked on {held}, never on the test split. Only the best one is then refitted on all "
        "training data and scored on the test split."
    )
    if not space["selection"]:
        raise ValueError("Choose at least one selection.")
    sweeps.check_selections(space["selection"])
    space.update({name: sweeps.parse_float_list(text, name) for name, text in texts.items()})
    total = sweeps.grid_size(space)
    n_configs = total if n_random is None else min(n_random, total)
    if n_configs > _MAX_RUNS:
        raise ValueError(f"The grid has {total} configurations (limit {_MAX_RUNS}). Shorten it or use random search.")
    if n_random is not None and n_random > total:
        st.info(f"The grid has only {total} distinct configurations, so all of them will run.")
    val = sweeps.validation_bundle(bundle, fraction, horizon, seed)
    return Draft(n_configs + 1, lambda: sweeps.search_plan(val, sweeps.search_configs(space, n_random, seed), metric))


def _search_view(st: Any, result: dict[str, Any]) -> None:
    import plotly.graph_objects as go

    metric, n_val = result["meta"]["metric"], result["meta"]["n_validation"]
    board = sweeps.rank_rows([r for r in result["rows"] if r["split"] == "validation"], metric)
    tested = next((r for r in result["rows"] if r["split"] == "test"), None)
    if not board:
        st.error("No configuration produced a usable validation score. See the error column below.")
        return
    left, right = st.columns(2)
    left.metric(f"Best validation {metric} (used for selection)", f"{board[0][metric]:.4f}")
    if tested is None or tested["error"]:
        right.error(f"No test score: {tested['error'] if tested else 'the search did not reach the test run.'}")
    else:
        right.metric(f"Test {metric} of the selected configuration", f"{tested[metric]:.4f}")
    st.markdown(f"**Validation leaderboard**, sorted by {_directed(metric)}")
    st.dataframe([{"rank": i, **r} for i, r in enumerate(board, 1)], width="stretch", hide_index=True)
    top = board[:20]
    fig = go.Figure(go.Bar(
        x=[r[metric] for r in top], y=[r["trial"] for r in top], orientation="h",
        marker={"color": _palette(st)["main"], "cornerradius": 4},
        customdata=[[", ".join(f"{k}={r[k]}" for k in ("selection", *_SEARCH_PARAMS))] for r in top],
        hovertemplate="%{y}: %{x:.4f}<br>%{customdata[0]}<extra></extra>",
    ))
    _show_chart(st, fig, "search_chart", xaxis_title=f"Validation {_directed(metric)}, best {len(top)} of {len(board)}",
                yaxis={"autorange": "reversed"}, bargap=0.4)
    st.caption(
        f"Validation holds {n_val} {'series' if result['task_type'] == 'classification' else 'steps'}; small "
        "differences between configurations may be noise. The best validation score is optimistic because it was "
        "selected; report the test score. Repeating the search after seeing the test score reintroduces the leak."
    )


_BOTH = frozenset({"classification", "forecasting"})
_BATCH = "batch"  # Workflow #4 (batch_automation): many datasets, so it does not fit the single-dataset Workflow.
WORKFLOWS: dict[str, Workflow] = {
    "topology": Workflow("Topology ablation: real FlyWire vs null graphs", _BOTH, _topology_controls, _topology_view),
    "pareto": Workflow("S1 early-stopping Pareto sweep", frozenset({"classification"}), _pareto_controls, _pareto_view),
    "search": Workflow("Hyperparameter grid / random search", _BOTH, _search_controls, _search_view),
}


def _execute(st: Any, name: str, bundle: LoadedDatasetBundle, params: dict[str, Any], draft: Draft) -> None:
    """Run the plan; the result is stored first so finished rows survive an interrupted sweep."""
    plan = draft.build()
    result: dict[str, Any] = {
        "dataset": bundle.name, "task_type": bundle.task_type, "params": params,
        "meta": plan.meta, "rows": [], "planned": draft.n_runs, "complete": False,
    }
    st.session_state.setdefault(_RESULTS, {})[name] = result
    bar = st.progress(0.0, text="Starting")
    sweeps.run_sweep(
        bundle, params, plan, rows=result["rows"],
        on_progress=lambda done, total, label: bar.progress(done / max(1, total), text=f"{done}/{total}: {label}"),
    )
    result["complete"] = True


def _render_result(st: Any, name: str, bundle: LoadedDatasetBundle, params: dict[str, Any]) -> None:
    import pandas as pd

    result = st.session_state.get(_RESULTS, {}).get(name)
    if result is None:
        return
    rows = result["rows"]
    st.markdown(f"#### Results on {result['dataset']} (seed {result['params'].get('seed', 'default')})")
    if (result["dataset"], result["params"]) != (bundle.name, params):
        st.info("These results come from a different dataset or different settings than the sidebar shows now.")
    if not result["complete"]:
        st.warning(f"The sweep was interrupted: {len(rows)} of {result['planned']} runs finished.")
    if not rows:
        return
    failed = sum(r["error"] is not None for r in rows)
    if failed:
        st.warning(f"{failed} of {len(rows)} runs failed; the reasons are in the error column.")
    for reason in dict.fromkeys(r["skipped"] for r in rows if r.get("skipped")):
        st.warning(f"Skipped {sum(r.get('skipped') == reason for r in rows)} runs. {reason}")
    WORKFLOWS[name].view(st, result)
    frame = pd.DataFrame(rows)
    with st.expander("All runs and settings", expanded=bool(failed)):
        st.dataframe(frame, width="stretch", hide_index=True)
        st.json({k: str(v) for k, v in result["params"].items()}, expanded=False)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", result["dataset"]).strip("_")
    st.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8-sig"), f"{name}_{slug}.csv",
                       "text/csv", key=f"{_KEY}_{name}_csv")


def render_ablation_tab(st: Any, bundle: LoadedDatasetBundle | None, selection: SidebarSelection) -> None:
    """Render the selected workflow: controls, run count, run button, then its stored result."""
    st.subheader("Comparative ablation and hyperparameter search")
    titles = {**{k: w.title for k, w in WORKFLOWS.items()}, _BATCH: batch_automation.TITLE}
    name = st.radio("Workflow", list(titles), format_func=titles.get, key=f"{_KEY}_workflow")
    if name == _BATCH:  # Works on datasets of its own, so it needs no dataset in the sidebar.
        batch_automation.render_batch_automation(st, bundle, selection)
        return
    if bundle is None:
        st.info("Load a dataset in the sidebar to run an ablation or a search.")
        return
    if bundle.task_type != selection.task_type:
        st.error(f"The dataset is for {bundle.task_type}, but the sidebar task is {selection.task_type}.")
        return
    flow = WORKFLOWS[name]
    if bundle.task_type not in flow.task_types:
        st.info(f"This workflow is available only for {', '.join(sorted(flow.task_types))}.")
        return
    track = st.checkbox("Log every run to the trackers enabled in the sidebar", False, key=f"{_KEY}_track")
    params, dropped = sweeps.base_params(selection, track)
    if track and not params["tracking"]:
        st.warning("No tracker is enabled in the sidebar, so nothing will be logged.")
    if dropped:
        st.caption(f"Sidebar settings the {bundle.task_type} estimator does not take: {', '.join(dropped)}.")
    if selection.backend == "both":
        st.caption("Sweeps use one backend; PyTorch is used here.")
    try:
        draft = flow.controls(st, bundle, params)
        st.markdown(f"**{draft.n_runs} runs** will be started. The sweep runs in the foreground: keep this page open "
                    "and leave the controls alone until it ends. Any change stops it; finished runs are kept.")
        if st.button(f"Start {draft.n_runs} runs", type="primary", key=f"{_KEY}_{name}_run"):
            _execute(st, name, bundle, params, draft)
    except (ValueError, SelectionValidationError) as exc:
        st.error(str(exc))
    _render_result(st, name, bundle, params)
