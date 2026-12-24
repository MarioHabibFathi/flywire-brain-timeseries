"""Pure sweep logic for the ablation tab: trial generation, the generic runner, and result summaries."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from biocrrl.app import runner
from biocrrl.app.contracts import LoadedDatasetBundle, RunOutcome, SidebarSelection
from biocrrl.connectome import SelectionParser, TaxonomyRegistry
from biocrrl.core.exceptions import SelectionValidationError
from biocrrl.eval.metrics import compute_canonical_auc_pareto
from biocrrl.experiments.batch_spec import grid_size, search_configs  # noqa: F401  (re-exported for the ablation tab)
from biocrrl.experiments.benchmark_data import validation_bundle  # noqa: F401  (re-exported for the ablation tab)
from biocrrl.experiments.scoring import HIGHER_IS_BETTER
from biocrrl.preprocessing import normalize_input_collection

TOPOLOGIES: dict[str, str] = {
    "none": "Real FlyWire", "er": "Erdős–Rényi", "ws": "Watts–Strogatz",
    "ms": "Maslov–Sneppen", "snowball": "Connected snowball",
}


@dataclass(frozen=True)
class ValueRange:
    """Permitted interval for one swept number; `open_low` excludes the lower bound."""

    low: float
    high: float = math.inf
    open_low: bool = True


RANGES: dict[str, ValueRange] = {
    "alpha": ValueRange(0.0, 1.0),
    "gamma_in": ValueRange(0.0),
    "rho_target": ValueRange(0.0),
    "lambda0": ValueRange(0.0),
    "c_wait": ValueRange(0.0, open_low=False),
    "prefix fraction": ValueRange(0.0, 1.0),
}


@dataclass(frozen=True)
class Trial:
    """One run; `skip_reason` gets (task type, merged parameters) and returns text when it must not run."""

    label: str
    overrides: dict[str, Any]
    bundle: LoadedDatasetBundle | None = None
    info: dict[str, Any] = field(default_factory=dict)
    skip_reason: Callable[[str, dict[str, Any]], str | None] | None = None


@dataclass(frozen=True)
class SweepPlan:
    """Trials to run, an optional follow-up derived from their rows, and facts the result view needs."""

    trials: list[Trial]
    followup: Callable[[list[dict[str, Any]]], list[Trial]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def parse_float_list(text: str, name: str) -> list[float]:
    """Parse comma-separated numbers, drop duplicates, and check them against RANGES[name]."""
    values: list[float] = []
    for token in (part.strip() for part in text.split(",")):
        if not token:
            continue
        try:
            value = float(token)
        except ValueError:
            raise ValueError(f"{name}: {token!r} is not a number.") from None
        limits = RANGES[name]
        too_low = value <= limits.low if limits.open_low else value < limits.low
        if not math.isfinite(value) or too_low or value > limits.high:
            sign = ">" if limits.open_low else ">="
            upper = f" and <= {limits.high:g}" if math.isfinite(limits.high) else ""
            raise ValueError(f"{name}: {token} is out of range (must be {sign} {limits.low:g}{upper}).")
        values.append(value)
    if not values:
        raise ValueError(f"{name}: enter at least one number.")
    return list(dict.fromkeys(values))


def check_selections(queries: Sequence[str]) -> None:
    """Raise SelectionValidationError for the first expression the connectome parser rejects."""
    parser = SelectionParser(TaxonomyRegistry())
    for query in queries:
        parser.parse(query)


def base_params(selection: SidebarSelection, track: bool) -> tuple[dict[str, Any], list[str]]:
    """Return (parameters the estimator accepts, names of the sidebar parameters left out)."""
    accepted = runner.accepted_params(selection.task_type)
    params = {k: v for k, v in selection.estimator_params.items() if k in accepted}
    params["strategy"] = selection.strategy
    params["backend"] = "pytorch" if selection.backend == "both" else selection.backend
    params["tracking"] = tuple(params.get("tracking", ())) if track else ()
    return params, sorted(set(selection.estimator_params) - accepted)


def _success_columns(outcome: RunOutcome) -> dict[str, Any]:
    row: dict[str, Any] = dict(outcome.metrics)
    if outcome.tau is not None:
        # predict_early already returns full-sequence earliness (washout + 1 + cursor) / length, so it must
        # not go through tau_to_full_earliness, which expects post-washout progress.
        row["mean_earliness"] = float(np.mean(outcome.tau))
    row["n_neurons"] = outcome.diagnostics.get("n_neurons")
    row["n_edges"] = outcome.diagnostics.get("n_edges")
    row["wall_time_s"] = outcome.wall_time_s
    if outcome.stream_error:
        row["stream_error"] = outcome.stream_error
    return row


def run_sweep(
    bundle: LoadedDatasetBundle,
    params: Mapping[str, Any],
    plan: SweepPlan,
    *,
    rows: list[dict[str, Any]] | None = None,
    on_progress: Callable[[int, int, str], None] = lambda done, total, label: None,
) -> list[dict[str, Any]]:
    """Run every trial, appending one tidy row each to `rows`; a failed trial becomes a row with its error."""
    rows = [] if rows is None else rows
    total = len(plan.trials) + (plan.followup is not None)

    def _run(trials: Sequence[Trial]) -> None:
        for trial in trials:
            on_progress(len(rows), total, trial.label)
            merged = {**params, **trial.overrides}
            row: dict[str, Any] = {
                "trial": trial.label, "dataset": bundle.name, "seed": merged.get("seed"),
                "strategy": merged.get("strategy"), "backend": merged.get("backend"),
                **trial.overrides, **trial.info,
            }
            try:
                reason = trial.skip_reason(bundle.task_type, merged) if trial.skip_reason else None
                if reason is None:
                    row.update(_success_columns(runner.fit_and_evaluate(trial.bundle or bundle, merged)))
                row.update({"skipped": reason, "error": None})
            except Exception as exc:  # noqa: BLE001 - reported in the row; the remaining trials still run
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)

    _run(plan.trials)
    if plan.followup is not None:
        _run(plan.followup(rows))
    on_progress(len(rows), len(rows), "finished")
    return rows


def _usable(row: Mapping[str, Any], *columns: str) -> bool:
    return row.get("error") is None and all(
        row.get(c) is not None and math.isfinite(row[c]) for c in columns
    )


def rank_rows(rows: Sequence[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    """Return the rows with a finite `metric`, best first (ties keep run order)."""
    sign = -1.0 if HIGHER_IS_BETTER[metric] else 1.0
    return sorted((r for r in rows if _usable(r, metric)), key=lambda r: sign * r[metric])


def snowball_skip_reason(task_type: Any, params: dict[str, Any]) -> str | None:
    """A snowball as large as the brain would be the brain itself, which is no surrogate; the engine refuses it."""
    try:
        null = runner.resolve_circuit(task_type, params)
    except SelectionValidationError as exc:
        return f"Not a surrogate: {exc}"
    real = runner.resolve_circuit(task_type, {**params, "null_model": "none", "null_index": 0})
    if np.array_equal(np.sort(null.root_ids), np.sort(real.root_ids)):
        return "Not a surrogate: the snowball contains exactly the neurons of the real circuit."
    return None


def topology_trials(n_null: int) -> list[Trial]:
    """Real circuit once, then `n_null` independently drawn graphs of each null model."""
    checks = {"snowball": snowball_skip_reason}
    return [Trial(TOPOLOGIES["none"], {"null_model": "none", "null_index": 0})] + [
        Trial(f"{TOPOLOGIES[kind]} #{i}", {"null_model": kind, "null_index": i}, skip_reason=checks.get(kind))
        for kind in list(TOPOLOGIES)[1:] for i in range(n_null)
    ]


def summarise_topologies(rows: Sequence[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    """Mean and, for more than one graph, sample SD of `metric` per topology, best first."""
    better = HIGHER_IS_BETTER[metric]
    real = next((r[metric] for r in rows if r["null_model"] == "none" and _usable(r, metric)), None)
    out: list[dict[str, Any]] = []
    for kind, label in TOPOLOGIES.items():
        group = [r for r in rows if r["null_model"] == kind]
        vals = np.asarray([r[metric] for r in group if _usable(r, metric)], dtype=np.float64)
        entry: dict[str, Any] = {
            "topology": label, "null_model": kind, "graphs": int(vals.size),
            "skipped": sum(bool(r.get("skipped")) for r in group), "failed": sum(r["error"] is not None for r in group),
            "mean": float(vals.mean()) if vals.size else None,
            "sd": float(vals.std(ddof=1)) if vals.size > 1 else None,
            "graphs as good as real": None,
        }
        if kind != "none" and real is not None and vals.size:
            entry["graphs as good as real"] = int(np.sum(vals >= real if better else vals <= real))
        out.append(entry)
    return sorted(out, key=lambda e: math.inf if e["mean"] is None else (-e["mean"] if better else e["mean"]))


def truncate_bundle(bundle: LoadedDatasetBundle, fraction: float) -> tuple[LoadedDatasetBundle, float]:
    """Keep the first ceil(fraction * T_i) steps of each series; also return the test split's mean earliness."""

    def _cut(X: Any) -> tuple[Any, float]:
        items = normalize_input_collection(X)
        keep = [max(1, math.ceil(fraction * a.shape[1] - 1e-9)) for a in items]
        cut = [a[:, :n] for a, n in zip(items, keep, strict=True)]
        earliness = float(np.mean([n / a.shape[1] for a, n in zip(items, keep, strict=True)]))
        return (np.stack(cut) if len(set(keep)) == 1 else cut), earliness

    x_train, _ = _cut(bundle.X_train)
    x_test, earliness = _cut(bundle.X_test)
    return replace(bundle, X_train=x_train, X_test=x_test), earliness


def pareto_plan(bundle: LoadedDatasetBundle, c_waits: Sequence[float], fractions: Sequence[float]) -> SweepPlan:
    """S1 at each waiting cost, plus static ridge trained and tested on truncated prefixes."""
    trials = [
        Trial(f"S1 c_wait={c:g}", {"strategy": "s1_active_rl", "c_wait": c}, info={"method": "s1"}) for c in c_waits
    ]
    for frac in fractions:
        cut, earliness = truncate_bundle(bundle, frac)
        info = {"method": "prefix", "prefix_fraction": frac, "mean_earliness": earliness}
        trials.append(Trial(f"Prefix {frac:.0%}", {"strategy": "static_ridge"}, cut, info))
    _, counts = np.unique(np.asarray(bundle.y_train), return_counts=True)
    return SweepPlan(trials, meta={"class_prior": float(counts.max() / counts.sum())})


def pareto_points(rows: Sequence[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    """Finished rows of one method ordered by earliness."""
    usable = [r for r in rows if r["method"] == method and _usable(r, "accuracy", "mean_earliness")]
    return sorted(usable, key=lambda r: r["mean_earliness"])


def pareto_auc(points: Sequence[dict[str, Any]], class_prior: float, rule: str = "trapezoid") -> float | None:
    """Area under the Pareto envelope, or None when no point finished (the bare prior is not a result)."""
    if not points:
        return None
    return compute_canonical_auc_pareto(
        [p["mean_earliness"] for p in points], [p["accuracy"] for p in points], class_prior, rule=rule
    )


def search_plan(val: LoadedDatasetBundle, configs: Sequence[dict[str, Any]], metric: str) -> SweepPlan:
    """Score every configuration on validation, then refit only the winner on all training data and test it."""
    trials = [Trial(f"config {i}", dict(c), val, {"split": "validation"}) for i, c in enumerate(configs, 1)]

    def _test_best(rows: list[dict[str, Any]]) -> list[Trial]:
        ranked = rank_rows(rows, metric)
        if not ranked:
            return []
        best = {k: ranked[0][k] for k in configs[0]}
        return [Trial(f"{ranked[0]['trial']} (selected)", best, None, {"split": "test"})]

    return SweepPlan(trials, _test_best, {"metric": metric, "n_validation": np.atleast_2d(val.y_test).shape[1]})
