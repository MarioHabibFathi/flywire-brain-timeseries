"""Where a result stands among published and classic baselines (v14.5 S2/S3). Pure functions, no UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from biocrrl.experiments import published_baselines as pub
from biocrrl.experiments.benchmark_data import LoadedDatasetBundle
from biocrrl.experiments.forecast_baselines import compute_classic_forecast_baselines
from biocrrl.experiments.scoring import HIGHER_IS_BETTER, forecast_target

TOP_N = 10
CLASSIC_LABELS = {"1-NN ED": "1-NN ED", "1-NN DTW_1": "1-NN DTW (w=100)", "1-NN DTW_w": "1-NN DTW (learned w)"}
# A classic UCR baseline and the published re-run of the same method: listed once when their scores agree.
CLASSIC_TWINS = {"1-NN DTW_1": "1NN-DTW"}
TWIN_TOLERANCE = 0.005
VARIANT_NOTES = {"_eq": "series padded to equal length", "_nmv": "missing values filled"}


@dataclass(frozen=True)
class BenchmarkReference:
    """Published and classic scores for one dataset, frozen next to a result.

    published: {method: score} with `labels` {method: (display name, family)}; classic: {label: metrics}.
    """

    metric: str
    published: dict[str, float] = field(default_factory=dict)
    labels: dict[str, tuple[str, str]] = field(default_factory=dict)
    classic: dict[str, dict[str, float]] = field(default_factory=dict)
    note: str | None = None


@dataclass(frozen=True)
class Standing:
    rank: int  # Standard competition rank among the published methods: 1 + number that scored better.
    n_published: int
    gap_to_first: float  # This model minus the best published score.
    gap_to_cutoff: float  # This model minus the TOP_N-th score (the last one when fewer were published).


def _better(a: float, b: float, metric: str) -> bool:
    return a > b if HIGHER_IS_BETTER[metric] else a < b


def ranked(scores: dict[str, float], metric: str) -> list[tuple[str, float]]:
    """Methods best first; equal scores keep alphabetical order."""
    sign = -1.0 if HIGHER_IS_BETTER[metric] else 1.0
    return sorted(scores.items(), key=lambda kv: (sign * kv[1], kv[0]))


def standing(score: float, published: dict[str, float], metric: str, top_n: int = TOP_N) -> Standing | None:
    if not published:
        return None
    order = [s for _, s in ranked(published, metric)]
    rank = 1 + sum(_better(s, score, metric) for s in order)
    return Standing(rank, len(order), score - order[0], score - order[min(top_n, len(order)) - 1])


def leaderboard_rows(
    score: float, ref: BenchmarkReference, *, top_n: int | None = TOP_N, pinned: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """This model, the best `top_n` published methods (all when None) and any pinned extras, best first."""
    metric, pinned = ref.metric, pinned or {}
    place = standing(score, ref.published, metric)
    rows = [{"Rank": place.rank if place else None, "Method": "This model", "Family": "Bio-CR-RL", "Score": score,
             "This model minus method": None}]
    for i, (key, value) in enumerate(ranked(ref.published, metric)[:top_n], start=1):
        display, family = ref.labels.get(key, (key, ""))
        rows.append({"Rank": i, "Method": display, "Family": family, "Score": value,
                     "This model minus method": score - value})
    rows += [{"Rank": None, "Method": f"{label} (classic)", "Family": "Classic baseline", "Score": value,
              "This model minus method": score - value} for label, value in pinned.items()]
    sign = -1.0 if HIGHER_IS_BETTER[metric] else 1.0
    return sorted(rows, key=lambda r: (sign * r["Score"], r["Method"] != "This model"))


def classic_classification(ref: BenchmarkReference, official: dict[str, float]) -> dict[str, float]:
    """Classic UCR baselines to pin, without a twin whose published re-run has the same score."""
    out = {}
    for key, value in official.items():
        twin = ref.published.get(CLASSIC_TWINS.get(key, ""))
        if twin is not None and abs(twin - value) <= TWIN_TOLERANCE:
            continue
        out[CLASSIC_LABELS.get(key, key)] = value
    return out


def classic_forecast_rows(model: dict[str, float], ref: BenchmarkReference) -> list[dict[str, Any]]:
    """This model and every classic baseline with all their metrics, best first on the reference metric."""
    metric = ref.metric
    rows = [{"Method": "This model", **model, "This model minus method": None}]
    rows += [{"Method": label, **m, "This model minus method": model[metric] - m[metric]}
             for label, m in ref.classic.items() if metric in m]
    sign = -1.0 if HIGHER_IS_BETTER[metric] else 1.0
    return sorted(rows, key=lambda r: (sign * r[metric], r["Method"] != "This model"))


def _published_classification(bundle: LoadedDatasetBundle) -> tuple[dict[str, float], str | None]:
    if not bundle.metadata.get("official_split"):
        return {}, None
    for suffix in ("", *VARIANT_NOTES):
        found = pub.load_published_classification_sota(bundle.name + suffix)
        if found:
            note = None if not suffix else (
                f"Published results exist only for {bundle.name}{suffix} ({VARIANT_NOTES[suffix]}), "
                "so they are not exactly comparable with the files loaded here.")
            return found, note
    return {}, None


def build_reference(bundle: LoadedDatasetBundle, scored: dict[str, Any]) -> BenchmarkReference | None:
    """Everything the leaderboards need for this dataset and result, or None when there is nothing to compare."""
    if bundle.task_type == "classification":
        published, note = _published_classification(bundle)
        if not published and not bundle.official_baselines:
            return None
        labels = {k: pub.PUBLISHED_CLASSIFIERS.get(k, (k, "")) for k in published}
        return BenchmarkReference("accuracy", published, labels, note=note)
    metric = "mase" if "mase" in scored["metrics"] else "nrmse"
    target = np.atleast_2d(np.asarray(scored["targets"], dtype=np.float64))
    _, observed = forecast_target(bundle, target.shape[1])
    classic = compute_classic_forecast_baselines(bundle, target, observed)
    published, labels = {}, {}
    if (base := bundle.metadata.get("monash_dataset")) and bundle.metadata.get("official_horizon"):
        published, models = pub.load_published_monash_sota(base)
        labels = {k: (k, models.get(k, {}).get("family", "")) for k in published}
    return BenchmarkReference(metric, published, labels, classic)
