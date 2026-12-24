"""Summaries of batch results: per dataset (mean +- SD over seeds) and across datasets (v14.5 M1). Pure functions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import rankdata

from biocrrl.experiments.scoring import HIGHER_IS_BETTER


def tidy_rows(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One flat row per trial (metrics as columns) for tables and CSV export."""
    return [{"dataset": r["dataset"], "phase": r["phase"], "configuration": r["config_label"], "seed": r["seed"],
             **r.get("metrics", {}), "seconds": r.get("seconds"), "error": r.get("error")} for r in records]


def per_dataset(records: Sequence[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    """Test score per (dataset, configuration): mean, sample SD over seeds (None for one seed), run count."""
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in records:
        if r["phase"] == "test" and not r.get("error") and metric in r.get("metrics", {}):
            groups[(r["dataset"], r["config_label"])].append(float(r["metrics"][metric]))
    return [{"dataset": d, "configuration": c, "mean": float(np.mean(v)),
             "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "runs": len(v)}
            for (d, c), v in groups.items()]


def across_datasets(rows: Sequence[dict[str, Any]], metric: str, planned_per_config: int | None = None
                    ) -> list[dict[str, Any]]:
    """Per configuration: mean of its dataset means, mean rank among configurations on each dataset (ties share
    the average rank), datasets won (rank 1, ties included), and completed runs. Best mean rank first."""
    sign = -1.0 if HIGHER_IS_BETTER[metric] else 1.0
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
    ranks: dict[str, list[float]] = defaultdict(list)
    means: dict[str, list[float]] = defaultdict(list)
    runs: dict[str, int] = defaultdict(int)
    wins: dict[str, int] = defaultdict(int)
    for group in by_dataset.values():
        order = rankdata([sign * g["mean"] for g in group], method="average")
        for g, rank in zip(group, order, strict=True):
            ranks[g["configuration"]].append(float(rank))
            means[g["configuration"]].append(g["mean"])
            runs[g["configuration"]] += g["runs"]
            wins[g["configuration"]] += int(rank == order.min())
    out = [{"configuration": c, f"mean {metric}": float(np.mean(means[c])), "mean rank": float(np.mean(ranks[c])),
            "datasets won": wins[c], "datasets": len(ranks[c]),
            "completed": f"{runs[c]} / {planned_per_config}" if planned_per_config else str(runs[c])}
           for c in ranks]
    return sorted(out, key=lambda r: (r["mean rank"], sign * r[f"mean {metric}"]))
