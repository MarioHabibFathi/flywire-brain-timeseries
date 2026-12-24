"""Tier 3B evaluation metrics, RQ1 memory/PR evaluation, forgetting probe, and stats."""

from __future__ import annotations

from biocrrl.eval.forgetting import ForgettingProbeObserver
from biocrrl.eval.memory_pr import evaluate_rq1_memory_and_pr
from biocrrl.eval.metrics import (
    compute_canonical_auc_pareto,
    compute_classification_metrics,
    compute_earliness_harmonic_mean,
    compute_horizon_efficiency_ratio,
    compute_mase,
    compute_nrmse,
    compute_smape,
    compute_valid_prediction_time,
    tau_to_full_earliness,
)
from biocrrl.eval.stats import (
    holm_step_down,
    iman_davenport_nemenyi,
    one_sided_null_z_and_phipson_smyth,
    wilcoxon_holm_pairwise,
)

__all__ = [
    "ForgettingProbeObserver",
    "compute_canonical_auc_pareto",
    "compute_classification_metrics",
    "compute_earliness_harmonic_mean",
    "compute_horizon_efficiency_ratio",
    "compute_mase",
    "compute_nrmse",
    "compute_smape",
    "compute_valid_prediction_time",
    "evaluate_rq1_memory_and_pr",
    "holm_step_down",
    "iman_davenport_nemenyi",
    "one_sided_null_z_and_phipson_smyth",
    "tau_to_full_earliness",
    "wilcoxon_holm_pairwise",
]
