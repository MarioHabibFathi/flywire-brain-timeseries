"""Shared data contracts, workspace paths, and chart theme for the workbench UI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

# The bundle, the paths, and the scoring constants are shared with headless batch runs.
from biocrrl.experiments.benchmark_data import (
    DATA_DIR,
    TMP_DIR,
    WORKSPACE_ROOT,
    LoadedDatasetBundle,
    TaskType,
)
from biocrrl.experiments.scoring import EARLY_EXIT_STRATEGIES

BackendChoice = Literal["pytorch", "tensorflow", "both"]

__all__ = [
    "DATA_DIR", "EARLY_EXIT_STRATEGIES", "TMP_DIR", "WORKSPACE_ROOT", "BackendChoice", "LoadedDatasetBundle",
    "RunOutcome", "SidebarSelection", "TaskType",
]


@dataclass(frozen=True)
class SidebarSelection:
    """Validated sidebar state. estimator_params feeds the estimator constructor directly."""

    task_type: TaskType
    strategy: str
    backend: BackendChoice
    estimator_params: dict[str, Any]
    run_clicked: bool = False


@dataclass(frozen=True)
class RunOutcome:
    """Result of one fit/evaluate cycle on one backend."""

    dataset_name: str
    task_type: TaskType
    params: dict[str, Any]
    metrics: dict[str, float]
    predictions: np.ndarray
    targets: np.ndarray
    wall_time_s: float
    diagnostics: dict[str, Any]
    tau: np.ndarray | None = None
    stream: dict[str, np.ndarray] | None = None
    stream_error: str | None = None
    checkpoint_bytes: bytes | None = None
