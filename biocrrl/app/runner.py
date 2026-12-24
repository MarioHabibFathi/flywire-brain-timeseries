"""Service layer: the only place where the UI builds, fits, scores, and reloads estimators."""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from biocrrl.app.contracts import TMP_DIR, LoadedDatasetBundle, RunOutcome, TaskType
from biocrrl.connectome.cache import get_default_cache
from biocrrl.core.config import BioCRRLConfig
from biocrrl.experiments import scoring
from biocrrl.experiments.dual_backend_runner import (
    DualBackendComparisonResult,
    run_dual_backend_comparison,
)
from biocrrl.experiments.scoring import (  # Re-exported: the UI tabs call them through this module.
    accepted_params,
    build_estimator,
    evaluate_fitted,
    forecast_target,
)

__all__ = [
    "accepted_params", "build_estimator", "compare_backends", "evaluate_fitted", "fit_and_evaluate",
    "load_checkpoint", "resolve_circuit",
]


def resolve_circuit(task_type: TaskType, params: dict[str, Any]) -> Any:
    """Return the cached ExtractedCircuit for a parameter set."""
    return get_default_cache().get_circuit(BioCRRLConfig.from_flat_params(task_type=task_type, **params))


@contextmanager
def _scratch_checkpoint() -> Iterator[Path]:
    folder = TMP_DIR / "dashboard_exports"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"model_{uuid.uuid4().hex}.biocrrl"
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def fit_and_evaluate(
    bundle: LoadedDatasetBundle,
    params: dict[str, Any],
    *,
    observers: Sequence[Any] = (),
    circuit: Any = None,
    with_checkpoint: bool = False,
) -> RunOutcome:
    """Fit one estimator on the bundle, score it on the test split, and return the outcome."""
    saved: list[bytes] = []

    def _save(est: Any) -> None:  # Before scoring: streaming evaluation updates the model with test data.
        with _scratch_checkpoint() as path:
            est.save(path)
            saved.append(path.read_bytes())

    est, scored, wall = scoring.fit_and_score(
        bundle, params, observers=observers, circuit=circuit, after_fit=_save if with_checkpoint else None)
    return RunOutcome(
        dataset_name=bundle.name,
        task_type=bundle.task_type,
        params=dict(params),
        wall_time_s=wall,
        diagnostics=dict(est.diagnostics_),
        checkpoint_bytes=saved[0] if saved else None,
        **scored,
    )


def compare_backends(
    bundle: LoadedDatasetBundle, params: dict[str, Any], *, circuit: Any = None
) -> DualBackendComparisonResult:
    """Run the PyTorch/TensorFlow comparison with the target aligned to the forecast origin."""
    shared = {k: v for k, v in params.items() if k not in ("backend", "tracking")}
    y_test, fh = bundle.y_test, None
    if bundle.task_type == "forecasting":
        y_test, observed = forecast_target(bundle, int(params.get("horizon", 24)))
        if not observed.all():
            raise ValueError(
                f"The backend comparison cannot leave out missing test values, and {bundle.name} has "
                f"{observed.size - int(observed.sum())} within the horizon. Run a single backend instead."
            )
        fh = list(range(1, y_test.shape[1] + 1))
    return run_dual_backend_comparison(
        task_type=bundle.task_type,
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_test=bundle.X_test,
        y_test=y_test,
        fh=fh,
        circuit=circuit,
        tracking=tuple(params.get("tracking", ())),
        **shared,
    )


def load_checkpoint(blob: bytes, backend: str) -> Any:
    """Reload an uploaded .biocrrl archive (zip + safetensors, no pickle) onto a backend."""
    from biocrrl.estimators.base import BaseBioCRRL

    with _scratch_checkpoint() as path:
        path.write_bytes(blob)
        return BaseBioCRRL.load(path, backend=backend)
