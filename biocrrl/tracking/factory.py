"""Lazy factory for TensorBoard and MLflow training observers (v14.4 §5)."""

from __future__ import annotations

from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.protocols import TrainingObserver


class TrackingObserverFactory:
    """Build TrainingObserver tuple lazily based on cfg.tracking."""

    @staticmethod
    def create(cfg: BioCRRLConfig) -> tuple[TrainingObserver, ...]:
        """Return () with zero heavy imports when cfg.tracking is empty."""
        if not cfg.tracking:
            return ()

        observers: list[TrainingObserver] = []
        for target in cfg.tracking:
            if target == "tensorboard":
                from biocrrl.tracking.tensorboard_observer import TensorBoardObserver

                observers.append(TensorBoardObserver(cfg))
            elif target == "mlflow":
                from biocrrl.tracking.mlflow_observer import MLflowObserver

                observers.append(MLflowObserver(cfg))
            else:
                raise ValueError(
                    f"Unsupported tracking target {target!r}; expected 'tensorboard' or 'mlflow'."
                )
        return tuple(observers)
