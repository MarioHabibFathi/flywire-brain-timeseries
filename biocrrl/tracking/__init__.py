"""Tier 3E experiment tracking observers with strict lazy heavy imports."""

from __future__ import annotations

from typing import Any

from biocrrl.tracking.factory import TrackingObserverFactory

__all__ = [
    "MLflowObserver",
    "TensorBoardObserver",
    "TrackingObserverFactory",
]


def __getattr__(name: str) -> Any:
    """Lazily expose TensorBoardObserver and MLflowObserver on attribute access."""
    if name == "TensorBoardObserver":
        from biocrrl.tracking.tensorboard_observer import TensorBoardObserver

        return TensorBoardObserver
    if name == "MLflowObserver":
        from biocrrl.tracking.mlflow_observer import MLflowObserver

        return MLflowObserver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
