"""Bio-CR-RL v14.4 package root with lazy estimator exports."""

from __future__ import annotations

import warnings
from typing import Any

__version__ = "14.4.0"

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta state.*")

__all__ = [
    "BioCRRLClassifier",
    "BioCRRLForecaster",
    "__version__",
]

_LAZY_ESTIMATORS = frozenset({"BioCRRLClassifier", "BioCRRLForecaster"})


def __getattr__(name: str) -> Any:
    """Lazily expose top-level estimator classes without eager heavy imports."""
    if name in _LAZY_ESTIMATORS:
        from biocrrl import estimators

        return getattr(estimators, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY_ESTIMATORS))
