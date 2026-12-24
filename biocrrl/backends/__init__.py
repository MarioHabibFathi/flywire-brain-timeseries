"""Tier 1 compute backends with lazy TensorFlow loading."""

from __future__ import annotations

from typing import Any

from biocrrl.backends.factory import BackendFactory
from biocrrl.backends.parity import BackendParityReport, run_backend_parity_check
from biocrrl.backends.pytorch_backend import PyTorchBackend, canonicalize_csr_arrays

__all__ = [
    "BackendFactory",
    "BackendParityReport",
    "PyTorchBackend",
    "TensorFlowBackend",
    "canonicalize_csr_arrays",
    "run_backend_parity_check",
]


def __getattr__(name: str) -> Any:
    """Lazily expose TensorFlowBackend without importing TensorFlow at package import."""
    if name == "TensorFlowBackend":
        from biocrrl.backends.tensorflow_backend import TensorFlowBackend

        return TensorFlowBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
