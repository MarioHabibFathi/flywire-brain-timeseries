"""Backend factory with strict lazy TensorFlow loading (v14.4 §4.2)."""

from __future__ import annotations

from typing import Literal

from biocrrl.core.protocols import ComputeBackend


class BackendFactory:
    """Instantiate PyTorch or TensorFlow compute backends on demand."""

    @staticmethod
    def create(
        backend: Literal["pytorch", "tensorflow"] = "pytorch",
        device: str = "auto",
    ) -> ComputeBackend:
        """Create a ComputeBackend without eagerly importing TensorFlow."""
        key = backend.strip().lower()
        if key == "pytorch":
            from biocrrl.backends.pytorch_backend import PyTorchBackend

            return PyTorchBackend(device=device)
        if key == "tensorflow":
            from biocrrl.backends.tensorflow_backend import TensorFlowBackend

            return TensorFlowBackend(device=device)
        raise ValueError(
            f"Unsupported backend {backend!r}; expected 'pytorch' or 'tensorflow'."
        )
