"""Runtime boundary assertions for Bio-CR-RL v14.4."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from biocrrl.core.exceptions import BioCRRLError, RLIntegrityError


def assert_csr_int32(t: torch.Tensor, name: str = "csr") -> None:
    """Verify 2D PyTorch CSR matrix uses int32 indices, float32 finite values."""
    if not isinstance(t, torch.Tensor):
        raise BioCRRLError(f"{name} must be a torch.Tensor, got {type(t).__name__}.")
    if t.layout != torch.sparse_csr:
        raise BioCRRLError(f"{name} must have layout torch.sparse_csr, got {t.layout}.")
    if t.ndim != 2:
        raise BioCRRLError(f"{name} must be 2D, got {t.ndim}D.")
    if t.crow_indices().dtype != torch.int32:
        raise BioCRRLError(
            f"{name}.crow_indices() must be int32, got {t.crow_indices().dtype}."
        )
    if t.col_indices().dtype != torch.int32:
        raise BioCRRLError(
            f"{name}.col_indices() must be int32, got {t.col_indices().dtype}."
        )
    if t.values().dtype != torch.float32:
        raise BioCRRLError(f"{name}.values() must be float32, got {t.values().dtype}.")
    if not bool(torch.isfinite(t.values()).all()):
        raise BioCRRLError(f"{name}.values() contains non-finite values.")


def assert_nb_state(
    x: Any,
    n_neurons: int,
    batch_size: int | None = None,
    name: str = "x",
) -> None:
    """Verify neuron-major (N, B) 2D layout across NumPy, PyTorch, or TF tensors."""
    shape = getattr(x, "shape", None)
    if shape is None or len(shape) != 2:
        raise BioCRRLError(f"{name} must be 2D (N, B), got shape={shape!r}.")
    rows = -1 if shape[0] is None else int(shape[0])
    cols = -1 if shape[1] is None else int(shape[1])
    if rows != n_neurons:
        raise BioCRRLError(f"{name} must have {n_neurons} rows, got {rows}.")
    if batch_size is not None and cols != batch_size:
        raise BioCRRLError(f"{name} must have batch_size={batch_size}, got {cols}.")
    if isinstance(x, torch.Tensor) and not x.is_contiguous():
        raise BioCRRLError(f"{name} must be contiguous in memory.")


def assert_readout_orientation(
    w: Any,
    d_out: int,
    d_feat: int,
    name: str = "W_out",
) -> None:
    """Verify readout matrix orientation (D_out, D_feat)."""
    shape = getattr(w, "shape", None)
    if shape is None or len(shape) != 2:
        raise BioCRRLError(f"{name} must be 2D (D_out, D_feat), got shape={shape!r}.")
    rows = -1 if shape[0] is None else int(shape[0])
    cols = -1 if shape[1] is None else int(shape[1])
    if rows != d_out or cols != d_feat:
        raise BioCRRLError(
            f"{name} must have shape ({d_out}, {d_feat}), got ({rows}, {cols})."
        )


def assert_fp64_psd(
    mat: np.ndarray | torch.Tensor,
    tol: float = -1e-7,
    name: str = "matrix",
) -> None:
    """Verify float64 square symmetric positive semidefinite matrix."""
    if isinstance(mat, torch.Tensor):
        if mat.dtype != torch.float64:
            raise BioCRRLError(f"{name} must be float64, got {mat.dtype}.")
        arr = mat.detach().cpu().numpy()
    else:
        arr = np.asarray(mat)
        if arr.dtype != np.float64:
            raise BioCRRLError(f"{name} must be float64, got {arr.dtype}.")

    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise BioCRRLError(f"{name} must be 2D square, got shape {arr.shape}.")
    if not bool(np.isfinite(arr).all()):
        raise BioCRRLError(f"{name} contains non-finite values.")
    if not bool(np.allclose(arr, arr.T, atol=1e-6, rtol=1e-5)):
        raise BioCRRLError(f"{name} is not symmetric within tolerance.")
    if arr.shape[0] == 0:
        return

    if arr.shape[0] <= 2048:
        min_val = float(np.linalg.eigvalsh(0.5 * (arr + arr.T))[0])
    else:
        min_val = float(np.min(np.diag(arr)))
    if min_val < tol:
        raise BioCRRLError(
            f"{name} failed PSD check: minimum value {min_val:.3e} < tol={tol:.3e}."
        )


def assert_frozen_substrate(w: Any, name: str = "W_conn") -> None:
    """Ensure the connectome substrate carries no gradients."""
    if getattr(w, "requires_grad", False) or getattr(w, "grad", None) is not None:
        raise RLIntegrityError(f"{name} must remain frozen without gradients.")
