"""PyTorch compute backend and canonical CSR array contract (v14.4 §3.5, §7.2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from biocrrl.core.assertions import assert_csr_int32, assert_nb_state
from biocrrl.core.contracts import PlasticEdgeIndexMap

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int32": torch.int32,
    "int64": torch.int64,
    "bool": torch.bool,
}


def _to_host_array(arr: Any, dtype: np.dtype[Any]) -> np.ndarray:
    """Convert tensor or array-like to a contiguous NumPy array of target dtype."""
    if isinstance(arr, torch.Tensor):
        np_arr = arr.detach().cpu().numpy()
    elif hasattr(arr, "numpy") and not isinstance(arr, np.ndarray):
        np_arr = np.asarray(arr.numpy())
    else:
        np_arr = np.asarray(arr)
    return np.ascontiguousarray(np_arr, dtype=dtype)


def canonicalize_csr_arrays(
    crow_indices: Any,
    col_indices: Any,
    values: Any,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonicalize CSR arrays to int32/float32 with strictly ascending column indices per row."""
    m_rows, n_cols = int(shape[0]), int(shape[1])
    if m_rows < 0 or n_cols < 0:
        raise ValueError(f"CSR shape dimensions must be non-negative, got {shape!r}.")

    crow_np = _to_host_array(crow_indices, np.dtype(np.int32)).reshape(-1).copy()
    col_np = _to_host_array(col_indices, np.dtype(np.int32)).reshape(-1).copy()
    val_np = _to_host_array(values, np.dtype(np.float32)).reshape(-1).copy()

    if crow_np.shape != (m_rows + 1,):
        raise ValueError(f"crow_indices must have length {m_rows + 1}, got {crow_np.shape[0]}.")
    if col_np.shape != val_np.shape:
        raise ValueError(
            f"col_indices and values length mismatch: {col_np.shape[0]} vs {val_np.shape[0]}."
        )
    if crow_np[0] != 0 or int(crow_np[-1]) != int(col_np.shape[0]):
        raise ValueError(
            f"Invalid CSR crow bounds: start={crow_np[0]}, end={crow_np[-1]}, nnz={col_np.shape[0]}."
        )
    if np.any(crow_np[1:] < crow_np[:-1]):
        raise ValueError("crow_indices must be non-decreasing.")
    if col_np.size > 0 and (int(col_np.min()) < 0 or int(col_np.max()) >= n_cols):
        raise ValueError(f"col_indices out of range [0, {n_cols}).")

    for row_idx in range(m_rows):
        start = int(crow_np[row_idx])
        end = int(crow_np[row_idx + 1])
        if end - start <= 1:
            continue
        row_cols = col_np[start:end]
        if np.any(row_cols[1:] <= row_cols[:-1]):
            order = np.argsort(row_cols, kind="stable")
            sorted_cols = row_cols[order]
            if np.any(sorted_cols[1:] == sorted_cols[:-1]):
                raise ValueError(f"Duplicate column indices detected in CSR row {row_idx}.")
            col_np[start:end] = sorted_cols
            val_np[start:end] = val_np[start:end][order]

    return crow_np, col_np, val_np


def _resolve_torch_dtype(dtype: str | None) -> torch.dtype | None:
    if dtype is None:
        return None
    key = dtype.strip().lower()
    if key not in _TORCH_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(_TORCH_DTYPES)}.")
    return _TORCH_DTYPES[key]


def _resolve_torch_device(device: str) -> torch.device:
    req = device.strip().lower()
    if req == "cpu":
        return torch.device("cpu")
    if req in ("auto", "cuda"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req.startswith("cuda:"):
        return torch.device(req if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported PyTorch device: {device!r}.")


class PyTorchBackend:
    """PyTorch sparse CSR and dense reservoir compute backend."""

    def __init__(self, device: str = "auto") -> None:
        self.device: torch.device = _resolve_torch_device(device)

    @property
    def name(self) -> str:
        """Return canonical backend identifier."""
        return "pytorch"

    @property
    def device_name(self) -> str:
        """Return resolved PyTorch device string."""
        return str(self.device)

    def to_tensor(self, array: Any, dtype: str | None = None) -> torch.Tensor:
        """Convert host array or tensor to a PyTorch tensor on the target device."""
        target_dtype = _resolve_torch_dtype(dtype)
        if isinstance(array, torch.Tensor):
            if target_dtype is not None:
                return array.to(device=self.device, dtype=target_dtype)
            return array.to(device=self.device)
        if hasattr(array, "numpy") and not isinstance(array, np.ndarray):
            np_arr = np.asarray(array.numpy())
        else:
            np_arr = np.asarray(array)
        if not np_arr.flags.writeable:
            np_arr = np_arr.copy()
        return torch.as_tensor(np_arr, dtype=target_dtype, device=self.device)

    def to_numpy(self, tensor: Any) -> np.ndarray:
        """Copy tensor to a NumPy array on host."""
        if isinstance(tensor, torch.Tensor):
            return tensor.detach().cpu().numpy()
        if hasattr(tensor, "numpy") and not isinstance(tensor, np.ndarray):
            return np.asarray(tensor.numpy())
        return np.asarray(tensor)

    def zeros(self, shape: tuple[int, ...], dtype: str = "float32") -> torch.Tensor:
        """Allocate a zero-initialized PyTorch tensor on the target device."""
        target_dtype = _resolve_torch_dtype(dtype)
        assert target_dtype is not None
        return torch.zeros(shape, dtype=target_dtype, device=self.device)

    def build_sparse_csr(
        self,
        crow_indices: Any,
        col_indices: Any,
        values: Any,
        shape: tuple[int, int],
    ) -> torch.Tensor:
        """Build a canonical sorted int32/float32 PyTorch CSR matrix."""
        crow_np, col_np, val_np = canonicalize_csr_arrays(crow_indices, col_indices, values, shape)
        crow_t = torch.as_tensor(crow_np, dtype=torch.int32, device=self.device)
        col_t = torch.as_tensor(col_np, dtype=torch.int32, device=self.device)
        val_t = torch.as_tensor(val_np, dtype=torch.float32, device=self.device)
        csr = torch.sparse_csr_tensor(
            crow_t,
            col_t,
            val_t,
            size=(int(shape[0]), int(shape[1])),
            device=self.device,
        )
        assert_csr_int32(csr, name="w_sparse")
        return csr

    def clone_sparse_with_cow(
        self,
        base_sparse: Any,
        plastic_map: PlasticEdgeIndexMap,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Create a copy-on-write CSR view sharing immutable topology with cloned values."""
        assert_csr_int32(base_sparse, name="base_sparse")
        crow = base_sparse.crow_indices()
        col = base_sparse.col_indices()
        if crow.device != self.device:
            crow = crow.to(device=self.device)
            col = col.to(device=self.device)
        new_vals = base_sparse.values().detach().to(device=self.device, dtype=torch.float32).clone()
        idx = plastic_map.csr_val_idx.to(device=self.device, dtype=torch.int64)
        plastic_values = new_vals.index_select(0, idx).clone()
        cow_sparse = torch.sparse_csr_tensor(
            crow,
            col,
            new_vals,
            size=base_sparse.shape,
            device=self.device,
        )
        return cow_sparse, plastic_values

    def update_cow_values(
        self,
        cow_sparse: Any,
        plastic_map: PlasticEdgeIndexMap,
        plastic_values: Any,
    ) -> torch.Tensor:
        """Update plastic synapse entries in-place on the CoW CSR values buffer."""
        if plastic_map.csr_val_idx.numel() == 0:
            return cow_sparse
        idx = plastic_map.csr_val_idx.to(device=self.device, dtype=torch.int64)
        vals = self.to_tensor(plastic_values, dtype="float32")
        cow_sparse.values().index_copy_(0, idx, vals)
        return cow_sparse

    def spmm(self, sparse_mat: Any, dense_x: Any) -> torch.Tensor:
        """Multiply sparse (M, N) CSR matrix by neuron-major dense (N, B) tensor."""
        x_t = self.to_tensor(dense_x, dtype="float32").contiguous()
        assert_nb_state(x_t, int(sparse_mat.shape[1]), name="dense_x")
        return torch.matmul(sparse_mat, x_t).contiguous()

    def reservoir_step(
        self,
        w_sparse: Any,
        x_prev: Any,
        u_proj: Any,
        alpha: float,
        activation: str = "tanh",
        bias: float = 0.0,
        noise_nb: Any | None = None,
        noise_std: float = 0.0,
        rng: Any | None = None,
    ) -> torch.Tensor:
        """Advance leaky-integrator reservoir state by one micro-step."""
        x_t = self.to_tensor(x_prev, dtype="float32").contiguous()
        u_t = self.to_tensor(u_proj, dtype="float32")
        assert_nb_state(x_t, int(w_sparse.shape[1]), name="x_prev")

        pre = torch.matmul(w_sparse, x_t) + u_t
        if bias != 0.0:
            pre = pre + float(bias)
        if noise_nb is not None:
            pre = pre + self.to_tensor(noise_nb, dtype="float32")
        elif noise_std > 0.0:
            pre = pre + float(noise_std) * torch.randn(
                pre.shape,
                dtype=pre.dtype,
                device=pre.device,
                generator=rng,
            )

        if activation == "tanh":
            act = torch.tanh(pre)
        elif activation == "rate":
            act = torch.clamp_min(torch.tanh(pre), 0.0)
        else:
            raise ValueError(f"Unsupported activation {activation!r}; expected 'tanh' or 'rate'.")

        a = float(alpha)
        return ((1.0 - a) * x_t + a * act).contiguous()

    def cow_plastic_update(
        self,
        plastic_values: Any,
        w_init_plastic: Any,
        dale_sign_pre: Any,
        eligibility_1d: Any,
        delta: Any,
        plastic_map: PlasticEdgeIndexMap,
        w_0_row_norms: Any,
        eta: float,
        beta_homeo: float = 1e-2,
        kappa_max: float = 3.0,
    ) -> torch.Tensor:
        """Update 1D plastic weights via O(|E_plastic|) three-factor + relative homeostasis."""
        p_vals = self.to_tensor(plastic_values, dtype="float32")
        if p_vals.numel() == 0:
            return p_vals.clone()

        w_init = self.to_tensor(w_init_plastic, dtype="float32")
        signs = self.to_tensor(dale_sign_pre, dtype="float32")
        elig = self.to_tensor(eligibility_1d, dtype="float32")
        delta_t = self.to_tensor(delta, dtype="float32")
        post_idx = plastic_map.post_row_idx.to(device=self.device, dtype=torch.int64)

        row_sq = plastic_map.w_static_row_norm_sq.to(device=self.device, dtype=torch.float32).clone()
        row_sq.scatter_add_(0, post_idx, p_vals * p_vals)

        w0_norms = self.to_tensor(w_0_row_norms, dtype="float32")
        w0_sq = (w0_norms * w0_norms) + 1e-12
        homeo_factor = (row_sq.index_select(0, post_idx) / w0_sq.index_select(0, post_idx)) - 1.0

        w_abs_init = torch.abs(w_init)
        dw = w_abs_init * (float(eta) * delta_t * elig) - float(beta_homeo) * homeo_factor * p_vals
        w_candidate = p_vals + dw
        signed_mag = torch.minimum(
            torch.clamp_min(signs * w_candidate, 0.0),
            float(kappa_max) * w_abs_init,
        )
        return signs * signed_mag
