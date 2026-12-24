"""Sparse OSNAP and block-targeted random projections for (N, B) states (v14.3 §6.1, §6.3)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sp
import torch

from biocrrl.core.assertions import assert_csr_int32, assert_nb_state
from biocrrl.core.protocols import ComputeBackend

_CHUNK_COLS = 8192


@runtime_checkable
class ProjectionOperator(Protocol):
    """Linear random projection operator for neuron-major (N, B) states."""

    @property
    def d_proj(self) -> int:
        """Return projected output feature dimensionality."""

    @property
    def parity_key(self) -> str:
        """Return deterministic SHA-256 parity key for projection reuse."""

    def project_nb(self, x_nb: Any) -> Any:
        """Project neuron-major (N, B) tensor into (d_proj, B) representation."""

    def project_with_backend(self, x_nb: Any, backend: ComputeBackend) -> Any:
        """Project (N, B) tensor using a cached backend sparse CSR view."""


def _build_identity_csr(n_neurons: int) -> tuple[sp.csr_matrix, torch.Tensor]:
    """Construct canonical sorted identity CSR matrices in SciPy and PyTorch CPU."""
    crow = np.arange(n_neurons + 1, dtype=np.int32)
    col = np.arange(n_neurons, dtype=np.int32)
    val = np.ones(n_neurons, dtype=np.float32)
    phi_scipy = sp.csr_matrix((val, col, crow), shape=(n_neurons, n_neurons), dtype=np.float32)
    phi_scipy.sort_indices()
    phi_csr_cpu = torch.sparse_csr_tensor(
        torch.from_numpy(crow.copy()),
        torch.from_numpy(col.copy()),
        torch.from_numpy(val.copy()),
        size=(n_neurons, n_neurons),
        dtype=torch.float32,
    )
    assert_csr_int32(phi_csr_cpu, name="phi_csr_cpu")
    return phi_scipy, phi_csr_cpu


def _sample_osnap_coo(
    col_ids: np.ndarray,
    row_offset: int,
    n_rows_block: int,
    k_proj: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample exact-degree k_eff without-replacement OSNAP entries in chunks."""
    n_cols = int(col_ids.size)
    if n_cols == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
    k_eff = min(int(k_proj), int(n_rows_block))
    total_nnz = n_cols * k_eff
    all_rows = np.empty(total_nnz, dtype=np.int32)
    all_cols = np.empty(total_nnz, dtype=np.int32)
    all_vals = np.empty(total_nnz, dtype=np.float32)

    rng = np.random.default_rng(int(seed))
    scale = np.float32(1.0 / np.sqrt(float(k_eff)))
    row_shift = np.int32(row_offset)

    for c_start in range(0, n_cols, _CHUNK_COLS):
        c_end = min(c_start + _CHUNK_COLS, n_cols)
        chunk_len = c_end - c_start
        scores = rng.random((chunk_len, n_rows_block), dtype=np.float32)
        rows = np.argpartition(scores, k_eff - 1, axis=1)[:, :k_eff].astype(np.int32) + row_shift
        bits = rng.integers(0, 2, size=(chunk_len, k_eff), dtype=np.int8)
        signs = ((bits * 2 - 1).astype(np.float32) * scale).ravel()
        out_start, out_end = c_start * k_eff, c_end * k_eff
        all_rows[out_start:out_end] = rows.ravel()
        all_cols[out_start:out_end] = np.repeat(col_ids[c_start:c_end], k_eff)
        all_vals[out_start:out_end] = signs
    return all_rows, all_cols, all_vals


def _finalize_csr_pair(
    rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, shape: tuple[int, int]
) -> tuple[sp.csr_matrix, torch.Tensor]:
    """Assemble canonical sorted SciPy CSR and CPU PyTorch CSR matrices."""
    csr = sp.coo_matrix((vals, (rows, cols)), shape=shape, dtype=np.float32).tocsr()
    csr.indptr = np.ascontiguousarray(csr.indptr, dtype=np.int32)
    csr.indices = np.ascontiguousarray(csr.indices, dtype=np.int32)
    csr.data = np.ascontiguousarray(csr.data, dtype=np.float32)
    csr.sort_indices()
    phi_csr_cpu = torch.sparse_csr_tensor(
        torch.from_numpy(csr.indptr.copy()),
        torch.from_numpy(csr.indices.copy()),
        torch.from_numpy(csr.data.copy()),
        size=shape,
        dtype=torch.float32,
    )
    assert_csr_int32(phi_csr_cpu, name="phi_csr_cpu")
    return csr, phi_csr_cpu


class IdentityProjector:
    """Zero-copy identity projector used when n_neurons <= d_proj."""

    def __init__(self, n_neurons: int) -> None:
        if int(n_neurons) <= 0:
            raise ValueError(f"n_neurons must be positive, got {n_neurons}.")
        self.n_neurons = int(n_neurons)
        self._parity_key = self._make_parity_key(self.n_neurons)

    @staticmethod
    def _make_parity_key(n_neurons: int) -> str:
        return hashlib.sha256(f"identity:{int(n_neurons)}".encode()).hexdigest()

    @property
    def d_proj(self) -> int:
        return self.n_neurons

    @property
    def parity_key(self) -> str:
        return self._parity_key

    def project_nb(self, x_nb: Any) -> Any:
        assert_nb_state(x_nb, self.n_neurons, name="x_nb")
        return x_nb

    def project_with_backend(self, x_nb: Any, backend: ComputeBackend) -> Any:
        assert_nb_state(x_nb, self.n_neurons, name="x_nb")
        return x_nb


class _SparseCSRProjector:
    """Shared projection execution and device/backend caching for OSNAP operators."""

    n_neurons: int
    _d_proj: int
    _is_identity: bool
    _parity_key: str
    phi_scipy: sp.csr_matrix
    phi_csr_cpu: torch.Tensor
    _torch_device_cache: dict[str, torch.Tensor]
    _backend_cache: dict[tuple[str, str], Any]

    def _init_caches(self) -> None:
        self._torch_device_cache = {"cpu": self.phi_csr_cpu}
        self._backend_cache = {}

    @property
    def d_proj(self) -> int:
        return self._d_proj

    @property
    def parity_key(self) -> str:
        return self._parity_key

    def project_nb(self, x_nb: Any) -> Any:
        assert_nb_state(x_nb, self.n_neurons, name="x_nb")
        if self._is_identity:
            return x_nb
        if isinstance(x_nb, torch.Tensor):
            dev_key = str(x_nb.device)
            phi = self._torch_device_cache.get(dev_key)
            if phi is None:
                phi = self.phi_csr_cpu.to(device=x_nb.device)
                if len(self._torch_device_cache) >= 2:
                    self._torch_device_cache = {"cpu": self.phi_csr_cpu}
                self._torch_device_cache[dev_key] = phi
            x_in = x_nb if x_nb.dtype == torch.float32 else x_nb.to(dtype=torch.float32)
            return torch.matmul(phi, x_in).contiguous()
        arr = x_nb if isinstance(x_nb, np.ndarray) else (x_nb.numpy() if hasattr(x_nb, "numpy") else x_nb)
        return (self.phi_scipy @ np.asarray(arr, dtype=np.float32)).astype(np.float32, copy=False)

    def project_with_backend(self, x_nb: Any, backend: ComputeBackend) -> Any:
        assert_nb_state(x_nb, self.n_neurons, name="x_nb")
        if self._is_identity:
            return x_nb
        cache_key = (backend.name, backend.device_name)
        phi_view = self._backend_cache.get(cache_key)
        if phi_view is None:
            phi_view = backend.build_sparse_csr(
                self.phi_scipy.indptr,
                self.phi_scipy.indices,
                self.phi_scipy.data,
                (self._d_proj, self.n_neurons),
            )
            if len(self._backend_cache) >= 2:
                self._backend_cache.clear()
            self._backend_cache[cache_key] = phi_view
        return backend.spmm(phi_view, x_nb)


class StandardOSNAP(_SparseCSRProjector):
    """Exact-degree without-replacement OSNAP sparse projection operator."""

    def __init__(self, n_neurons: int, d_proj: int = 512, k_proj: int = 4, seed: int = 42) -> None:
        if int(n_neurons) <= 0 or int(d_proj) <= 0 or int(k_proj) <= 0:
            raise ValueError("n_neurons, d_proj, and k_proj must all be positive.")
        self.n_neurons, self.k_proj, self.seed = int(n_neurons), int(k_proj), int(seed)
        if self.n_neurons <= int(d_proj):
            self._is_identity = True
            self._d_proj = self.n_neurons
            self.phi_scipy, self.phi_csr_cpu = _build_identity_csr(self.n_neurons)
        else:
            self._is_identity = False
            self._d_proj = int(d_proj)
            rows, cols, vals = _sample_osnap_coo(
                np.arange(self.n_neurons, dtype=np.int32), 0, self._d_proj, self.k_proj, self.seed
            )
            self.phi_scipy, self.phi_csr_cpu = _finalize_csr_pair(
                rows, cols, vals, (self._d_proj, self.n_neurons)
            )
        self._parity_key = self._make_parity_key(self.n_neurons, self._d_proj, self.k_proj, self.seed)
        self._init_caches()

    @staticmethod
    def _make_parity_key(n_neurons: int, d_proj: int, k_proj: int, seed: int) -> str:
        return hashlib.sha256(f"standard_osnap:{n_neurons}:{d_proj}:{k_proj}:{seed}".encode()).hexdigest()


def _plastic_row_cap(d_proj: int, d_plastic_max: int | None) -> int:
    """Most rows that may read plastic neurons directly: half of d_proj unless set (v14.3 §6.1)."""
    return int(d_proj) // 2 if d_plastic_max is None else int(d_plastic_max)


class BlockTargetedOSNAP(_SparseCSRProjector):
    """Block-targeted OSNAP preserving identity rows for plastic target neurons."""

    def __init__(
        self,
        n_neurons: int,
        target_indices: np.ndarray | torch.Tensor | Sequence[int],
        d_proj: int = 512,
        k_proj: int = 4,
        d_plastic_max: int | None = None,
        seed: int = 42,
    ) -> None:
        if int(n_neurons) <= 0 or int(d_proj) <= 0 or int(k_proj) <= 0:
            raise ValueError("n_neurons, d_proj, and k_proj must all be positive.")
        self.n_neurons, self.k_proj, self.seed = int(n_neurons), int(k_proj), int(seed)
        raw = target_indices.detach().cpu().numpy() if isinstance(target_indices, torch.Tensor) else np.asarray(target_indices)
        unique_targets = np.unique(raw.astype(np.int32))
        if unique_targets.size > 0 and (unique_targets[0] < 0 or unique_targets[-1] >= self.n_neurons):
            raise ValueError("target_indices contains out-of-range neuron indices.")

        if self.n_neurons <= int(d_proj):
            self._is_identity, self._d_proj = True, self.n_neurons
            chosen_targets = unique_targets
            self.d_plastic = int(chosen_targets.size)
            self.d_global = self.n_neurons - self.d_plastic
            self.phi_scipy, self.phi_csr_cpu = _build_identity_csr(self.n_neurons)
        else:
            self._is_identity, self._d_proj = False, int(d_proj)
            cap = _plastic_row_cap(self._d_proj, d_plastic_max)
            if cap < 0:
                raise ValueError(f"d_plastic_max must be non-negative, got {cap}.")
            chosen_targets = unique_targets[:cap].astype(np.int32, copy=False)
            self.d_plastic = int(chosen_targets.size)
            self.d_global = self._d_proj - self.d_plastic
            if self.d_plastic == 0:
                rows, cols, vals = _sample_osnap_coo(
                    np.arange(self.n_neurons, dtype=np.int32), 0, self._d_proj, self.k_proj, self.seed
                )
            else:
                rem_cols = np.setdiff1d(np.arange(self.n_neurons, dtype=np.int32), chosen_targets, assume_unique=True)
                if rem_cols.size > 0 and self.d_global <= 0:
                    raise ValueError("d_plastic_max leaves 0 global rows while non-target neurons exist.")
                g_rows, g_cols, g_vals = _sample_osnap_coo(
                    rem_cols, self.d_plastic, max(self.d_global, 1), self.k_proj, self.seed
                )
                rows = np.concatenate([np.arange(self.d_plastic, dtype=np.int32), g_rows])
                cols = np.concatenate([chosen_targets, g_cols])
                vals = np.concatenate([np.ones(self.d_plastic, dtype=np.float32), g_vals])
            self.phi_scipy, self.phi_csr_cpu = _finalize_csr_pair(rows, cols, vals, (self._d_proj, self.n_neurons))
        self._parity_key = self._make_parity_key(self.n_neurons, self._d_proj, self.k_proj, chosen_targets, self.seed)
        self._init_caches()

    @staticmethod
    def _make_parity_key(n_neurons: int, d_proj: int, k_proj: int, chosen_targets: np.ndarray, seed: int) -> str:
        h = hashlib.sha256()
        h.update(f"block_targeted_osnap:{n_neurons}:{d_proj}:{k_proj}:{chosen_targets.size}:{seed}:".encode())
        h.update(chosen_targets.astype(np.int32, copy=False).tobytes())
        return h.hexdigest()


class ProjectionFactory:
    """Flyweight factory ensuring parity-matched projection reuse across RQ3 rungs."""

    _CACHE: ClassVar[dict[str, ProjectionOperator]] = {}

    @classmethod
    def create(
        cls,
        n_neurons: int,
        d_proj: int = 512,
        k_proj: int = 4,
        plastic_set: str = "none",
        target_indices: Any | None = None,
        d_plastic_max: int | None = None,
        seed: int = 42,
    ) -> ProjectionOperator:
        """Create or retrieve a cached ProjectionOperator keyed by SHA-256 parity_key."""
        n_int, d_int, k_int, s_int = int(n_neurons), int(d_proj), int(k_proj), int(seed)
        if n_int <= d_int:
            key = IdentityProjector._make_parity_key(n_int)
            if key not in cls._CACHE:
                cls._CACHE[key] = IdentityProjector(n_int)
            return cls._CACHE[key]

        if plastic_set == "kc_mbon" and target_indices is not None and len(target_indices) > 0:
            raw = target_indices.detach().cpu().numpy() if isinstance(target_indices, torch.Tensor) else np.asarray(target_indices)
            unique_targets = np.unique(raw.astype(np.int32))
            if unique_targets.size > 0:
                cap = _plastic_row_cap(d_int, d_plastic_max)
                chosen = unique_targets[:cap].astype(np.int32, copy=False)
                key = BlockTargetedOSNAP._make_parity_key(n_int, d_int, k_int, chosen, s_int)
                if key not in cls._CACHE:
                    cls._CACHE[key] = BlockTargetedOSNAP(n_int, unique_targets, d_int, k_int, d_plastic_max, s_int)
                return cls._CACHE[key]

        key = StandardOSNAP._make_parity_key(n_int, d_int, k_int, s_int)
        if key not in cls._CACHE:
            cls._CACHE[key] = StandardOSNAP(n_int, d_int, k_int, s_int)
        return cls._CACHE[key]
