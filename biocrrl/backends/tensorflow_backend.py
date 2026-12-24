"""TensorFlow compute backend with strict lazy import (v14.4 §3.5, §4.2)."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from biocrrl.backends.pytorch_backend import canonicalize_csr_arrays
from biocrrl.core.assertions import assert_nb_state
from biocrrl.core.contracts import PlasticEdgeIndexMap


def _resolve_tf_dtype(tf: Any, dtype: str | None) -> Any:
    if dtype is None:
        return None
    mapping = {
        "float16": tf.float16,
        "float32": tf.float32,
        "float64": tf.float64,
        "int32": tf.int32,
        "int64": tf.int64,
        "bool": tf.bool,
    }
    key = dtype.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(mapping)}.")
    return mapping[key]


def _resolve_tf_device(tf: Any, device: str) -> tuple[str, str]:
    req = device.strip().lower()
    if req == "cpu":
        return "/CPU:0", "cpu"
    if req in ("auto", "cuda", "gpu") or req.startswith(("cuda:", "gpu:")):
        if tf.config.list_physical_devices("GPU"):
            return "/GPU:0", "cuda"
        return "/CPU:0", "cpu"
    raise ValueError(f"Unsupported TensorFlow device: {device!r}.")


def _build_tf_kernels(tf: Any) -> dict[str, Any]:
    """Build compiled @tf.function kernels lazily after TensorFlow import."""

    @tf.function(reduce_retracing=True)
    def spmm_kernel(sparse_mat: Any, dense_x: Any) -> Any:
        return tf.sparse.sparse_dense_matmul(sparse_mat, dense_x)

    @tf.function(reduce_retracing=True)
    def reservoir_tanh_kernel(
        w_sparse: Any, x_prev: Any, u_proj: Any, alpha_t: Any, bias_t: Any, noise_nb: Any
    ) -> Any:
        pre = tf.sparse.sparse_dense_matmul(w_sparse, x_prev) + u_proj + bias_t + noise_nb
        return (1.0 - alpha_t) * x_prev + alpha_t * tf.tanh(pre)

    @tf.function(reduce_retracing=True)
    def reservoir_rate_kernel(
        w_sparse: Any, x_prev: Any, u_proj: Any, alpha_t: Any, bias_t: Any, noise_nb: Any
    ) -> Any:
        pre = tf.sparse.sparse_dense_matmul(w_sparse, x_prev) + u_proj + bias_t + noise_nb
        return (1.0 - alpha_t) * x_prev + alpha_t * tf.maximum(0.0, tf.tanh(pre))

    @tf.function(reduce_retracing=True)
    def cow_plastic_kernel(
        p_vals: Any,
        w_init: Any,
        signs: Any,
        elig: Any,
        delta_t: Any,
        post_idx: Any,
        w_static_sq: Any,
        w0_norms: Any,
        eta_t: Any,
        beta_t: Any,
        kappa_t: Any,
    ) -> Any:
        row_sq = tf.tensor_scatter_nd_add(
            w_static_sq, tf.expand_dims(post_idx, axis=1), p_vals * p_vals
        )
        w0_sq = (w0_norms * w0_norms) + 1e-12
        homeo_factor = (tf.gather(row_sq, post_idx) / tf.gather(w0_sq, post_idx)) - 1.0
        w_abs_init = tf.abs(w_init)
        dw = w_abs_init * (eta_t * delta_t * elig) - beta_t * homeo_factor * p_vals
        signed_mag = tf.clip_by_value(signs * (p_vals + dw), 0.0, kappa_t * w_abs_init)
        return signs * signed_mag

    return {
        "spmm": spmm_kernel,
        "tanh": reservoir_tanh_kernel,
        "rate": reservoir_rate_kernel,
        "cow_plastic": cow_plastic_kernel,
    }


class TensorFlowBackend:
    """TensorFlow SparseTensor and compiled dense reservoir compute backend."""

    def __init__(self, device: str = "auto") -> None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf  # strictly lazy import

        self._tf: Any = tf
        self._tf_device, self._device_name = _resolve_tf_device(tf, device)
        self._kernels: dict[str, Any] = _build_tf_kernels(tf)

    @property
    def name(self) -> str:
        """Return canonical backend identifier."""
        return "tensorflow"

    @property
    def device_name(self) -> str:
        """Return resolved device identifier ('cpu' or 'cuda')."""
        return self._device_name

    def to_tensor(self, array: Any, dtype: str | None = None) -> Any:
        """Convert host array or tensor to a TensorFlow tensor on the target device."""
        tf = self._tf
        target_dtype = _resolve_tf_dtype(tf, dtype)
        with tf.device(self._tf_device):
            if tf.is_tensor(array):
                return tf.cast(array, target_dtype) if target_dtype is not None else array
            np_arr = array.detach().cpu().numpy() if hasattr(array, "detach") else np.asarray(array)
            return tf.convert_to_tensor(np_arr, dtype=target_dtype)

    def to_numpy(self, tensor: Any) -> np.ndarray:
        """Copy tensor to a NumPy array on host."""
        if hasattr(tensor, "detach"):
            return tensor.detach().cpu().numpy()
        if hasattr(tensor, "numpy") and not isinstance(tensor, np.ndarray):
            return np.asarray(tensor.numpy())
        return np.asarray(tensor)

    def zeros(self, shape: tuple[int, ...], dtype: str = "float32") -> Any:
        """Allocate a zero-initialized TensorFlow tensor on the target device."""
        tf = self._tf
        target_dtype = _resolve_tf_dtype(tf, dtype)
        with tf.device(self._tf_device):
            return tf.zeros(shape, dtype=target_dtype)

    def build_sparse_csr(
        self, crow_indices: Any, col_indices: Any, values: Any, shape: tuple[int, int]
    ) -> Any:
        """Build a canonical lexicographically ordered tf.sparse.SparseTensor."""
        tf = self._tf
        crow_np, col_np, val_np = canonicalize_csr_arrays(crow_indices, col_indices, values, shape)
        m_rows, n_cols = int(shape[0]), int(shape[1])
        if col_np.size == 0:
            indices = np.zeros((0, 2), dtype=np.int64)
        else:
            rows_i64 = np.repeat(np.arange(m_rows, dtype=np.int64), np.diff(crow_np))
            indices = np.stack([rows_i64, col_np.astype(np.int64)], axis=1)

        with tf.device(self._tf_device):
            return tf.sparse.SparseTensor(
                indices=tf.constant(indices, dtype=tf.int64),
                values=tf.constant(val_np, dtype=tf.float32),
                dense_shape=(m_rows, n_cols),
            )

    def clone_sparse_with_cow(
        self, base_sparse: Any, plastic_map: PlasticEdgeIndexMap
    ) -> tuple[Any, Any]:
        """Create a copy-on-write SparseTensor view and 1D plastic values tensor."""
        tf = self._tf
        idx_t = self.to_tensor(plastic_map.csr_val_idx, dtype="int32")
        with tf.device(self._tf_device):
            plastic_values = tf.gather(base_sparse.values, idx_t)
            cow_sparse = tf.sparse.SparseTensor(
                base_sparse.indices, tf.identity(base_sparse.values), base_sparse.dense_shape
            )
            return cow_sparse, plastic_values

    def update_cow_values(
        self, cow_sparse: Any, plastic_map: PlasticEdgeIndexMap, plastic_values: Any
    ) -> Any:
        """Return a new SparseTensor with updated values at plastic_map.csr_val_idx."""
        tf = self._tf
        idx_t = self.to_tensor(plastic_map.csr_val_idx, dtype="int32")
        if int(idx_t.shape[0]) == 0:
            return cow_sparse
        p_vals = self.to_tensor(plastic_values, dtype="float32")
        with tf.device(self._tf_device):
            new_vals = tf.tensor_scatter_nd_update(
                cow_sparse.values, tf.expand_dims(idx_t, axis=1), p_vals
            )
            return tf.sparse.SparseTensor(cow_sparse.indices, new_vals, cow_sparse.dense_shape)

    def spmm(self, sparse_mat: Any, dense_x: Any) -> Any:
        """Multiply sparse (M, N) SparseTensor by neuron-major dense (N, B) tensor."""
        assert_nb_state(dense_x, int(sparse_mat.dense_shape[1]), name="dense_x")
        x_t = self.to_tensor(dense_x, dtype="float32")
        with self._tf.device(self._tf_device):
            return self._kernels["spmm"](sparse_mat, x_t)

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
    ) -> Any:
        """Advance leaky-integrator reservoir state by one micro-step."""
        if activation not in ("tanh", "rate"):
            raise ValueError(f"Unsupported activation {activation!r}; expected 'tanh' or 'rate'.")
        assert_nb_state(x_prev, int(w_sparse.dense_shape[1]), name="x_prev")

        tf = self._tf
        x_t = self.to_tensor(x_prev, dtype="float32")
        u_t = self.to_tensor(u_proj, dtype="float32")
        with tf.device(self._tf_device):
            if noise_nb is not None:
                noise_t = self.to_tensor(noise_nb, dtype="float32")
            elif noise_std > 0.0:
                if isinstance(rng, int):
                    raw_noise = tf.random.normal(tf.shape(u_t), dtype=tf.float32, seed=rng)
                elif rng is not None and hasattr(rng, "normal"):
                    raw_noise = tf.cast(rng.normal(tf.shape(u_t)), tf.float32)
                else:
                    raw_noise = tf.random.normal(tf.shape(u_t), dtype=tf.float32)
                noise_t = float(noise_std) * raw_noise
            else:
                noise_t = tf.zeros_like(u_t)

            alpha_t = tf.constant(float(alpha), dtype=tf.float32)
            bias_t = tf.constant(float(bias), dtype=tf.float32)
            return self._kernels[activation](w_sparse, x_t, u_t, alpha_t, bias_t, noise_t)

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
    ) -> Any:
        """Update 1D plastic weights via O(|E_plastic|) three-factor + relative homeostasis."""
        tf = self._tf
        p_vals = self.to_tensor(plastic_values, dtype="float32")
        if int(p_vals.shape[0]) == 0:
            return tf.identity(p_vals)

        with tf.device(self._tf_device):
            return self._kernels["cow_plastic"](
                p_vals,
                self.to_tensor(w_init_plastic, dtype="float32"),
                self.to_tensor(dale_sign_pre, dtype="float32"),
                self.to_tensor(eligibility_1d, dtype="float32"),
                self.to_tensor(delta, dtype="float32"),
                self.to_tensor(plastic_map.post_row_idx, dtype="int32"),
                self.to_tensor(plastic_map.w_static_row_norm_sq, dtype="float32"),
                self.to_tensor(w_0_row_norms, dtype="float32"),
                tf.constant(float(eta), dtype=tf.float32),
                tf.constant(float(beta_homeo), dtype=tf.float32),
                tf.constant(float(kappa_max), dtype=tf.float32),
            )
