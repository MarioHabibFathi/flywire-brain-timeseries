"""Cross-backend numerical parity verification between PyTorch and TensorFlow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from biocrrl.backends.factory import BackendFactory
from biocrrl.backends.pytorch_backend import canonicalize_csr_arrays
from biocrrl.core.contracts import PlasticEdgeIndexMap
from biocrrl.core.exceptions import BackendParityError


@dataclass(frozen=True)
class BackendParityReport:
    """Numerical divergence summary across PyTorch and TensorFlow kernels."""

    spmm_max_abs_diff: float
    trajectory_max_abs_diff: float
    cow_plastic_max_abs_diff: float
    cow_spmm_max_abs_diff: float
    passed: bool
    tolerance: float


def _build_synthetic_dale_circuit(
    n_neurons: int,
    density: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, PlasticEdgeIndexMap, np.ndarray]:
    """Generate a deterministic Dale-signed canonical CSR circuit and CoW plastic map."""
    neuron_signs = rng.choice(
        np.array([1.0, -1.0], dtype=np.float32),
        size=n_neurons,
        p=[0.8, 0.2],
    )
    if n_neurons >= 2:
        neuron_signs[0] = 1.0
        neuron_signs[1] = -1.0

    crow_list = [0]
    col_chunks: list[np.ndarray] = []
    for _ in range(n_neurons):
        k = int(rng.binomial(n_neurons, density))
        if k > 0:
            cols = rng.choice(n_neurons, size=k, replace=False).astype(np.int32)
            col_chunks.append(cols)
        crow_list.append(crow_list[-1] + k)

    if crow_list[-1] == 0:
        col_chunks = [np.array([0], dtype=np.int32)]
        crow_list[1:] = [1] * n_neurons

    crow_raw = np.array(crow_list, dtype=np.int32)
    col_raw = np.concatenate(col_chunks).astype(np.int32)
    scale = np.float32(1.0 / max(1.0, np.sqrt(max(1.0, n_neurons * density))))
    mags = rng.uniform(0.05, 0.35, size=col_raw.shape[0]).astype(np.float32) * scale
    vals_raw = (mags * neuron_signs[col_raw]).astype(np.float32)

    crow_np, col_np, val_np = canonicalize_csr_arrays(
        crow_raw, col_raw, vals_raw, (n_neurons, n_neurons)
    )

    row_ids = np.repeat(np.arange(n_neurons, dtype=np.int64), np.diff(crow_np))
    plastic_mask = rng.random(col_np.shape[0]) < 0.25
    if not np.any(plastic_mask):
        plastic_mask[0] = True
    csr_val_idx = np.nonzero(plastic_mask)[0].astype(np.int64)
    post_row_idx = row_ids[csr_val_idx].astype(np.int64)
    pre_col_idx = col_np[csr_val_idx].astype(np.int64)
    unique_post = np.unique(post_row_idx).astype(np.int64)

    all_row_sq = np.zeros(n_neurons, dtype=np.float32)
    np.add.at(all_row_sq, row_ids, val_np * val_np)
    w_0_row_norms = np.sqrt(all_row_sq + np.float32(1e-6)).astype(np.float32)

    static_mask = ~plastic_mask
    w_static_sq = np.zeros(n_neurons, dtype=np.float32)
    np.add.at(w_static_sq, row_ids[static_mask], val_np[static_mask] ** 2)

    plastic_map = PlasticEdgeIndexMap(
        csr_val_idx=torch.from_numpy(csr_val_idx),
        post_row_idx=torch.from_numpy(post_row_idx),
        pre_col_idx=torch.from_numpy(pre_col_idx),
        unique_post_neurons=torch.from_numpy(unique_post),
        w_static_row_norm_sq=torch.from_numpy(w_static_sq),
    )
    return crow_np, col_np, val_np, neuron_signs, plastic_map, w_0_row_norms


def run_backend_parity_check(
    n_neurons: int = 256,
    density: float = 0.08,
    batch_size: int = 8,
    n_steps: int = 25,
    seed: int = 42,
    tol: float = 1e-5,
    pytorch_device: str = "cpu",
    strict: bool = False,
) -> BackendParityReport:
    """Run SpMM, reservoir rollout, and CoW plasticity parity checks across backends."""
    rng = np.random.default_rng(seed)
    crow_np, col_np, val_np, neuron_signs, plastic_map, w_0_row_norms = (
        _build_synthetic_dale_circuit(n_neurons, density, rng)
    )

    pt = BackendFactory.create("pytorch", device=pytorch_device)
    tf_b = BackendFactory.create("tensorflow", device="cpu")

    shape = (n_neurons, n_neurons)
    w_pt = pt.build_sparse_csr(crow_np, col_np, val_np, shape)
    w_tf = tf_b.build_sparse_csr(crow_np, col_np, val_np, shape)

    x0_np = rng.standard_normal((n_neurons, batch_size)).astype(np.float32)
    spmm_pt = pt.to_numpy(pt.spmm(w_pt, pt.to_tensor(x0_np, "float32")))
    spmm_tf = tf_b.to_numpy(tf_b.spmm(w_tf, tf_b.to_tensor(x0_np, "float32")))
    spmm_diff = float(np.max(np.abs(spmm_pt - spmm_tf)))

    traj_diff = 0.0
    for activation in ("tanh", "rate"):
        x_pt = pt.to_tensor(x0_np, "float32")
        x_tf = tf_b.to_tensor(x0_np, "float32")
        for _ in range(n_steps):
            u_np = (0.2 * rng.standard_normal((n_neurons, batch_size))).astype(np.float32)
            noise_np = (1e-3 * rng.standard_normal((n_neurons, batch_size))).astype(np.float32)
            x_pt = pt.reservoir_step(
                w_pt,
                x_pt,
                pt.to_tensor(u_np, "float32"),
                alpha=0.35,
                activation=activation,
                bias=0.05,
                noise_nb=pt.to_tensor(noise_np, "float32"),
            )
            x_tf = tf_b.reservoir_step(
                w_tf,
                x_tf,
                tf_b.to_tensor(u_np, "float32"),
                alpha=0.35,
                activation=activation,
                bias=0.05,
                noise_nb=tf_b.to_tensor(noise_np, "float32"),
            )
            step_diff = float(np.max(np.abs(pt.to_numpy(x_pt) - tf_b.to_numpy(x_tf))))
            traj_diff = max(traj_diff, step_diff)

    cow_pt, p_pt = pt.clone_sparse_with_cow(w_pt, plastic_map)
    cow_tf, p_tf = tf_b.clone_sparse_with_cow(w_tf, plastic_map)

    idx_np = plastic_map.csr_val_idx.numpy()
    pre_np = plastic_map.pre_col_idx.numpy()
    w_init_np = val_np[idx_np]
    signs_np = neuron_signs[pre_np]

    w_init_pt = pt.to_tensor(w_init_np, "float32")
    w_init_tf = tf_b.to_tensor(w_init_np, "float32")
    signs_pt = pt.to_tensor(signs_np, "float32")
    signs_tf = tf_b.to_tensor(signs_np, "float32")
    w0_pt = pt.to_tensor(w_0_row_norms, "float32")
    w0_tf = tf_b.to_tensor(w_0_row_norms, "float32")
    x_probe_pt = pt.to_tensor(x0_np, "float32")
    x_probe_tf = tf_b.to_tensor(x0_np, "float32")

    cow_plastic_diff = 0.0
    cow_spmm_diff = 0.0
    for _ in range(min(n_steps, 10)):
        elig_np = rng.standard_normal(idx_np.shape[0]).astype(np.float32)
        delta_val = float(rng.standard_normal())
        p_pt = pt.cow_plastic_update(
            p_pt,
            w_init_pt,
            signs_pt,
            pt.to_tensor(elig_np, "float32"),
            delta_val,
            plastic_map,
            w0_pt,
            eta=0.05,
            beta_homeo=1e-2,
            kappa_max=3.0,
        )
        p_tf = tf_b.cow_plastic_update(
            p_tf,
            w_init_tf,
            signs_tf,
            tf_b.to_tensor(elig_np, "float32"),
            delta_val,
            plastic_map,
            w0_tf,
            eta=0.05,
            beta_homeo=1e-2,
            kappa_max=3.0,
        )
        cow_plastic_diff = max(
            cow_plastic_diff,
            float(np.max(np.abs(pt.to_numpy(p_pt) - tf_b.to_numpy(p_tf)))),
        )
        cow_pt = pt.update_cow_values(cow_pt, plastic_map, p_pt)
        cow_tf = tf_b.update_cow_values(cow_tf, plastic_map, p_tf)
        y_pt = pt.to_numpy(pt.spmm(cow_pt, x_probe_pt))
        y_tf = tf_b.to_numpy(tf_b.spmm(cow_tf, x_probe_tf))
        cow_spmm_diff = max(cow_spmm_diff, float(np.max(np.abs(y_pt - y_tf))))

    max_diff = max(spmm_diff, traj_diff, cow_plastic_diff, cow_spmm_diff)
    passed = max_diff < tol
    report = BackendParityReport(
        spmm_max_abs_diff=spmm_diff,
        trajectory_max_abs_diff=traj_diff,
        cow_plastic_max_abs_diff=cow_plastic_diff,
        cow_spmm_max_abs_diff=cow_spmm_diff,
        passed=passed,
        tolerance=tol,
    )
    if strict and not passed:
        raise BackendParityError(
            f"Backend parity failed (tol={tol:.2e}): {report}"
        )
    return report
