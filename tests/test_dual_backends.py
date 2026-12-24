"""Tests for Tier 1 dual compute backends (PyTorch & lazy TensorFlow)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from biocrrl.backends import (
    BackendFactory,
    BackendParityReport,
    PyTorchBackend,
    canonicalize_csr_arrays,
    run_backend_parity_check,
)
from biocrrl.core.contracts import PlasticEdgeIndexMap
from biocrrl.core.exceptions import BackendParityError
from biocrrl.core.protocols import ComputeBackend

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pytorch_backend_does_not_load_tensorflow_in_subprocess() -> None:
    """Importing biocrrl.backends and creating PyTorchBackend must never load TensorFlow."""
    code = (
        "import sys\n"
        "import biocrrl.backends\n"
        "from biocrrl.backends import BackendFactory\n"
        "b = BackendFactory.create('pytorch', device='cpu')\n"
        "assert b.name == 'pytorch'\n"
        "assert 'tensorflow' not in sys.modules, 'TensorFlow unexpectedly loaded'\n"
        "assert 'keras' not in sys.modules, 'Keras unexpectedly loaded'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_compute_backend_protocols_and_basic_tensors() -> None:
    """Both PyTorchBackend and TensorFlowBackend satisfy ComputeBackend protocol."""
    pt = BackendFactory.create("pytorch", device="cpu")
    tf_b = BackendFactory.create("tensorflow", device="cpu")

    assert isinstance(pt, PyTorchBackend)
    assert isinstance(pt, ComputeBackend)
    assert isinstance(tf_b, ComputeBackend)
    assert pt.name == "pytorch"
    assert pt.device_name == "cpu"
    assert tf_b.name == "tensorflow"
    assert tf_b.device_name == "cpu"

    z_pt = pt.zeros((4, 3), dtype="float32")
    z_tf = tf_b.zeros((4, 3), dtype="float32")
    np.testing.assert_allclose(pt.to_numpy(z_pt), np.zeros((4, 3), dtype=np.float32))
    np.testing.assert_allclose(tf_b.to_numpy(z_tf), np.zeros((4, 3), dtype=np.float32))

    arr = np.array([[1.5, -2.0], [0.25, 3.0]], dtype=np.float32)
    np.testing.assert_allclose(pt.to_numpy(pt.to_tensor(arr, "float32")), arr)
    np.testing.assert_allclose(tf_b.to_numpy(tf_b.to_tensor(arr, "float32")), arr)


def test_unsorted_csr_canonicalization_and_spmm_parity() -> None:
    """Unsorted CSR rows canonicalize identically across PyTorch CSR and TF SparseTensor."""
    # Row 0 has unsorted cols [3, 1, 0]; Row 2 has unsorted cols [2, 0]
    crow = np.array([0, 3, 4, 6, 6], dtype=np.int64)
    col = np.array([3, 1, 0, 2, 2, 0], dtype=np.int64)
    vals = np.array([0.4, -0.2, 0.7, 0.5, -0.3, 0.8], dtype=np.float64)
    shape = (4, 4)

    crow_c, col_c, vals_c = canonicalize_csr_arrays(crow, col, vals, shape)
    assert crow_c.dtype == np.int32
    assert col_c.dtype == np.int32
    assert vals_c.dtype == np.float32
    np.testing.assert_array_equal(col_c, np.array([0, 1, 3, 2, 0, 2], dtype=np.int32))
    np.testing.assert_allclose(
        vals_c, np.array([0.7, -0.2, 0.4, 0.5, 0.8, -0.3], dtype=np.float32)
    )

    pt = BackendFactory.create("pytorch", device="cpu")
    tf_b = BackendFactory.create("tensorflow", device="cpu")
    w_pt = pt.build_sparse_csr(crow, col, vals, shape)
    w_tf = tf_b.build_sparse_csr(crow, col, vals, shape)

    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((4, 5)).astype(np.float32)
    y_pt = pt.to_numpy(pt.spmm(w_pt, pt.to_tensor(x_np, "float32")))
    y_tf = tf_b.to_numpy(tf_b.spmm(w_tf, tf_b.to_tensor(x_np, "float32")))
    assert float(np.max(np.abs(y_pt - y_tf))) < 1e-6

    with pytest.raises(ValueError, match="Duplicate column"):
        canonicalize_csr_arrays(
            np.array([0, 2], dtype=np.int32),
            np.array([1, 1], dtype=np.int32),
            np.array([0.5, 0.5], dtype=np.float32),
            (1, 3),
        )


def test_reservoir_step_activations_and_dale_cow_bounds() -> None:
    """Verify tanh/rate rollouts, CoW isolation, Dale sign preservation, and kappa_max bound."""
    pt = BackendFactory.create("pytorch", device="cpu")
    tf_b = BackendFactory.create("tensorflow", device="cpu")

    crow = np.array([0, 2, 4, 6], dtype=np.int32)
    col = np.array([0, 1, 1, 2, 0, 2], dtype=np.int32)
    # Mix of excitatory (+1) and inhibitory (-1) presynaptic columns
    pre_signs = np.array([1.0, -1.0, 1.0], dtype=np.float32)
    vals = np.array([0.3, -0.4, -0.25, 0.35, 0.2, 0.3], dtype=np.float32)
    shape = (3, 3)

    w_pt = pt.build_sparse_csr(crow, col, vals, shape)
    w_tf = tf_b.build_sparse_csr(crow, col, vals, shape)

    rng = np.random.default_rng(123)
    x0 = rng.standard_normal((3, 4)).astype(np.float32)
    u0 = rng.standard_normal((3, 4)).astype(np.float32)
    n0 = 1e-3 * rng.standard_normal((3, 4)).astype(np.float32)

    for act in ("tanh", "rate"):
        out_pt = pt.to_numpy(
            pt.reservoir_step(
                w_pt,
                pt.to_tensor(x0, "float32"),
                pt.to_tensor(u0, "float32"),
                alpha=0.5,
                activation=act,
                bias=0.1,
                noise_nb=pt.to_tensor(n0, "float32"),
            )
        )
        out_tf = tf_b.to_numpy(
            tf_b.reservoir_step(
                w_tf,
                tf_b.to_tensor(x0, "float32"),
                tf_b.to_tensor(u0, "float32"),
                alpha=0.5,
                activation=act,
                bias=0.1,
                noise_nb=tf_b.to_tensor(n0, "float32"),
            )
        )
        assert float(np.max(np.abs(out_pt - out_tf))) < 1e-6

    # Plastic edges: include both excitatory and inhibitory edges
    plastic_idx = np.array([0, 1, 3, 5], dtype=np.int64)
    post_row = np.array([0, 0, 1, 2], dtype=np.int64)
    pre_col = np.array([0, 1, 2, 2], dtype=np.int64)
    w_static_sq = np.array([0.0, 0.25**2, 0.2**2], dtype=np.float32)
    w_0_norms = np.array(
        [
            np.sqrt(0.3**2 + 0.4**2),
            np.sqrt(0.25**2 + 0.35**2),
            np.sqrt(0.2**2 + 0.3**2),
        ],
        dtype=np.float32,
    )
    pmap = PlasticEdgeIndexMap(
        csr_val_idx=torch.from_numpy(plastic_idx),
        post_row_idx=torch.from_numpy(post_row),
        pre_col_idx=torch.from_numpy(pre_col),
        unique_post_neurons=torch.tensor([0, 1, 2], dtype=torch.int64),
        w_static_row_norm_sq=torch.from_numpy(w_static_sq),
    )

    cow_pt, p_pt = pt.clone_sparse_with_cow(w_pt, pmap)
    cow_tf, p_tf = tf_b.clone_sparse_with_cow(w_tf, pmap)

    w_init_p = vals[plastic_idx]
    signs_p = pre_signs[pre_col]
    # Drive large positive & negative eligibility updates to stress Dale & kappa_max clamping
    elig = np.array([25.0, 25.0, -25.0, -25.0], dtype=np.float32)
    kappa_max = 3.0

    p_pt_new = pt.cow_plastic_update(
        p_pt, w_init_p, signs_p, elig, 1.0, pmap, w_0_norms, eta=0.5, kappa_max=kappa_max
    )
    p_tf_new = tf_b.cow_plastic_update(
        p_tf, w_init_p, signs_p, elig, 1.0, pmap, w_0_norms, eta=0.5, kappa_max=kappa_max
    )

    p_pt_np = pt.to_numpy(p_pt_new)
    p_tf_np = tf_b.to_numpy(p_tf_new)
    assert float(np.max(np.abs(p_pt_np - p_tf_np))) < 1e-6
    # Dale signs must never flip and |W| <= kappa_max * |W_init|
    assert np.all(signs_p * p_pt_np >= 0.0)
    assert np.all(np.abs(p_pt_np) <= kappa_max * np.abs(w_init_p) + 1e-6)

    cow_pt = pt.update_cow_values(cow_pt, pmap, p_pt_new)
    cow_tf = tf_b.update_cow_values(cow_tf, pmap, p_tf_new)
    # Original base_sparse must remain untouched (CoW isolation)
    np.testing.assert_allclose(pt.to_numpy(w_pt.values()), vals)
    np.testing.assert_allclose(tf_b.to_numpy(w_tf.values), vals)

    y_cow_pt = pt.to_numpy(pt.spmm(cow_pt, pt.to_tensor(x0, "float32")))
    y_cow_tf = tf_b.to_numpy(tf_b.spmm(cow_tf, tf_b.to_tensor(x0, "float32")))
    assert float(np.max(np.abs(y_cow_pt - y_cow_tf))) < 1e-6


def test_run_backend_parity_check_cpu_and_optional_cuda() -> None:
    """Full end-to-end parity report passes < 1e-5 on CPU and CUDA (when available)."""
    report = run_backend_parity_check(
        n_neurons=256, density=0.08, batch_size=8, n_steps=25, seed=42, tol=1e-5, strict=True
    )
    assert isinstance(report, BackendParityReport)
    assert report.passed
    assert report.spmm_max_abs_diff < 1e-5
    assert report.trajectory_max_abs_diff < 1e-5
    assert report.cow_plastic_max_abs_diff < 1e-5
    assert report.cow_spmm_max_abs_diff < 1e-5

    with pytest.raises(BackendParityError):
        run_backend_parity_check(
            n_neurons=32, density=0.1, batch_size=4, n_steps=5, seed=7, tol=0.0, strict=True
        )

    if torch.cuda.is_available():
        cuda_report = run_backend_parity_check(
            n_neurons=256,
            density=0.08,
            batch_size=8,
            n_steps=25,
            seed=42,
            tol=1e-5,
            pytorch_device="cuda",
            strict=True,
        )
        assert cuda_report.passed
