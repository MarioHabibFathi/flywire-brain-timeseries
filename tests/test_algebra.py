"""Tier 1C algebraic, projection, pooling, RLS, and calibration unit tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from biocrrl.core.assertions import assert_fp64_psd, assert_readout_orientation
from biocrrl.readouts import (
    BlockTargetedOSNAP,
    ColumnChunkedDualRidge,
    IdentityProjector,
    PrecisionStabilisedRLS,
    ProjectionFactory,
    SequencePoolAccumulator,
    StandardOSNAP,
    StreamingPrimalRidge,
    TemperatureCalibrator,
    compute_balanced_omega_weights,
    compute_multiscale_indices_0based,
    compute_prefix_index_0based,
    pool_prefix_trajectory,
    pool_sequence_trajectory,
)


@pytest.mark.parametrize(
    ("n_samples", "d_feat", "d_out"),
    [
        (60, 200, 4),   # Underdetermined: M < D_h
        (100, 100, 3),  # Square: M == D_h
        (250, 80, 5),   # Overdetermined: M > D_h
    ],
)
def test_dual_primal_equivalence_all_aspect_ratios(
    n_samples: int,
    d_feat: int,
    d_out: int,
) -> None:
    """ColumnChunkedDualRidge(force_dual=True) matches StreamingPrimalRidge < 1e-10."""
    rng = np.random.default_rng(100 + n_samples + d_feat)
    X = rng.standard_normal((n_samples, d_feat)) + 2.5
    Y = rng.standard_normal((n_samples, d_out)) - 0.75

    dual = ColumnChunkedDualRidge(lambda0=1e-4, chunk_cols=37, force_dual=True).fit(X, Y)
    primal = StreamingPrimalRidge(lambda0=1e-4).fit(X, Y, chunk_rows=29)

    assert_readout_orientation(dual.weights, d_out, d_feat, name="W_dual")
    assert_readout_orientation(primal.weights, d_out, d_feat, name="W_primal")
    assert np.max(np.abs(dual.weights - primal.weights)) < 1e-10
    assert np.max(np.abs(dual.bias - primal.bias)) < 1e-10
    assert abs(dual.effective_lambda_ - float(primal.effective_lambda_)) < 1e-12
    assert np.max(np.abs(dual.predict_raw(X[:16]) - primal.predict_raw(X[:16]))) < 1e-10
    assert np.max(np.abs(dual.predict_proba(X[:16]) - primal.predict_proba(X[:16]))) < 1e-10


def test_omega_weighted_dual_primal_and_float16_shifted_gram_psd() -> None:
    """Balanced Omega weights (<1e-10) and shifted float16 rate features (PSD) hold."""
    rng = np.random.default_rng(77)
    n_pos, n_neg, d_feat = 20, 200, 140
    n_samples = n_pos + n_neg
    y_cls = np.array([1] * n_pos + [0] * n_neg, dtype=np.int64)
    Y_onehot = np.eye(2, dtype=np.float64)[y_cls]

    omega = compute_balanced_omega_weights(y_cls)
    assert np.isclose(np.mean(omega), 1.0)
    assert np.isclose(omega[0] / omega[-1], float(n_neg) / float(n_pos))

    X_f64 = rng.standard_normal((n_samples, d_feat)) + 1.5
    dual_w = ColumnChunkedDualRidge(lambda0=1e-4, chunk_cols=31, force_dual=True).fit(
        X_f64, Y_onehot, sample_weights=omega
    )
    primal_w = StreamingPrimalRidge(lambda0=1e-4).fit(
        X_f64, Y_onehot, sample_weights=omega, chunk_rows=45
    )
    assert np.max(np.abs(dual_w.weights - primal_w.weights)) < 1e-10
    assert np.max(np.abs(dual_w.bias - primal_w.bias)) < 1e-10

    # Non-negative float16 rate features shifted by +50.0 (catastrophic cancellation stress test).
    X_f16 = (np.abs(rng.standard_normal((n_samples, d_feat))) + 50.0).astype(np.float16)
    dual_f16 = ColumnChunkedDualRidge(lambda0=1e-4, chunk_cols=31, force_dual=True).fit(
        X_f16, Y_onehot, sample_weights=omega
    )
    primal_f16 = StreamingPrimalRidge(lambda0=1e-4).fit(
        X_f16, Y_onehot, sample_weights=omega, chunk_rows=45
    )
    assert dual_f16.gram_matrix_ is not None
    assert_fp64_psd(dual_f16.gram_matrix_, tol=-1e-6, name="K_tilde_f16")
    assert np.max(np.abs(dual_f16.weights - primal_f16.weights)) < 1e-10
    assert np.allclose(dual_f16.bias, primal_f16.bias, atol=1e-9, rtol=1e-10)


def test_identity_and_standard_osnap_properties() -> None:
    """Verify IdentityProjector and StandardOSNAP exact degree, 0% blind cols, torch/np parity."""
    ident = ProjectionFactory.create(n_neurons=128, d_proj=512)
    assert isinstance(ident, IdentityProjector)
    x_small = torch.randn(128, 7, dtype=torch.float32)
    assert ident.project_nb(x_small) is x_small

    op = StandardOSNAP(n_neurons=5000, d_proj=512, k_proj=4, seed=42)
    assert op.d_proj == 512
    nnz_per_col = np.diff(op.phi_scipy.tocsc().indptr)
    assert np.all(nnz_per_col == 4)

    col_l2 = np.sqrt(op.phi_scipy.power(2).sum(axis=0)).A1
    assert np.allclose(col_l2, 1.0, atol=1e-6)

    rng = np.random.default_rng(11)
    x_np = rng.standard_normal((5000, 12)).astype(np.float32)
    y_np = op.project_nb(x_np)
    y_torch = op.project_nb(torch.from_numpy(x_np)).numpy()
    assert y_np.shape == (512, 12)
    assert np.max(np.abs(y_np - y_torch)) < 1e-6


def test_block_targeted_osnap_and_factory_parity() -> None:
    """Verify BlockTargetedOSNAP plastic/global split, 0% blind cols, and RQ3 parity."""
    targets = np.arange(160, dtype=np.int32)
    op = BlockTargetedOSNAP(n_neurons=5000, target_indices=targets, d_proj=512, k_proj=4, seed=42)
    assert op.d_plastic == 160  # All targets fit in half of d_proj (v14.3 §6.1).
    assert op.d_global == 352
    assert BlockTargetedOSNAP(5000, np.arange(400), d_proj=512, seed=42).d_plastic == 256
    assert op.d_proj == 512

    col_l2 = np.sqrt(op.phi_scipy.power(2).sum(axis=0)).A1
    assert np.allclose(col_l2, 1.0, atol=1e-6)

    rng = np.random.default_rng(23)
    x_nb = rng.standard_normal((5000, 9)).astype(np.float32)
    y_nb = op.project_nb(x_nb)
    assert np.array_equal(y_nb[:160], x_nb[:160])

    op1 = ProjectionFactory.create(
        n_neurons=5000, d_proj=512, k_proj=4, plastic_set="kc_mbon", target_indices=targets, seed=42
    )
    ProjectionFactory._CACHE.clear()
    op2 = ProjectionFactory.create(
        n_neurons=5000, d_proj=512, k_proj=4, plastic_set="kc_mbon", target_indices=targets, seed=42
    )
    assert op1.parity_key == op2.parity_key
    assert np.array_equal(op1.phi_scipy.indptr, op2.phi_scipy.indptr)
    assert np.array_equal(op1.phi_scipy.indices, op2.phi_scipy.indices)
    assert np.array_equal(op1.phi_scipy.data, op2.phi_scipy.data)


def test_pooling_ignores_padded_and_washout_and_prefix_accesses_early_steps() -> None:
    """Verify post-washout pooling ignores garbage padding and prefix pooling accesses <= T_wash."""
    lengths = np.array([3, 12, 25], dtype=np.int32)
    washouts = np.array([1, 3, 5], dtype=np.int32)
    t_max, n_feat, batch = 30, 6, 3

    idx_ms = compute_multiscale_indices_0based(lengths, washouts)
    assert np.array_equal(idx_ms[0], np.array([1, 1, 2, 2], dtype=np.int32))
    assert np.array_equal(idx_ms[1], np.array([5, 7, 9, 11], dtype=np.int32))
    assert np.array_equal(idx_ms[2], np.array([9, 14, 19, 24], dtype=np.int32))

    rng = np.random.default_rng(5)
    traj = rng.standard_normal((t_max, n_feat, batch)).astype(np.float32)
    clean_traj = traj.copy()
    for b in range(batch):
        traj[lengths[b] :, :, b] = 1e6
        traj[: washouts[b], :, b] = -1e6

    for mode in ("multiscale", "mean", "terminal"):
        pooled_dirty = pool_sequence_trajectory(traj, lengths, washouts, mode=mode)
        pooled_clean = pool_sequence_trajectory(clean_traj, lengths, washouts, mode=mode)
        assert np.allclose(pooled_dirty, pooled_clean, atol=1e-6)
        assert np.isfinite(pooled_dirty).all()

    acc = SequencePoolAccumulator(n_feat, lengths, washouts, mode="mean")
    for t in range(t_max):
        acc.observe_step(t, torch.from_numpy(traj[t]))
    expected_mean = np.stack(
        [clean_traj[washouts[b] : lengths[b], :, b].mean(axis=0) for b in range(batch)], axis=0
    )
    assert np.allclose(acc.finalize(), expected_mean, atol=1e-6)

    # Prefix pooling at 10% directly accesses steps <= T_wash without washout exclusion.
    pref_lengths = np.array([20, 40], dtype=np.int32)
    pref_idx = compute_prefix_index_0based(pref_lengths, prefix_fraction=0.10)
    assert np.array_equal(pref_idx, np.array([1, 3], dtype=np.int32))
    pref_traj = rng.standard_normal((40, n_feat, 2)).astype(np.float32)
    pref_out = pool_prefix_trajectory(pref_traj, pref_lengths, prefix_fraction=0.10)
    assert np.allclose(pref_out[0], pref_traj[1, :, 0])
    assert np.allclose(pref_out[1], pref_traj[3, :, 1])


def test_rls_batch_equivalence_at_lambda_one() -> None:
    """At lambda_rls=1.0, RLS matches StreamingPrimalRidge <1e-10 and augmented Ridge <1e-12."""
    rng = np.random.default_rng(31)
    n_samples, d_feat, d_out, lam = 500, 24, 3, 1e-2
    Z = rng.standard_normal((n_samples, d_feat))
    Y = rng.standard_normal((n_samples, d_out)) + 0.5

    rls = PrecisionStabilisedRLS(
        d_feat=d_feat,
        d_out=d_out,
        lambda_rls=1.0,
        lambda_reg=lam,
        bias_reg=1e-8,
        cholesky_refresh_interval=50,
    )
    preds_pre = rls.update_batch(Z, Y)
    assert preds_pre.shape == (n_samples, d_out)

    primal = StreamingPrimalRidge(fixed_lambda=lam).fit(Z, Y)
    assert np.max(np.abs(rls.weights - primal.weights)) < 1e-10
    assert np.max(np.abs(rls.bias - primal.bias)) < 1e-10

    # Exact augmented closed-form Ridge check (< 1e-12)
    Z_aug = np.hstack([Z, np.ones((n_samples, 1), dtype=np.float64)])
    reg = np.full(d_feat + 1, lam, dtype=np.float64)
    reg[-1] = 1e-8
    theta_exact = np.linalg.solve(Z_aug.T @ Z_aug + np.diag(reg), Z_aug.T @ Y).T
    assert np.max(np.abs(rls.state.theta.numpy() - theta_exact)) < 1e-12


def test_rls_50000_step_rank_deficient_windup_free() -> None:
    """50,000 rank-deficient steps must show zero windup (||P_cov||_2 <= 100.0)."""
    rng = np.random.default_rng(99)
    n_steps, d_feat, d_out = 50_000, 64, 2
    Z = np.zeros((n_steps, d_feat), dtype=np.float64)
    Z[:, :10] = rng.standard_normal((n_steps, 10))
    Y = Z[:, :2] @ np.array([[1.5, -0.5], [0.3, 2.0]], dtype=np.float64) + 0.1

    rls = PrecisionStabilisedRLS(
        d_feat=d_feat,
        d_out=d_out,
        lambda_rls=0.995,
        lambda_reg=1e-2,
        bias_reg=1e-8,
        cholesky_refresh_interval=50,
    )
    assert not hasattr(rls.state, "reset_sequence")
    assert rls.state.P_cov.dtype == torch.float64

    rls.fit_warmup_scaler(Z[:200])
    preds = rls.update_batch(Z, Y)
    assert np.isfinite(preds).all()

    P_np = rls.state.P_cov.numpy()
    R_np = rls.state.R_prec.numpy()
    theta_np = rls.state.theta.numpy()
    assert np.isfinite(P_np).all() and np.isfinite(R_np).all() and np.isfinite(theta_np).all()
    assert np.linalg.norm(P_np, ord=2) <= 100.0 + 1e-6


def test_temperature_calibrator_improves_nll_and_handles_edge_cases() -> None:
    """TemperatureCalibrator improves NLL over beta=1.0 and falls back on edge cases."""
    rng = np.random.default_rng(17)
    n_samples, n_classes = 300, 4
    y_true = rng.integers(0, n_classes, size=n_samples)
    logits = rng.normal(scale=0.05, size=(n_samples, n_classes))
    logits[np.arange(n_samples), y_true] += 0.25

    cal = TemperatureCalibrator(default_beta=10.0)
    beta_hat = cal.fit(logits, y_true)
    assert beta_hat > 1.5

    def _nll(probs: np.ndarray, y: np.ndarray) -> float:
        return -float(np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))))

    uncal_probs = TemperatureCalibrator(default_beta=1.0).predict_proba(logits)
    cal_probs = cal.predict_proba(logits)
    assert _nll(cal_probs, y_true) < _nll(uncal_probs, y_true)

    # Edge cases: singleton & 1-class fallback to default_beta=10.0
    cal_single = TemperatureCalibrator(default_beta=10.0)
    assert cal_single.fit(logits[:1], y_true[:1]) == 10.0
    assert cal_single.fit(logits[:20], np.zeros(20, dtype=np.int64)) == 10.0
