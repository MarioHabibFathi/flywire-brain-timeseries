"""Unit tests for Tier 1A preprocessing (normalisation, batching, splitting)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from biocrrl.preprocessing import (
    ForecastStandardScaler,
    SplitPlan,
    causal_normalise_series,
    collate_padded_batch,
    compute_safe_washout,
    impute_missing_temporal,
    iter_padded_batches,
    normalize_input_collection,
    resolve_inner_cv_splits,
    resolve_ppo_holdout_split,
    resolve_s5_crossfit_splits,
    znormalise_series,
)


def test_normalize_input_collection_shapes_and_errors() -> None:
    arr3 = np.ones((4, 3, 10), dtype=np.float32)
    out3 = normalize_input_collection(arr3)
    assert len(out3) == 4 and all(x.shape == (3, 10) for x in out3)

    arr2 = np.ones((5, 8), dtype=np.float32)
    out2 = normalize_input_collection(arr2)
    assert len(out2) == 5 and all(x.shape == (1, 8) for x in out2)

    seq1d = [np.arange(5), np.arange(9)]
    out_seq1d = normalize_input_collection(seq1d)
    assert [x.shape for x in out_seq1d] == [(1, 5), (1, 9)]

    with pytest.raises(ValueError):
        normalize_input_collection([])
    with pytest.raises(ValueError):
        normalize_input_collection([np.zeros((2, 5)), np.zeros((3, 5))])
    with pytest.raises(ValueError):
        normalize_input_collection([np.zeros((2, 0))])


def test_znormalise_series_3d_no_cross_contamination_and_varlen() -> None:
    # Distinct channel scales and case offsets; axis=-1 must isolate each (i, d)
    rng = np.random.default_rng(123)
    t_len = 64
    base = rng.normal(size=(3, 4, t_len))
    offsets = np.array([0.0, 1000.0, -500.0, 42.0])[None, :, None]
    scales = np.array([1.0, 100.0, 0.01, 25.0])[None, :, None]
    case_offsets = np.array([0.0, 10000.0, -9999.0])[:, None, None]
    X = base * scales + offsets + case_offsets

    z = znormalise_series(X)
    assert isinstance(z, np.ndarray)
    assert z.dtype == np.float32
    assert z.shape == X.shape

    for i in range(X.shape[0]):
        for d in range(X.shape[1]):
            np.testing.assert_allclose(z[i, d].mean(), 0.0, atol=1e-5)
            np.testing.assert_allclose(z[i, d].std(ddof=0), 1.0, atol=1e-4)

    # Verify changing case 1 or channel 1 does not affect case 0, channel 0
    X_mod = X.copy()
    X_mod[0, 1, :] *= 1e5
    X_mod[1, 0, :] += 1e6
    z_mod = znormalise_series(X_mod)
    np.testing.assert_allclose(z_mod[0, 0], z[0, 0], atol=1e-7)

    # 2D (M, T) promotes to (M, 1, T)
    z2 = znormalise_series(np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]]))
    assert isinstance(z2, np.ndarray) and z2.shape == (2, 1, 4)
    np.testing.assert_allclose(z2[0, 0], z2[1, 0], atol=1e-6)

    # Variable-length list preservation
    var_x = [np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]), np.array([[4.0, 8.0, 12.0, 16.0], [1.0, 1.0, 1.0, 1.0]])]
    z_var = znormalise_series(var_x)
    assert isinstance(z_var, list)
    assert [a.shape for a in z_var] == [(2, 3), (2, 4)]
    assert all(a.dtype == np.float32 for a in z_var)
    np.testing.assert_allclose(z_var[1][1], np.zeros(4, dtype=np.float32), atol=1e-7)


def test_impute_missing_temporal_and_mask_exemption() -> None:
    # Leading NaN, interior NaNs, trailing inf, and 100% NaN channel
    X = np.array(
        [
            [
                [np.nan, 2.0, np.nan, 6.0, np.inf],
                [np.nan, np.nan, np.nan, np.nan, np.nan],
            ],
            [
                [10.0, np.nan, np.nan, 40.0, 50.0],
                [1.0, 2.0, 3.0, 4.0, 5.0],
            ],
        ],
        dtype=np.float64,
    )

    X_imp, channel_is_mask = impute_missing_temporal(X, append_observed_mask=True)
    assert isinstance(X_imp, np.ndarray)
    assert X_imp.shape == (2, 4, 5)
    assert channel_is_mask is not None
    assert channel_is_mask.tolist() == [False, False, True, True]

    # Case 0, ch 0: leading=2.0, interp(2->6)=4.0, trailing=6.0
    np.testing.assert_allclose(X_imp[0, 0], [2.0, 2.0, 4.0, 6.0, 6.0])
    # Case 0, ch 1 (100% NaN): all 0.0
    np.testing.assert_allclose(X_imp[0, 1], np.zeros(5))
    # Case 1, ch 0: interp(10->40 at idx 0..3) -> 10, 20, 30, 40, 50
    np.testing.assert_allclose(X_imp[1, 0], [10.0, 20.0, 30.0, 40.0, 50.0])

    # Binary masks match original finiteness
    expected_m00 = [0.0, 1.0, 0.0, 1.0, 0.0]
    expected_m01 = [0.0, 0.0, 0.0, 0.0, 0.0]
    expected_m10 = [1.0, 0.0, 0.0, 1.0, 1.0]
    expected_m11 = [1.0, 1.0, 1.0, 1.0, 1.0]
    np.testing.assert_array_equal(X_imp[0, 2], expected_m00)
    np.testing.assert_array_equal(X_imp[0, 3], expected_m01)
    np.testing.assert_array_equal(X_imp[1, 2], expected_m10)
    np.testing.assert_array_equal(X_imp[1, 3], expected_m11)

    # Z-normalisation must leave appended mask channels completely untouched
    X_norm = znormalise_series(X_imp, channel_is_mask=channel_is_mask)
    assert isinstance(X_norm, np.ndarray) and X_norm.dtype == np.float32
    np.testing.assert_array_equal(X_norm[0, 2], np.array(expected_m00, dtype=np.float32))
    np.testing.assert_array_equal(X_norm[0, 3], np.array(expected_m01, dtype=np.float32))
    np.testing.assert_array_equal(X_norm[1, 2], np.array(expected_m10, dtype=np.float32))
    np.testing.assert_array_equal(X_norm[1, 3], np.array(expected_m11, dtype=np.float32))
    np.testing.assert_allclose(X_norm[1, 0].mean(), 0.0, atol=1e-6)
    np.testing.assert_allclose(X_norm[1, 0].std(ddof=0), 1.0, atol=1e-5)

    # Variable-length sequence preserves list output
    var_imp, var_mask = impute_missing_temporal(
        [np.array([[1.0, np.nan, 3.0]]), np.array([[np.nan, 5.0, np.nan, 9.0]])],
        append_observed_mask=False,
    )
    assert isinstance(var_imp, list)
    assert var_mask is not None and var_mask.tolist() == [False]
    np.testing.assert_allclose(var_imp[0][0], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(var_imp[1][0], [5.0, 5.0, 7.0, 9.0])


def _reference_causal(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Literal per-step definition of causal normalisation for one (T,) channel."""
    washout, out = int(compute_safe_washout(x.size)), np.zeros(x.size)
    for t in range(x.size):
        window, past = x[: max(t, washout) + 1], x[: t + 1]
        window, past = window[np.isfinite(window)], past[np.isfinite(past)]
        if past.size:
            out[t] = (past[-1] - window.mean()) / (window.std() + eps)
    return out


def test_causal_normalise_matches_definition_and_ignores_the_future() -> None:
    rng = np.random.default_rng(3)
    for t_len in (*range(1, 10), 25, 120):
        X = rng.normal(5.0, 3.0, size=(4, 3, t_len))
        X[rng.random(X.shape) < 0.25] = np.nan
        X[0, 0], X[1, 1, : t_len // 2 + 1] = np.nan, np.nan  # all-NaN channel; leading gap longer than the washout
        items, mask = causal_normalise_series(X, append_observed_mask=True)
        assert mask.tolist() == [False] * 3 + [True] * 3
        for i, item in enumerate(items):
            assert item.dtype == np.float32 and item.shape == (6, t_len)
            np.testing.assert_array_equal(item[3:], np.isfinite(X[i]).astype(np.float32))
            for d in range(3):
                np.testing.assert_allclose(item[d], _reference_causal(X[i, d]), atol=1e-5)
        for t in range(int(compute_safe_washout(t_len)), t_len - 1):
            X_future = X.copy()
            X_future[..., t + 1 :] = rng.choice([np.nan, 1e6, -50.0], size=X_future[..., t + 1 :].shape)
            changed, _ = causal_normalise_series(X_future, append_observed_mask=True)
            assert all(np.array_equal(a[:, : t + 1], b[:, : t + 1]) for a, b in zip(items, changed, strict=True))


def test_causal_normalise_constant_prefix_and_large_offsets() -> None:
    for t_len in (*range(1, 10), 60):
        constant, _ = causal_normalise_series(np.full((1, t_len), 0.1))
        np.testing.assert_array_equal(constant[0], 0.0)

    jump = np.full(100, 7.3)
    jump[60:] = 1e4
    z_jump = causal_normalise_series(jump[None, :])[0][0][0]
    assert np.isfinite(z_jump).all() and np.abs(z_jump).max() <= np.sqrt(100.0)
    np.testing.assert_array_equal(z_jump[:60], 0.0)
    assert z_jump[60] == pytest.approx(np.sqrt(60.0), rel=1e-5)  # largest value the bound allows

    noise = np.random.default_rng(0).integers(-4, 5, size=(2, 400)).astype(np.float64)  # exactly representable at 1e8
    centred, shifted = causal_normalise_series(noise)[0], causal_normalise_series(noise + 1e8)[0]
    for a, b in zip(centred, shifted, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6)

    # A series its authors already z-normalised over the full length gives the same result as the raw one,
    # so the future mean and std embedded in such files do not reach the policy.
    raw = np.random.default_rng(1).normal(20.0, 7.0, size=(3, 80)).cumsum(axis=1)
    for a, b in zip(causal_normalise_series(raw)[0], causal_normalise_series(np.asarray(znormalise_series(raw), dtype=np.float64))[0], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4)

    items, mask = causal_normalise_series([np.arange(5.0), np.arange(30.0)])
    assert [a.shape for a in items] == [(1, 5), (1, 30)] and mask.tolist() == [False]


def test_forecast_standard_scaler_fit_train_and_inverse() -> None:
    rng = np.random.default_rng(7)
    train = rng.normal(loc=50.0, scale=12.0, size=(3, 120))
    # Channel 2 is a binary mask channel
    train[2, :] = (rng.uniform(size=120) > 0.5).astype(np.float64)
    test = rng.normal(loc=65.0, scale=20.0, size=(3, 40))
    test[2, :] = (rng.uniform(size=40) > 0.5).astype(np.float64)

    mask = np.array([False, False, True])
    scaler = ForecastStandardScaler().fit(train, channel_is_mask=mask)
    train_scaled = scaler.transform(train)
    test_scaled = scaler.transform(test)
    assert isinstance(train_scaled, np.ndarray) and isinstance(test_scaled, np.ndarray)

    # Mask channel unchanged; train non-mask channels ~ N(0, 1)
    np.testing.assert_array_equal(train_scaled[2], train[2])
    np.testing.assert_array_equal(test_scaled[2], test[2])
    np.testing.assert_allclose(train_scaled[:2].mean(axis=1), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(train_scaled[:2].std(axis=1, ddof=0), [1.0, 1.0], atol=1e-7)

    # Exact inverse recovery
    np.testing.assert_allclose(scaler.inverse_transform(train_scaled), train, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaler.inverse_transform(test_scaled), test, rtol=1e-12, atol=1e-12)

    # 2D (T, D) helper convenience
    train_td = train.T
    scaler_td = ForecastStandardScaler().fit_2d_td(train_td, channel_is_mask=mask)
    td_scaled = scaler_td.transform_2d_td(test.T)
    np.testing.assert_allclose(scaler_td.inverse_transform_2d_td(td_scaled), test.T, rtol=1e-12, atol=1e-12)


def test_compute_safe_washout_piecewise() -> None:
    expected = {
        1: 0,
        2: 0,
        3: 0,
        4: 0,
        5: 1,
        8: 4,
        9: 5,
        15: 5,
        24: 5,
        96: 9,
        150: 15,
        500: 50,
        1000: 50,
    }
    for t_len, exp_w in expected.items():
        w = compute_safe_washout(t_len)
        assert w == exp_w
        assert t_len - w >= 1

    arr_in = np.array(list(expected.keys()), dtype=np.int32)
    arr_out = compute_safe_washout(arr_in)
    assert isinstance(arr_out, np.ndarray)
    np.testing.assert_array_equal(arr_out, np.array(list(expected.values()), dtype=np.int32))
    assert np.all(arr_in - arr_out >= 1)

    t_in = torch.tensor(list(expected.keys()), dtype=torch.int32)
    t_out = compute_safe_washout(t_in)
    assert isinstance(t_out, torch.Tensor)
    assert torch.equal(t_out, torch.tensor(list(expected.values()), dtype=torch.int32))

    with pytest.raises(ValueError):
        compute_safe_washout(0)


def test_collate_and_iter_padded_batches() -> None:
    seqs = [
        np.arange(1, 7, dtype=np.float32).reshape(2, 3),  # D=2, T=3
        np.arange(1, 13, dtype=np.float32).reshape(2, 6),  # D=2, T=6
        np.arange(1, 5, dtype=np.float32).reshape(2, 2),  # D=2, T=2
    ]
    batch = collate_padded_batch(seqs, seq_ids=[10, 20, 30])
    assert batch.u.shape == (6, 2, 3)
    assert batch.u.dtype == torch.float32
    assert batch.u.is_contiguous()
    for t in range(batch.u.shape[0]):
        assert batch.u[t].is_contiguous()

    assert batch.lengths.tolist() == [3, 6, 2]
    assert batch.washouts.tolist() == [0, 2, 0]
    assert batch.t_eff.tolist() == [3, 4, 2]
    assert batch.seq_ids.tolist() == [10, 20, 30]

    # Verify right zero-padding beyond T_i
    assert torch.all(batch.u[3:, :, 0] == 0.0)
    assert torch.all(batch.u[2:, :, 2] == 0.0)
    assert torch.equal(batch.u[:3, :, 0], torch.from_numpy(seqs[0].T))

    # iter_padded_batches shuffles deterministically and covers all seq_ids
    rng = np.random.default_rng(99)
    batches = list(iter_padded_batches(seqs, batch_size=2, shuffle=True, rng=rng))
    assert len(batches) == 2
    assert batches[0].u.shape[2] == 2 and batches[1].u.shape[2] == 1
    seen_ids = sorted(int(i) for b in batches for i in b.seq_ids.tolist())
    assert seen_ids == [0, 1, 2]


def test_splitting_normal_pig_and_fungi() -> None:
    # Normal balanced dataset: M=60, C=3, min_mc=20
    y_norm = np.repeat(np.arange(3), 20)
    inner = resolve_inner_cv_splits(y_norm, seed=42)
    assert isinstance(inner, SplitPlan)
    assert inner.mode == "stratified_kfold" and inner.n_splits == 5
    assert len(inner.folds) == 5

    s5_norm = resolve_s5_crossfit_splits(y_norm, seed=42)
    assert s5_norm.mode == "stratified_kfold" and s5_norm.n_splits == 5

    tr, va, reason = resolve_ppo_holdout_split(y_norm, seed=42)
    assert va is not None and reason == "stratified_holdout"
    assert len(tr) + len(va) == 60
    assert set(np.unique(y_norm[va])) == {0, 1, 2}

    # PigAirwayPressure-like: 104 samples / 52 classes (min_mc == 2)
    y_pig = np.repeat(np.arange(52), 2)
    inner_pig = resolve_inner_cv_splits(y_pig, seed=42)
    assert inner_pig.mode == "stratified_kfold" and inner_pig.n_splits == 2
    s5_pig = resolve_s5_crossfit_splits(y_pig, seed=42)
    assert s5_pig.mode == "stratified_kfold" and s5_pig.n_splits == 2
    tr_pig, va_pig, reason_pig = resolve_ppo_holdout_split(y_pig, seed=42)
    assert va_pig is None and len(tr_pig) == 104 and reason_pig == "disabled_tiny_class"

    # Fungi-like: 18 samples / 18 singleton classes (min_mc == 1)
    y_fungi = np.arange(18)
    inner_fungi = resolve_inner_cv_splits(y_fungi, seed=42)
    assert inner_fungi.mode == "disabled_tiny_class" and inner_fungi.n_splits == 0
    s5_fungi = resolve_s5_crossfit_splits(y_fungi, seed=42)
    assert s5_fungi.mode == "loo" and s5_fungi.n_splits == 18
    tr_fungi, va_fungi, reason_fungi = resolve_ppo_holdout_split(y_fungi, seed=42)
    assert va_fungi is None and len(tr_fungi) == 18 and reason_fungi == "disabled_tiny_class"

    # Large singleton dataset: min_mc == 1 and M > 100 -> disabled_tiny_class
    y_large_single = np.arange(120)
    s5_large = resolve_s5_crossfit_splits(y_large_single, seed=42)
    assert s5_large.mode == "disabled_tiny_class" and s5_large.n_splits == 0
