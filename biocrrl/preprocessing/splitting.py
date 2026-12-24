"""Tiny-class-safe inner CV, S5 cross-fitting, and PPO holdout splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, train_test_split


@dataclass(frozen=True)
class SplitPlan:
    """Immutable deterministic CV split specification with fallback metadata."""

    mode: Literal["stratified_kfold", "loo", "disabled_tiny_class"]
    n_splits: int
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    reason: str


def _validate_and_encode_y(y: Any) -> tuple[np.ndarray, int, np.ndarray]:
    """Validate 1D label array and return (encoded_y, n_classes, class_counts)."""
    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or y_arr.shape[0] < 1:
        raise ValueError(
            f"y must be a non-empty 1D label array, got shape {y_arr.shape}."
        )
    _, inverse, counts = np.unique(y_arr, return_inverse=True, return_counts=True)
    return inverse.astype(np.int64), int(counts.shape[0]), counts.astype(np.int64)


def _stratified_kfold_plan(
    y_enc: np.ndarray,
    n_splits: int,
    seed: int,
    reason: str,
) -> SplitPlan:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy = np.zeros(y_enc.shape[0], dtype=np.int8)
    folds = tuple(
        (tr.astype(np.int64), va.astype(np.int64))
        for tr, va in skf.split(dummy, y_enc)
    )
    return SplitPlan(
        mode="stratified_kfold",
        n_splits=n_splits,
        folds=folds,
        reason=reason,
    )


def _loo_plan(n_samples: int, reason: str) -> SplitPlan:
    loo = LeaveOneOut()
    dummy = np.zeros(n_samples, dtype=np.int8)
    folds = tuple(
        (tr.astype(np.int64), va.astype(np.int64)) for tr, va in loo.split(dummy)
    )
    return SplitPlan(
        mode="loo",
        n_splits=n_samples,
        folds=folds,
        reason=reason,
    )


def resolve_inner_cv_splits(y: np.ndarray, seed: int = 42) -> SplitPlan:
    """Resolve tiny-class-safe inner CV folds for ridge alpha tuning (v14.3 §8.8)."""
    y_enc, n_classes, counts = _validate_and_encode_y(y)
    n_samples = int(y_enc.shape[0])
    min_mc = int(counts.min())

    if n_classes < 2 or min_mc < 2:
        return SplitPlan(
            mode="disabled_tiny_class",
            n_splits=0,
            folds=(),
            reason="min_class_count < 2",
        )
    if n_samples >= 30 and min_mc >= 5:
        return _stratified_kfold_plan(
            y_enc, n_splits=5, seed=seed, reason="M>=30_and_min_mc>=5"
        )
    if n_samples >= 10 and min_mc >= 3:
        return _stratified_kfold_plan(
            y_enc, n_splits=3, seed=seed, reason="M>=10_and_min_mc>=3"
        )
    if n_samples < 30 and min_mc >= 2:
        return _loo_plan(n_samples, reason="M<30_and_min_mc>=2")
    return _stratified_kfold_plan(
        y_enc, n_splits=2, seed=seed, reason="M>=30_and_min_mc==2"
    )


def resolve_s5_crossfit_splits(y: np.ndarray, seed: int = 42) -> SplitPlan:
    """Resolve tiny-class-safe S5 router cross-fitting folds (v14.3 §7.6)."""
    y_enc, _, counts = _validate_and_encode_y(y)
    n_samples = int(y_enc.shape[0])
    min_mc = int(counts.min())

    if n_samples < 2:
        return SplitPlan(
            mode="disabled_tiny_class",
            n_splits=0,
            folds=(),
            reason="n_samples < 2",
        )
    if min_mc >= 5:
        return _stratified_kfold_plan(
            y_enc, n_splits=5, seed=seed, reason="min_mc>=5"
        )
    if 2 <= min_mc < 5:
        return _stratified_kfold_plan(
            y_enc, n_splits=min_mc, seed=seed, reason="2<=min_mc<5"
        )
    if min_mc == 1 and n_samples <= 100:
        return _loo_plan(n_samples, reason="min_mc==1_and_M<=100")
    return SplitPlan(
        mode="disabled_tiny_class",
        n_splits=0,
        folds=(),
        reason="singleton_class_large_M",
    )


def resolve_ppo_holdout_split(
    y: np.ndarray, seed: int = 42
) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Resolve stratified PPO validation holdout or safe fallback (v14.3 §7.1.A)."""
    y_enc, n_classes, counts = _validate_and_encode_y(y)
    n_samples = int(y_enc.shape[0])
    min_mc = int(counts.min())

    n_val = min(
        int(np.floor(0.20 * n_samples)),
        max(int(np.ceil(0.10 * n_samples)), 2 * n_classes),
    )

    if (
        min_mc >= 4
        and n_classes >= 2
        and n_val >= n_classes
        and (n_samples - n_val) >= n_classes
    ):
        indices = np.arange(n_samples, dtype=np.int64)
        train_idx, val_idx = train_test_split(
            indices,
            test_size=n_val,
            stratify=y_enc,
            random_state=seed,
        )
        return (
            np.sort(train_idx.astype(np.int64)),
            np.sort(val_idx.astype(np.int64)),
            "stratified_holdout",
        )

    return (
        np.arange(n_samples, dtype=np.int64),
        None,
        "disabled_tiny_class",
    )
