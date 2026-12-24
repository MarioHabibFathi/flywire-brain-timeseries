"""Calibrated per-step class probe that S1 can append to its observations (v14.3 §7.1.A)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

import biocrrl.readouts as rd
from biocrrl import rl
from biocrrl.rl import region_harvest as rh
from biocrrl.strategies._shared import _softmax

_CHUNK_ROWS = 16_384


def _chunks(n_rows: int) -> Iterator[slice]:
    for start in range(0, n_rows, _CHUNK_ROWS):
        yield slice(start, min(start + _CHUNK_ROWS, n_rows))


@dataclass(frozen=True)
class StoppingProbe:
    """Linear class probe on z_t with an inverse temperature."""

    weights: np.ndarray
    bias: np.ndarray
    beta: float

    def attach(self, cache: rl.JaggedTrajectoryCache) -> rl.JaggedTrajectoryCache:
        """Add p_t for every cached step; p_t depends on z_t only, never on later steps."""
        probs = np.empty((cache.z_flat.shape[0], self.bias.size), dtype=np.float32)
        for rows in _chunks(probs.shape[0]):
            probs[rows] = _softmax(self.beta * (cache.z_flat[rows].astype(np.float64) @ self.weights.T + self.bias))
        return cache.with_probe_probs(probs)


def fit_stopping_probe(
    cache: rl.JaggedTrajectoryCache, y_fit: np.ndarray, n_classes: int,
    folds: Sequence[tuple[np.ndarray, np.ndarray]], lambda0: float, default_beta: float,
) -> tuple[StoppingProbe, rl.JaggedTrajectoryCache]:
    """Fit the probe on all steps and return it with a cache holding out-of-fold p_t for training.

    Every sequence counts the same, whatever its length. The policy must train on out-of-fold
    probabilities: in-sample ones are overconfident, and the policy would stop too early on new data.
    Without folds (a class with a single example) they are in-sample and use the default temperature.
    """
    layout = rh.SequenceLayout(cache.lengths, cache.washouts, cache.t_eff, cache.offsets)
    y_steps = layout.per_step(y_fit)
    seq_weights = layout.per_step(1.0 / cache.t_eff.astype(np.float64))
    fold_of_step = layout.per_step(rh.assign_heldout_folds(folds, cache.n_sequences))
    eye, n_steps = np.eye(int(n_classes), dtype=np.float64), layout.n_steps

    full = rd.StreamingPrimalRidge(lambda0=lambda0)
    by_fold = [rd.StreamingPrimalRidge(lambda0=lambda0) for _ in folds]
    for rows in _chunks(n_steps):
        z, y, w = cache.z_flat[rows], eye[y_steps[rows]], seq_weights[rows]
        full.update(z, y, sample_weights=w)
        for f, ridge in enumerate(by_fold):
            keep = fold_of_step[rows] != f
            ridge.update(z[keep], y[keep], sample_weights=w[keep])
    solvers = [ridge.finalize() for ridge in by_fold] or [full.finalize()]
    full.finalize()

    logits = np.empty((n_steps, 1, int(n_classes)), dtype=np.float32)
    for rows in _chunks(n_steps):
        for f, ridge in enumerate(solvers):
            held = np.flatnonzero(fold_of_step[rows] == f)
            logits[rows.start + held, 0] = ridge.predict_raw(cache.z_flat[rows][held])
    beta = float(rh.calibrate_step_temperatures(logits, y_fit, layout, default_beta)[0]) if folds else float(default_beta)
    oof_probs = np.exp(rh.log_softmax_inplace(logits, np.array([beta]))[:, 0, :])
    return StoppingProbe(full.weights.copy(), full.bias.copy(), beta), cache.with_probe_probs(oof_probs)
