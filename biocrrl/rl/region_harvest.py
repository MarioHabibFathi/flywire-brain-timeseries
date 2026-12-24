"""Re-runnable regional reservoir sweep and its bounded-memory consumers (v14.3 §7.6)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from biocrrl.core.assertions import assert_frozen_substrate
from biocrrl.core.contracts import PaddedSequenceBatch
from biocrrl.readouts import ColumnChunkedDualRidge, TemperatureCalibrator
from biocrrl.readouts.projection import ProjectionOperator
from biocrrl.reservoir import ReservoirStepper
from biocrrl.rl.trajectory_cache import JaggedTrajectoryCache, _to_1d_int

BatchesFn = Callable[[], Iterable[PaddedSequenceBatch]]
_CHUNK_ELEMENTS = 1 << 20


def _batch_meta(batch: PaddedSequenceBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        _to_1d_int(batch.seq_ids, np.int64, "seq_ids"),
        _to_1d_int(batch.lengths, np.int32, "lengths"),
        _to_1d_int(batch.washouts, np.int32, "washouts"),
    )


@dataclass(frozen=True)
class SequenceLayout:
    """Lengths, washouts, and flat step offsets of every sequence."""

    lengths: np.ndarray
    washouts: np.ndarray
    t_eff: np.ndarray
    offsets: np.ndarray

    @classmethod
    def scan(cls, batches_fn: BatchesFn, n_sequences: int) -> SequenceLayout:
        """Read batch metadata only (no reservoir step), so buffers can be allocated once."""
        m_seq = int(n_sequences)
        lengths, washouts = np.zeros(m_seq, dtype=np.int32), np.zeros(m_seq, dtype=np.int32)
        seen = np.zeros(m_seq, dtype=np.int64)
        for batch in batches_fn():
            ids, lens, washs = _batch_meta(batch)
            if int(ids.min()) < 0 or int(ids.max()) >= m_seq:
                raise ValueError(f"seq_ids must lie in [0, {m_seq}).")
            lengths[ids], washouts[ids] = lens, washs
            np.add.at(seen, ids, 1)
        if not bool(np.all(seen == 1)):
            raise ValueError("Missing or duplicate sequences during regional harvest.")
        t_eff = (lengths - washouts).astype(np.int32)
        if int(t_eff.min()) <= 0:
            raise ValueError(f"Sequence {int(np.argmin(t_eff))} has non-positive t_eff={int(t_eff.min())}.")
        offsets = np.zeros(m_seq + 1, dtype=np.int64)
        np.cumsum(t_eff, dtype=np.int64, out=offsets[1:])
        return cls(lengths, washouts, t_eff, offsets)

    @property
    def n_sequences(self) -> int:
        return int(self.t_eff.size)

    @property
    def n_steps(self) -> int:
        return int(self.offsets[-1])

    def per_step(self, per_sequence: np.ndarray) -> np.ndarray:
        """Repeat one value per sequence over its post-washout steps."""
        return np.repeat(per_sequence, self.t_eff)

    def build_cache(self, z_flat: np.ndarray, log_probs: np.ndarray) -> JaggedTrajectoryCache:
        """Wrap the filled flat buffers without copying them."""
        return JaggedTrajectoryCache(
            z_flat, self.offsets, self.lengths, self.washouts, self.t_eff,
            int(z_flat.shape[1]), self.n_sequences, oof_log_probs=log_probs,
        )


@dataclass(frozen=True)
class SweepStep:
    """Projections (A, d) of the A sequences that are past washout at one time step."""

    seq_ids: np.ndarray
    rows: np.ndarray
    z_regions: list[np.ndarray]
    z_global: np.ndarray | None


class RegionSweep:
    """Deterministic (sigma = 0) reservoir sweep that can be iterated any number of times."""

    def __init__(
        self, stepper: ReservoirStepper, batches_fn: BatchesFn, region_indices: Sequence[np.ndarray],
        projectors: Sequence[ProjectionOperator], k_sub: int = 1,
    ) -> None:
        self.stepper, self.batches_fn, self.k_sub = stepper, batches_fn, int(k_sub)
        self.region_indices, self.projectors = list(region_indices), list(projectors)

    @torch.no_grad()
    def steps(self, layout: SequenceLayout, global_projector: ProjectionOperator | None = None) -> Iterator[SweepStep]:
        """Yield one SweepStep per post-washout time step; nothing is retained between steps."""
        stepper, backend = self.stepper, self.stepper.backend
        assert_frozen_substrate(stepper.w_conn_view, name="W_conn")
        on_torch = backend.name == "pytorch"
        device = stepper.w_conn_view.device if on_torch else None
        torch_idx = [torch.as_tensor(i, dtype=torch.long, device=device) for i in self.region_indices] if on_torch else []
        for batch in self.batches_fn():
            seq_ids, lengths, washouts = _batch_meta(batch)
            state = stepper.init_state(int(seq_ids.size))
            for t in range(int(batch.u.shape[0])):
                u_t = batch.u[t].contiguous() if isinstance(batch.u, torch.Tensor) else np.ascontiguousarray(batch.u[t], dtype=np.float32)
                stepper.step_frame(state, u_t, k_sub=self.k_sub, sigma_noise=0.0)
                active = np.flatnonzero((t >= washouts) & (t < lengths))
                if active.size == 0:
                    continue
                if on_torch:
                    z_db: list[Any] = [p.project_with_backend(state.x.index_select(0, i), backend) for p, i in zip(self.projectors, torch_idx, strict=True)]
                else:
                    x_host = np.asarray(backend.to_numpy(state.x), dtype=np.float32)
                    z_db = [p.project_nb(x_host[i]) for p, i in zip(self.projectors, self.region_indices, strict=True)]
                if global_projector is not None:
                    z_db.append(global_projector.project_with_backend(state.x, backend))
                z_host = [np.asarray(backend.to_numpy(z), dtype=np.float32)[:, active].T for z in z_db]
                sids = seq_ids[active]
                yield SweepStep(
                    sids, layout.offsets[sids] + (t - washouts[active]),
                    z_host[: len(self.projectors)], None if global_projector is None else z_host[-1],
                )


def accumulate_region_means(sweep: RegionSweep, layout: SequenceLayout) -> list[np.ndarray]:
    """Consumer 1: float64 post-washout mean features (M, d_k) per region."""
    sums = [np.zeros((layout.n_sequences, int(p.d_proj)), dtype=np.float64) for p in sweep.projectors]
    for step in sweep.steps(layout):
        for acc, z_k in zip(sums, step.z_regions, strict=True):
            acc[step.seq_ids] += z_k
    for acc in sums:
        acc /= layout.t_eff[:, None]
    return sums


def stream_step_logits(
    sweep: RegionSweep, layout: SequenceLayout, global_projector: ProjectionOperator,
    solvers: Sequence[Sequence[ColumnChunkedDualRidge]], solver_of_seq: np.ndarray, n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Consumer 2: global projections (L, d) and raw logits (L, K, C), both allocated once.

    `solvers[k][solver_of_seq[i]]` scores sequence i for expert k (its held-out fold when cross-fitting).
    """
    z_flat = np.empty((layout.n_steps, int(global_projector.d_proj)), dtype=np.float32)
    logits = np.empty((layout.n_steps, len(solvers), int(n_classes)), dtype=np.float32)
    for step in sweep.steps(layout, global_projector):
        z_flat[step.rows] = step.z_global
        which = solver_of_seq[step.seq_ids]
        for f in np.unique(which):
            pos = np.flatnonzero(which == f)
            for k, z_k in enumerate(step.z_regions):
                logits[step.rows[pos], k] = solvers[k][int(f)].predict_raw(z_k[pos])
    return z_flat, logits


def assign_heldout_folds(folds: Sequence[tuple[np.ndarray, np.ndarray]], n_sequences: int) -> np.ndarray:
    """Return the index of the fold that holds each sequence out (all zeros without folds)."""
    fold_of_seq = np.full(int(n_sequences), -1 if len(folds) > 0 else 0, dtype=np.int64)
    for f, (_, va) in enumerate(folds):
        fold_of_seq[va] = f
    if int(fold_of_seq.min()) < 0:
        raise ValueError("Every sequence must be held out by one cross-fitting fold.")
    return fold_of_seq


def calibrate_step_temperatures(logits: np.ndarray, y_enc: np.ndarray, layout: SequenceLayout, default_beta: float) -> np.ndarray:
    """Fit beta_k on step logits, minimising the sequence-averaged step NLL the router accumulates."""
    y_steps, weights = layout.per_step(y_enc), layout.per_step(1.0 / layout.t_eff.astype(np.float64))
    return np.asarray([
        TemperatureCalibrator(default_beta=default_beta).fit(logits[:, k, :], y_steps, sample_weights=weights)
        for k in range(int(logits.shape[1]))
    ], dtype=np.float64)


def log_softmax_inplace(logits: np.ndarray, betas: np.ndarray) -> np.ndarray:
    """Overwrite raw (L, K, C) logits with log_softmax(beta_k * logits), chunk by chunk in float64."""
    n_rows = max(1, _CHUNK_ELEMENTS // int(logits.shape[1] * logits.shape[2]))
    scale = np.asarray(betas, dtype=np.float64)[None, :, None]
    for start in range(0, int(logits.shape[0]), n_rows):
        x = logits[start : start + n_rows] * scale
        x -= np.max(x, axis=-1, keepdims=True)
        x -= np.log(np.sum(np.exp(x), axis=-1, keepdims=True))
        logits[start : start + n_rows] = x
    return logits
