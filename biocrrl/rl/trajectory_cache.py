"""Jagged projected trajectory cache harvested in O(N*B) single pass (v14.3 §7.1.A)."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch

from biocrrl.core.assertions import assert_frozen_substrate
from biocrrl.core.contracts import PaddedSequenceBatch
from biocrrl.readouts.projection import ProjectionOperator
from biocrrl.reservoir.stepper import ReservoirStepper


def _to_1d_int(values: Any, dtype: Any, name: str) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy()
    elif hasattr(values, "numpy") and not isinstance(values, np.ndarray):
        arr = np.asarray(values.numpy())
    else:
        arr = np.asarray(values)
    out = np.asarray(arr, dtype=dtype).reshape(-1)
    if out.size == 0:
        raise ValueError(f"{name} cannot be empty.")
    return out


class JaggedTrajectoryCache:
    """Contiguous jagged cache of post-washout projected reservoir states."""

    def __init__(
        self,
        z_flat: np.ndarray,
        offsets: np.ndarray,
        lengths: np.ndarray,
        washouts: np.ndarray,
        t_eff: np.ndarray,
        d_proj: int,
        n_sequences: int,
        oof_log_probs: np.ndarray | None = None,
        probe_probs: np.ndarray | None = None,
    ) -> None:
        z_arr = np.ascontiguousarray(z_flat, dtype=np.float32)
        off_arr = np.ascontiguousarray(offsets, dtype=np.int64)
        len_arr = np.ascontiguousarray(lengths, dtype=np.int32)
        wash_arr = np.ascontiguousarray(washouts, dtype=np.int32)
        teff_arr = np.ascontiguousarray(t_eff, dtype=np.int32)

        m_seq = int(n_sequences)
        d_val = int(d_proj)
        if m_seq <= 0 or d_val <= 0:
            raise ValueError("n_sequences and d_proj must be positive.")
        if z_arr.ndim != 2 or z_arr.shape[1] != d_val:
            raise ValueError(f"z_flat must have shape (L_total, {d_val}), got {z_arr.shape}.")
        if off_arr.shape != (m_seq + 1,) or int(off_arr[0]) != 0 or int(off_arr[-1]) != z_arr.shape[0]:
            raise ValueError("offsets must have shape (M+1,) spanning [0, L_total].")
        if len_arr.shape != (m_seq,) or wash_arr.shape != (m_seq,) or teff_arr.shape != (m_seq,):
            raise ValueError("lengths, washouts, and t_eff must all have shape (M,).")
        if not np.array_equal(np.diff(off_arr), teff_arr):
            raise ValueError("diff(offsets) must equal t_eff.")
        if np.any(teff_arr < 1) or np.any(wash_arr < 0) or np.any(len_arr != wash_arr + teff_arr):
            raise ValueError("Invalid lengths/washouts/t_eff metadata.")

        l_total = int(z_arr.shape[0])
        oof_arr: np.ndarray | None = None
        if oof_log_probs is not None:
            oof_arr = np.ascontiguousarray(oof_log_probs, dtype=np.float32)
            if oof_arr.ndim != 3 or oof_arr.shape[0] != l_total:
                raise ValueError(
                    f"oof_log_probs must have shape ({l_total}, K, C), got {oof_arr.shape}."
                )

        probe_arr: np.ndarray | None = None
        if probe_probs is not None:
            probe_arr = np.ascontiguousarray(probe_probs, dtype=np.float32)
            if probe_arr.ndim != 2 or probe_arr.shape[0] != l_total:
                raise ValueError(
                    f"probe_probs must have shape ({l_total}, C), got {probe_arr.shape}."
                )

        self.z_flat = z_arr
        self.offsets = off_arr
        self.lengths = len_arr
        self.washouts = wash_arr
        self.t_eff = teff_arr
        self.d_proj = d_val
        self.n_sequences = m_seq
        self.oof_log_probs = oof_arr
        self.probe_probs = probe_arr

    @classmethod
    def harvest(
        cls,
        stepper: ReservoirStepper,
        projector: ProjectionOperator,
        batches: Iterable[PaddedSequenceBatch],
        n_sequences: int,
        k_sub: int = 1,
    ) -> JaggedTrajectoryCache:
        """Run one deterministic pass (sigma_noise=0.0) and pack post-washout states."""
        assert_frozen_substrate(stepper.w_conn_view, name="W_conn")
        m_seq = int(n_sequences)
        if m_seq <= 0:
            raise ValueError(f"n_sequences must be positive, got {n_sequences}.")
        d_proj = int(projector.d_proj)

        per_seq_z: list[np.ndarray | None] = [None] * m_seq
        lengths_all = np.zeros(m_seq, dtype=np.int32)
        washouts_all = np.zeros(m_seq, dtype=np.int32)
        seen = np.zeros(m_seq, dtype=bool)

        ctx = torch.no_grad() if stepper.backend.name == "pytorch" else nullcontext()
        with ctx:
            for batch in batches:
                seq_ids = _to_1d_int(batch.seq_ids, np.int64, "seq_ids")
                lengths = _to_1d_int(batch.lengths, np.int32, "lengths")
                washouts = _to_1d_int(batch.washouts, np.int32, "washouts")
                batch_size = int(seq_ids.size)
                if lengths.size != batch_size or washouts.size != batch_size:
                    raise ValueError("Batch seq_ids, lengths, and washouts must match in size.")
                if int(seq_ids.min()) < 0 or int(seq_ids.max()) >= m_seq:
                    raise ValueError(f"seq_ids must lie in [0, {m_seq}).")

                for b_idx in range(batch_size):
                    sid = int(seq_ids[b_idx])
                    if seen[sid]:
                        raise ValueError(f"Duplicate seq_id={sid} encountered during harvest.")
                    t_eff_b = int(lengths[b_idx] - washouts[b_idx])
                    if t_eff_b <= 0:
                        raise ValueError(f"Sequence {sid} has non-positive t_eff={t_eff_b}.")
                    seen[sid] = True
                    lengths_all[sid] = lengths[b_idx]
                    washouts_all[sid] = washouts[b_idx]
                    per_seq_z[sid] = np.empty((t_eff_b, d_proj), dtype=np.float32)

                state = stepper.init_state(batch_size)
                t_max = int(batch.u.shape[0])
                for t in range(t_max):
                    if isinstance(batch.u, torch.Tensor):
                        u_t: Any = batch.u[t].contiguous()
                    elif isinstance(batch.u, np.ndarray):
                        u_t = np.ascontiguousarray(batch.u[t], dtype=np.float32)
                    else:
                        u_t = batch.u[t]

                    stepper.step_frame(state, u_t, k_sub=k_sub, sigma_noise=0.0)
                    z_db = projector.project_with_backend(state.x, stepper.backend)
                    active_cols = np.flatnonzero((t >= washouts) & (t < lengths))
                    if active_cols.size == 0:
                        continue
                    z_np = np.asarray(stepper.backend.to_numpy(z_db), dtype=np.float32)
                    for b_idx in active_cols:
                        sid = int(seq_ids[b_idx])
                        buf = per_seq_z[sid]
                        assert buf is not None
                        buf[t - int(washouts[b_idx]), :] = z_np[:, b_idx]

        if not bool(np.all(seen)):
            missing = np.flatnonzero(~seen)[:5].tolist()
            raise ValueError(f"Missing sequences during harvest, e.g. seq_ids={missing}.")

        t_eff = (lengths_all - washouts_all).astype(np.int32)
        offsets = np.zeros(m_seq + 1, dtype=np.int64)
        np.cumsum(t_eff, dtype=np.int64, out=offsets[1:])
        z_flat = np.empty((int(offsets[-1]), d_proj), dtype=np.float32)
        for sid in range(m_seq):
            buf = per_seq_z[sid]
            assert buf is not None
            z_flat[offsets[sid] : offsets[sid + 1], :] = buf

        return cls(
            z_flat=z_flat,
            offsets=offsets,
            lengths=lengths_all,
            washouts=washouts_all,
            t_eff=t_eff,
            d_proj=d_proj,
            n_sequences=m_seq,
        )

    def with_probe_probs(self, probe_probs: np.ndarray) -> JaggedTrajectoryCache:
        """Return a view sharing z_flat with attached (L_total, C) probe probabilities."""
        return JaggedTrajectoryCache(
            z_flat=self.z_flat,
            offsets=self.offsets,
            lengths=self.lengths,
            washouts=self.washouts,
            t_eff=self.t_eff,
            d_proj=self.d_proj,
            n_sequences=self.n_sequences,
            oof_log_probs=self.oof_log_probs,
            probe_probs=probe_probs,
        )

    def with_oof_log_probs(self, oof_log_probs: np.ndarray) -> JaggedTrajectoryCache:
        """Return a view sharing z_flat with attached (L_total, K, C) OOF expert log-probs."""
        return JaggedTrajectoryCache(
            z_flat=self.z_flat,
            offsets=self.offsets,
            lengths=self.lengths,
            washouts=self.washouts,
            t_eff=self.t_eff,
            d_proj=self.d_proj,
            n_sequences=self.n_sequences,
            oof_log_probs=oof_log_probs,
            probe_probs=self.probe_probs,
        )

    def get_sequence_z(self, seq_id: int) -> np.ndarray:
        """Return (T_eff,i, d_proj) projected trajectory slice for seq_id."""
        sid = int(seq_id)
        if sid < 0 or sid >= self.n_sequences:
            raise IndexError(f"seq_id={sid} out of bounds [0, {self.n_sequences}).")
        return self.z_flat[self.offsets[sid] : self.offsets[sid + 1]]

    def gather_obs(
        self,
        seq_ids: np.ndarray,
        cursors: np.ndarray,
        include_probe: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gather (obs, tau) batch from flat cache indices without copying sequences."""
        sids = np.asarray(seq_ids, dtype=np.int64).reshape(-1)
        cur = np.asarray(cursors, dtype=np.int64).reshape(-1)
        if sids.shape != cur.shape:
            raise ValueError(f"seq_ids shape {sids.shape} != cursors shape {cur.shape}.")
        if sids.size == 0:
            extra = self.probe_probs.shape[1] if (include_probe and self.probe_probs is not None) else 0
            return np.empty((0, self.d_proj + 1 + extra), dtype=np.float32), np.empty(0, dtype=np.float32)
        if int(sids.min()) < 0 or int(sids.max()) >= self.n_sequences:
            raise IndexError(f"seq_ids out of range [0, {self.n_sequences}).")
        t_eff_sel = self.t_eff[sids]
        if np.any(cur < 0) or np.any(cur >= t_eff_sel):
            raise IndexError("cursors out of bounds [0, t_eff[seq_ids]).")

        flat_idx = self.offsets[sids] + cur
        denom = np.maximum(1.0, (t_eff_sel - 1).astype(np.float32))
        tau = (cur.astype(np.float32) / denom).astype(np.float32, copy=False)
        parts: list[np.ndarray] = [self.z_flat[flat_idx], tau[:, None]]
        if include_probe and self.probe_probs is not None:
            parts.append(self.probe_probs[flat_idx])
        obs = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
        return obs, tau
