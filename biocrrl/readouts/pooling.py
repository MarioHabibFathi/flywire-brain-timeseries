"""Streaming and trajectory temporal pooling operators (v14.3 §6.5, §8.3)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch

from biocrrl.core.exceptions import BioCRRLError

PoolMode = Literal["multiscale", "mean", "terminal"]


def _to_int32_1d(values: Any, name: str) -> np.ndarray:
    """Convert array-like or tensor sequence metadata to a 1D int32 NumPy array."""
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy()
    elif hasattr(values, "numpy") and not isinstance(values, np.ndarray):
        arr = np.asarray(values.numpy())
    else:
        arr = np.asarray(values)
    out = np.asarray(arr, dtype=np.int32)
    if out.ndim != 1:
        raise BioCRRLError(f"{name} must be 1D, got shape {out.shape}.")
    return out


def _extract_cols_numpy(
    state_fb: Any,
    b_idx: np.ndarray,
    batch_size: int,
    out_dtype: np.dtype[Any],
) -> np.ndarray:
    """Extract selected batch columns from (F, B) state into (len(b_idx), F) NumPy array."""
    if isinstance(state_fb, torch.Tensor):
        if int(b_idx.size) == batch_size:
            arr = state_fb.detach().cpu().numpy()
        else:
            idx_t = torch.as_tensor(b_idx, dtype=torch.long, device=state_fb.device)
            arr = state_fb.index_select(1, idx_t).detach().cpu().numpy()
        return np.asarray(arr.T, dtype=out_dtype)

    if hasattr(state_fb, "numpy") and not isinstance(state_fb, np.ndarray):
        arr = np.asarray(state_fb.numpy())
    else:
        arr = np.asarray(state_fb)
    return np.asarray(arr[:, b_idx].T, dtype=out_dtype)


def compute_multiscale_indices_0based(
    lengths: np.ndarray | torch.Tensor,
    washouts: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Compute exact 0-based post-washout quantile and terminal indices of shape (B, 4)."""
    lengths_np = _to_int32_1d(lengths, "lengths")
    washouts_np = _to_int32_1d(washouts, "washouts")
    if lengths_np.shape != washouts_np.shape:
        raise BioCRRLError(
            f"lengths and washouts must share shape, got {lengths_np.shape} vs {washouts_np.shape}."
        )
    if np.any(washouts_np < 0) or np.any(lengths_np <= washouts_np):
        raise ValueError("Require washouts >= 0 and lengths > washouts for all sequences.")

    t_eff = lengths_np - washouts_np
    q25 = washouts_np + np.maximum(1, np.ceil(0.25 * t_eff).astype(np.int32))
    q50 = washouts_np + np.maximum(1, np.ceil(0.50 * t_eff).astype(np.int32))
    q75 = washouts_np + np.maximum(1, np.ceil(0.75 * t_eff).astype(np.int32))
    indices_1based = np.stack([q25, q50, q75, lengths_np], axis=1)
    return (indices_1based - 1).astype(np.int32)


def compute_prefix_index_0based(
    lengths: np.ndarray | torch.Tensor,
    prefix_fraction: float,
) -> np.ndarray:
    """Compute 0-based fixed-prefix stopping indices of shape (B,) without washout exclusion."""
    p = float(prefix_fraction)
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"prefix_fraction must be in [0, 1], got {prefix_fraction}.")
    lengths_np = _to_int32_1d(lengths, "lengths")
    if np.any(lengths_np < 1):
        raise ValueError("All sequence lengths must be >= 1.")
    t_1based = np.maximum(1, np.floor(p * lengths_np).astype(np.int32))
    t_1based = np.minimum(t_1based, lengths_np)
    return (t_1based - 1).astype(np.int32)


class SequencePoolAccumulator:
    """Streaming O(F * B) temporal pooler over step-by-step (F, B) states."""

    def __init__(
        self,
        n_features: int,
        lengths: Any,
        washouts: Any,
        mode: PoolMode = "multiscale",
        out_dtype: np.dtype[Any] | str = "float32",
    ) -> None:
        if int(n_features) <= 0:
            raise ValueError(f"n_features must be positive, got {n_features}.")
        if mode not in ("multiscale", "mean", "terminal"):
            raise ValueError(f"Unsupported pooling mode {mode!r}.")

        self.n_features = int(n_features)
        self.lengths = _to_int32_1d(lengths, "lengths")
        self.washouts = _to_int32_1d(washouts, "washouts")
        if self.lengths.shape != self.washouts.shape:
            raise BioCRRLError("lengths and washouts must have identical shapes.")
        if np.any(self.washouts < 0) or np.any(self.lengths <= self.washouts):
            raise ValueError("Require washouts >= 0 and lengths > washouts for all sequences.")

        self.batch_size = int(self.lengths.shape[0])
        self.mode: PoolMode = mode
        self.out_dtype = np.dtype(out_dtype)

        self._step_targets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._term_targets: dict[int, np.ndarray] = {}
        self._accum: np.ndarray | None = None
        self._observed_counts: np.ndarray | None = None
        self._out: np.ndarray | None = None

        if mode == "multiscale":
            idx_0 = compute_multiscale_indices_0based(self.lengths, self.washouts)
            self._out = np.zeros((self.batch_size, 4 * self.n_features), dtype=self.out_dtype)
            grouped: dict[int, tuple[list[int], list[int]]] = {}
            for b in range(self.batch_size):
                for slot in range(4):
                    t_step = int(idx_0[b, slot])
                    entry = grouped.get(t_step)
                    if entry is None:
                        grouped[t_step] = ([b], [slot])
                    else:
                        entry[0].append(b)
                        entry[1].append(slot)
            for t_step, (b_list, s_list) in grouped.items():
                self._step_targets[t_step] = (
                    np.asarray(b_list, dtype=np.intp),
                    np.asarray(s_list, dtype=np.intp),
                )
        elif mode == "mean":
            self._accum = np.zeros((self.batch_size, self.n_features), dtype=np.float64)
            self._observed_counts = np.zeros(self.batch_size, dtype=np.int64)
        else:
            term_idx = (self.lengths - 1).astype(np.int32)
            self._out = np.zeros((self.batch_size, self.n_features), dtype=self.out_dtype)
            term_grouped: dict[int, list[int]] = {}
            for b in range(self.batch_size):
                t_step = int(term_idx[b])
                term_grouped.setdefault(t_step, []).append(b)
            for t_step, b_list in term_grouped.items():
                self._term_targets[t_step] = np.asarray(b_list, dtype=np.intp)

    def observe_step(self, t_0based: int, state_fb: Any) -> None:
        """Ingest one (F, B) reservoir or projected state slice at step t_0based."""
        shape = getattr(state_fb, "shape", None)
        if shape is None or len(shape) != 2:
            raise BioCRRLError(f"state_fb must be 2D (F, B), got shape={shape!r}.")
        if int(shape[0]) != self.n_features or int(shape[1]) != self.batch_size:
            raise BioCRRLError(
                f"state_fb must have shape ({self.n_features}, {self.batch_size}), "
                f"got ({int(shape[0])}, {int(shape[1])})."
            )

        t_int = int(t_0based)
        if self.mode == "multiscale":
            target = self._step_targets.get(t_int)
            if target is None or self._out is None:
                return
            b_idx, slot_idx = target
            u_b, inv = np.unique(b_idx, return_inverse=True)
            cols_bf = _extract_cols_numpy(state_fb, u_b, self.batch_size, self.out_dtype)
            feat = self.n_features
            for k in range(int(b_idx.size)):
                b = int(b_idx[k])
                s = int(slot_idx[k])
                self._out[b, s * feat : (s + 1) * feat] = cols_bf[inv[k]]
            return

        if self.mode == "mean":
            mask = (self.washouts <= t_int) & (t_int < self.lengths)
            if not np.any(mask) or self._accum is None or self._observed_counts is None:
                return
            b_idx = np.flatnonzero(mask)
            cols_bf = _extract_cols_numpy(
                state_fb, b_idx, self.batch_size, np.dtype(np.float64)
            )
            self._accum[b_idx] += cols_bf
            self._observed_counts[b_idx] += 1
            return

        b_idx_opt = self._term_targets.get(t_int)
        if b_idx_opt is None or self._out is None:
            return
        cols_bf = _extract_cols_numpy(state_fb, b_idx_opt, self.batch_size, self.out_dtype)
        self._out[b_idx_opt] = cols_bf

    def finalize(self) -> np.ndarray:
        """Return pooled feature matrix of shape (B, D_pool) in out_dtype."""
        if self.mode == "mean":
            assert self._accum is not None and self._observed_counts is not None
            denom = np.maximum(1, self._observed_counts)[:, None].astype(np.float64)
            return (self._accum / denom).astype(self.out_dtype)
        assert self._out is not None
        return np.array(self._out, dtype=self.out_dtype, copy=True)


def pool_sequence_trajectory(
    traj_tfb: np.ndarray | torch.Tensor,
    lengths: Any,
    washouts: Any,
    mode: PoolMode = "multiscale",
    out_dtype: str = "float32",
) -> np.ndarray:
    """Pool an in-memory (T_max, F, B) trajectory through SequencePoolAccumulator."""
    shape = getattr(traj_tfb, "shape", None)
    if shape is None or len(shape) != 3:
        raise BioCRRLError(f"traj_tfb must be 3D (T, F, B), got shape={shape!r}.")
    t_max, n_features, batch_size = int(shape[0]), int(shape[1]), int(shape[2])

    lengths_np = _to_int32_1d(lengths, "lengths")
    if int(lengths_np.shape[0]) != batch_size:
        raise BioCRRLError(
            f"lengths batch size {lengths_np.shape[0]} does not match traj_tfb B={batch_size}."
        )
    if batch_size > 0 and int(lengths_np.max()) > t_max:
        raise ValueError(f"Trajectory length T={t_max} < max(lengths)={int(lengths_np.max())}.")

    acc = SequencePoolAccumulator(
        n_features=n_features,
        lengths=lengths_np,
        washouts=washouts,
        mode=mode,
        out_dtype=out_dtype,
    )
    for t in range(t_max):
        acc.observe_step(t, traj_tfb[t])
    return acc.finalize()


def pool_prefix_trajectory(
    traj_tfb: np.ndarray | torch.Tensor,
    lengths: Any,
    prefix_fraction: float,
    out_dtype: str = "float32",
) -> np.ndarray:
    """Extract (B, F) prefix features at compute_prefix_index_0based without washout."""
    shape = getattr(traj_tfb, "shape", None)
    if shape is None or len(shape) != 3:
        raise BioCRRLError(f"traj_tfb must be 3D (T, F, B), got shape={shape!r}.")
    t_max, n_features, batch_size = int(shape[0]), int(shape[1]), int(shape[2])
    idx_0 = compute_prefix_index_0based(lengths, prefix_fraction)
    if int(idx_0.shape[0]) != batch_size:
        raise BioCRRLError(
            f"lengths batch size {idx_0.shape[0]} does not match traj_tfb B={batch_size}."
        )
    dtype_np = np.dtype(out_dtype)
    if batch_size == 0:
        return np.zeros((0, n_features), dtype=dtype_np)
    if int(idx_0.max()) >= t_max:
        raise ValueError(f"Prefix index {int(idx_0.max())} exceeds T_max={t_max}.")

    if isinstance(traj_tfb, torch.Tensor):
        b_idx = torch.arange(batch_size, dtype=torch.long, device=traj_tfb.device)
        t_idx = torch.as_tensor(idx_0, dtype=torch.long, device=traj_tfb.device)
        gathered = traj_tfb[t_idx, :, b_idx]
        return gathered.detach().cpu().numpy().astype(dtype_np, copy=False)

    if hasattr(traj_tfb, "numpy") and not isinstance(traj_tfb, np.ndarray):
        arr = np.asarray(traj_tfb.numpy())
    else:
        arr = np.asarray(traj_tfb)
    b_idx_np = np.arange(batch_size, dtype=np.intp)
    gathered_np = arr[idx_0, :, b_idx_np]
    return np.asarray(gathered_np, dtype=dtype_np)
