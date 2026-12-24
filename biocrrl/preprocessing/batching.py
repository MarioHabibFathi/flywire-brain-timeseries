"""Short-series-safe washout computation and (T_max, D, B) batch collation."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import torch

from biocrrl.core.contracts import PaddedSequenceBatch
from biocrrl.preprocessing.normaliser import normalize_input_collection


def _compute_washout_array(arr: np.ndarray) -> np.ndarray:
    """Apply piecewise safe washout formula (v14.3 §3.5) to integer array."""
    if arr.size == 0:
        raise ValueError("lengths cannot be empty.")
    if np.any(arr < 1):
        raise ValueError("All sequence lengths must be >= 1.")

    out = np.zeros(arr.shape, dtype=np.int32)
    mid = (arr >= 4) & (arr < 9)
    out[mid] = (arr[mid] - 4).astype(np.int32)

    long_mask = arr >= 9
    if np.any(long_mask):
        scaled = np.floor(0.1 * arr[long_mask]).astype(np.int32)
        out[long_mask] = np.minimum(50, np.maximum(5, scaled))
    return out


def compute_safe_washout(
    lengths: int | np.ndarray | torch.Tensor,
) -> int | np.ndarray | torch.Tensor:
    """Compute piecewise short-series-safe washout steps (v14.3 §3.5).

    Rules:
    - T_i >= 9: min(50, max(5, floor(0.1 * T_i)))
    - 4 <= T_i < 9: max(0, T_i - 4)
    - 1 <= T_i < 4: 0
    - T_i < 1: raises ValueError
    """
    if isinstance(lengths, (int, np.integer)):
        t_len = int(lengths)
        if t_len < 1:
            raise ValueError(f"Sequence length must be >= 1, got {t_len}.")
        if t_len >= 9:
            return min(50, max(5, t_len // 10))
        if t_len >= 4:
            return t_len - 4
        return 0

    if isinstance(lengths, torch.Tensor):
        if lengths.numel() == 0:
            raise ValueError("lengths tensor cannot be empty.")
        arr = lengths.detach().cpu().to(torch.int64).numpy()
        wash_np = _compute_washout_array(arr)
        return torch.from_numpy(wash_np).to(device=lengths.device, dtype=torch.int32)

    arr = np.asarray(lengths, dtype=np.int64)
    return _compute_washout_array(arr)


def collate_padded_batch(
    sequences: Sequence[np.ndarray] | np.ndarray,
    seq_ids: Sequence[int] | np.ndarray | None = None,
    device: str | torch.device = "cpu",
) -> PaddedSequenceBatch:
    """Collate sequences into a contiguous (T_max, D, B) PaddedSequenceBatch."""
    items = normalize_input_collection(sequences)
    batch_size = len(items)
    d_channels = items[0].shape[0]
    lengths_np = np.array([arr.shape[1] for arr in items], dtype=np.int32)
    t_max = int(lengths_np.max())
    washouts_np = _compute_washout_array(lengths_np.astype(np.int64))

    if seq_ids is None:
        seq_ids_np = np.arange(batch_size, dtype=np.int64)
    else:
        seq_ids_np = np.asarray(seq_ids, dtype=np.int64)
        if seq_ids_np.shape != (batch_size,):
            raise ValueError(
                f"seq_ids must have shape ({batch_size},), got {seq_ids_np.shape}."
            )

    u_cpu = torch.zeros((t_max, d_channels, batch_size), dtype=torch.float32)
    for b_idx, arr in enumerate(items):
        t_i = arr.shape[1]
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        u_cpu[:t_i, :, b_idx] = torch.from_numpy(arr_f32).transpose(0, 1)

    target_device = torch.device(device)
    u = u_cpu.to(device=target_device).contiguous()
    lengths_t = torch.from_numpy(lengths_np).to(device=target_device)
    washouts_t = torch.from_numpy(washouts_np).to(device=target_device)
    seq_ids_t = torch.from_numpy(seq_ids_np).to(device=target_device)
    return PaddedSequenceBatch(
        u=u,
        lengths=lengths_t,
        washouts=washouts_t,
        seq_ids=seq_ids_t,
    )


def iter_padded_batches(
    X: Any,
    batch_size: int = 32,
    seq_ids: np.ndarray | None = None,
    shuffle: bool = False,
    rng: np.random.Generator | None = None,
    device: str | torch.device = "cpu",
) -> Iterator[PaddedSequenceBatch]:
    """Yield contiguous PaddedSequenceBatch mini-batches over X."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    items = normalize_input_collection(X)
    n_cases = len(items)
    if seq_ids is None:
        all_seq_ids = np.arange(n_cases, dtype=np.int64)
    else:
        all_seq_ids = np.asarray(seq_ids, dtype=np.int64)
        if all_seq_ids.shape != (n_cases,):
            raise ValueError(
                f"seq_ids must have shape ({n_cases},), got {all_seq_ids.shape}."
            )

    order = np.arange(n_cases, dtype=np.int64)
    if shuffle:
        generator = rng if rng is not None else np.random.default_rng()
        generator.shuffle(order)

    for start in range(0, n_cases, batch_size):
        batch_idx = order[start : start + batch_size]
        batch_items = [items[int(idx)] for idx in batch_idx]
        yield collate_padded_batch(
            batch_items,
            seq_ids=all_seq_ids[batch_idx],
            device=device,
        )
