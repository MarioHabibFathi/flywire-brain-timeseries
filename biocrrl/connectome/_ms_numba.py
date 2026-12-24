"""Numba-accelerated uint64 open-addressed Maslov-Sneppen degree-preserving rewiring."""

from __future__ import annotations

from typing import Any

import numpy as np

_COMPILED_KERNEL: Any = None


def _get_ms_kernel() -> Any:
    """Lazily compile and cache the Numba Maslov-Sneppen rewiring kernel."""
    global _COMPILED_KERNEL
    if _COMPILED_KERNEL is not None:
        return _COMPILED_KERNEL

    from numba import njit

    @njit(cache=False)
    def _hash_u64(key: np.uint64, mask: np.uint64) -> np.uint64:
        return ((key ^ (key >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & mask

    @njit(cache=False)
    def _ht_contains(table: np.ndarray, mask: np.uint64, key: np.uint64) -> bool:
        empty = np.uint64(0xFFFFFFFFFFFFFFFF)
        idx = _hash_u64(key, mask)
        while True:
            cur = table[idx]
            if cur == empty:
                return False
            if cur == key:
                return True
            idx = (idx + np.uint64(1)) & mask

    @njit(cache=False)
    def _ht_insert(table: np.ndarray, mask: np.uint64, key: np.uint64) -> None:
        empty = np.uint64(0xFFFFFFFFFFFFFFFF)
        idx = _hash_u64(key, mask)
        while True:
            cur = table[idx]
            if cur == empty or cur == key:
                table[idx] = key
                return
            idx = (idx + np.uint64(1)) & mask

    @njit(cache=False)
    def _ht_delete(table: np.ndarray, mask: np.uint64, key: np.uint64) -> None:
        empty = np.uint64(0xFFFFFFFFFFFFFFFF)
        i = _hash_u64(key, mask)
        while True:
            cur = table[i]
            if cur == empty:
                return
            if cur == key:
                break
            i = (i + np.uint64(1)) & mask

        # Knuth Algorithm R backward-shift deletion (keeps empty slots truly EMPTY).
        j = i
        while True:
            j = (j + np.uint64(1)) & mask
            k_j = table[j]
            if k_j == empty:
                break
            nat_h = _hash_u64(k_j, mask)
            if ((j - nat_h) & mask) >= ((j - i) & mask):
                table[i] = k_j
                i = j
        table[i] = empty

    @njit(cache=False)
    def _ms_rewire_kernel(
        pre: np.ndarray,
        post: np.ndarray,
        table: np.ndarray,
        mask: np.uint64,
        swaps_per_edge: int,
        seed: int,
    ) -> int:
        n_edges = pre.shape[0]
        for idx in range(n_edges):
            key = (np.uint64(pre[idx]) << np.uint64(32)) | np.uint64(post[idx])
            _ht_insert(table, mask, key)

        target_swaps = np.int64(swaps_per_edge) * np.int64(n_edges)
        max_attempts = np.int64(40) * target_swaps
        if max_attempts < 100:
            max_attempts = np.int64(100)

        state = np.uint64(seed) ^ np.uint64(0x9E3779B97F4A7C15)
        if state == np.uint64(0):
            state = np.uint64(0xBF58476D1CE4E5B9)

        accepted = 0
        n_u64 = np.uint64(n_edges)
        n_minus_1_u64 = np.uint64(n_edges - 1)

        for _ in range(max_attempts):
            if accepted >= target_swaps:
                break

            state ^= state >> np.uint64(12)
            state ^= state << np.uint64(25)
            state ^= state >> np.uint64(27)
            r1 = state * np.uint64(0x2545F4914F6CDD1D)
            e1 = np.int64((r1 >> np.uint64(16)) % n_u64)

            state ^= state >> np.uint64(12)
            state ^= state << np.uint64(25)
            state ^= state >> np.uint64(27)
            r2 = state * np.uint64(0x2545F4914F6CDD1D)
            e2 = np.int64((r2 >> np.uint64(16)) % n_minus_1_u64)
            if e2 >= e1:
                e2 += 1

            a = pre[e1]
            b = post[e1]
            c = pre[e2]
            d = post[e2]
            if a == d or c == b or a == c or b == d:
                continue

            k_ad = (np.uint64(a) << np.uint64(32)) | np.uint64(d)
            if _ht_contains(table, mask, k_ad):
                continue
            k_cb = (np.uint64(c) << np.uint64(32)) | np.uint64(b)
            if _ht_contains(table, mask, k_cb):
                continue

            k_ab = (np.uint64(a) << np.uint64(32)) | np.uint64(b)
            k_cd = (np.uint64(c) << np.uint64(32)) | np.uint64(d)
            _ht_delete(table, mask, k_ab)
            _ht_delete(table, mask, k_cd)
            _ht_insert(table, mask, k_ad)
            _ht_insert(table, mask, k_cb)
            post[e1] = d
            post[e2] = b
            accepted += 1

        return int(accepted)

    _COMPILED_KERNEL = _ms_rewire_kernel
    return _COMPILED_KERNEL


def rewire_maslov_sneppen(
    pre_col: np.ndarray,
    post_row: np.ndarray,
    values: np.ndarray,
    swaps_per_edge: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Perform exact degree- and Dale-preserving Maslov-Sneppen directed edge swaps."""
    new_pre = np.array(pre_col, dtype=np.int32, copy=True)
    new_post = np.array(post_row, dtype=np.int32, copy=True)
    new_vals = np.array(values, dtype=np.float64, copy=True)

    n_edges = int(new_pre.shape[0])
    if new_post.shape[0] != n_edges or new_vals.shape[0] != n_edges:
        raise ValueError("pre_col, post_row, and values must have identical lengths.")
    if n_edges < 2 or swaps_per_edge <= 0:
        return new_pre, new_post, new_vals, 0

    table_size = 1
    min_cap = max(16, 4 * n_edges)
    while table_size < min_cap:
        table_size <<= 1
    mask = np.uint64(table_size - 1)
    table = np.full(table_size, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    kernel = _get_ms_kernel()
    accepted = int(kernel(new_pre, new_post, table, mask, int(swaps_per_edge), int(seed)))
    return new_pre, new_post, new_vals, accepted
