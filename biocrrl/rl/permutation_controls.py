"""Negative-control decorators around the sealed oracle, and the oracle builders (v14.3 §7.0)."""

from __future__ import annotations

from typing import Any

import numpy as np

from biocrrl.core.protocols import RewardOracle
from biocrrl.rl.oracle import CleanRewardOracle, _to_np


def permute_labels(y_labels: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic label permutation shared by the oracle and supervised experts."""
    return np.random.default_rng(int(seed)).permutation(_to_np(y_labels, np.int64, as_1d=True, name="y_labels"))


class LabelPermutedDecorator:
    """Negative-control oracle decorator built on deterministically permuted labels."""

    def __init__(self, oracle: RewardOracle, seed: int = 42) -> None:
        self._oracle, self._seed = oracle, int(seed)

    @classmethod
    def from_labels(
        cls, *, y_labels: np.ndarray, n_classes: int | None = None, t_eff: np.ndarray | None = None,
        seed: int = 42, **oracle_kwargs: Any,
    ) -> LabelPermutedDecorator:
        """Construct CleanRewardOracle on deterministically permuted training labels."""
        y_perm = permute_labels(y_labels, seed)
        return cls(CleanRewardOracle(y_labels=y_perm, n_classes=n_classes, t_eff=t_eff, **oracle_kwargs), seed=seed)

    def score_stopping(self, seq_ids: Any, actions: Any, tau: Any) -> Any:
        return self._oracle.score_stopping(seq_ids, actions, tau)

    def score_brier(self, seq_ids: Any, probs: Any) -> Any:
        return self._oracle.score_brier(seq_ids, probs)

    def score_routing_step(self, *args: Any) -> Any:
        return self._oracle.score_routing_step(*args)

    def score_smdp_forecast(self, seq_ids: Any, t_idx: Any, h_eff: Any, preds: Any) -> Any:
        return self._oracle.score_smdp_forecast(seq_ids, t_idx, h_eff, preds)

    def score_online_forecast(self, t_idx: int, u_pred_d: Any, sigma_target_sq: float) -> float:
        return self._oracle.score_online_forecast(t_idx, u_pred_d, sigma_target_sq)

    def score_routing(self, seq_ids: Any, experts: Any, log_p: Any, size_fracs: Any) -> Any:
        return self._oracle.score_routing(seq_ids, experts, log_p, size_fracs)

    @property
    def audit_log(self) -> dict[str, Any]:
        return {**self._oracle.audit_log, "permutation_mode": "label_permute"}


class RewardPermutedDecorator:
    """Negative-control oracle decoupling scalar rewards from trajectories/traces.

    No query ever gets its own reward back. A batch is deranged (one random cycle through all its
    members). A single reward is swapped with an earlier one from a pool, and the very first with a
    neutral 0.0; once the pool is full, each reward leaves it exactly once.
    """

    def __init__(self, oracle: RewardOracle, seed: int = 42, buffer_size: int = 64) -> None:
        self._oracle = oracle
        self._rng = np.random.default_rng(int(seed))
        self._pool_size = max(8, int(buffer_size))
        # Online forecast rewards have their own pool: they are on another scale than episode rewards.
        self._episode_pool: list[float] = []
        self._online_pool: list[float] = []

    def _swap_single(self, own: float, pool: list[float]) -> float:
        if not pool:
            pool.append(own)
            return 0.0
        j = int(self._rng.integers(0, len(pool)))
        swapped = pool[j]
        if len(pool) < self._pool_size:
            pool.append(own)
        else:
            pool[j] = own
        return swapped

    def _permute_rewards(self, raw: Any) -> np.ndarray:
        rewards = np.asarray(raw, dtype=np.float32).reshape(-1)
        if rewards.size == 1:
            return np.array([self._swap_single(float(rewards[0]), self._episode_pool)], dtype=np.float32)
        cycle = self._rng.permutation(rewards.size)
        deranged = np.empty_like(rewards)
        deranged[cycle] = rewards[np.roll(cycle, 1)]
        return deranged

    def score_stopping(self, seq_ids: Any, actions: Any, tau: Any) -> np.ndarray:
        return self._permute_rewards(self._oracle.score_stopping(seq_ids, actions, tau))

    def score_smdp_forecast(self, seq_ids: Any, t_idx: Any, h_eff: Any, preds: Any) -> np.ndarray:
        return self._permute_rewards(self._oracle.score_smdp_forecast(seq_ids, t_idx, h_eff, preds))

    def score_online_forecast(self, t_idx: int, u_pred_d: Any, sigma_target_sq: float) -> float:
        return self._swap_single(float(self._oracle.score_online_forecast(t_idx, u_pred_d, sigma_target_sq)), self._online_pool)

    def score_brier(self, seq_ids: Any, probs: Any) -> np.ndarray:
        return self._permute_rewards(self._oracle.score_brier(seq_ids, probs))

    def score_routing_step(self, *args: Any) -> np.ndarray:
        return self._permute_rewards(self._oracle.score_routing_step(*args))

    def score_routing(self, seq_ids: Any, experts: Any, log_p: Any, size_fracs: Any) -> np.ndarray:
        return self._permute_rewards(self._oracle.score_routing(seq_ids, experts, log_p, size_fracs))

    @property
    def audit_log(self) -> dict[str, Any]:
        return {**self._oracle.audit_log, "permutation_mode": "reward_permute"}


def build_classification_oracle(y_labels: np.ndarray, n_classes: int, **oracle_kwargs: Any) -> RewardOracle:
    """Build a sealed classification RewardOracle; keyword options are those of build_reward_oracle."""
    return build_reward_oracle(y_labels=y_labels, n_classes=n_classes, **oracle_kwargs)


def build_reward_oracle(
    *, y_labels: np.ndarray | None = None, n_classes: int | None = None,
    t_eff: np.ndarray | None = None, permutation_control: str = "none",
    seed: int = 42, **oracle_kwargs: Any,
) -> RewardOracle:
    """Build a sealed RewardOracle with optional negative-control permutation."""
    if permutation_control == "none":
        return CleanRewardOracle(y_labels=y_labels, n_classes=n_classes, t_eff=t_eff, **oracle_kwargs)
    if permutation_control == "label_permute":
        if y_labels is None:
            raise ValueError("permutation_control='label_permute' needs y_labels; it is undefined for forecasting, use 'reward_permute'.")
        return LabelPermutedDecorator.from_labels(y_labels=y_labels, n_classes=n_classes, t_eff=t_eff, seed=seed, **oracle_kwargs)
    if permutation_control == "reward_permute":
        return RewardPermutedDecorator(CleanRewardOracle(y_labels=y_labels, n_classes=n_classes, t_eff=t_eff, **oracle_kwargs), seed=seed)
    raise ValueError(f"Unsupported permutation_control {permutation_control!r}.")
