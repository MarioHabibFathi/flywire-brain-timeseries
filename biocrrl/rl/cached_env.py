"""Vectorised cached environments for active stopping and expert routing (v14.3 §7.1, §7.6)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import torch

from biocrrl.core.exceptions import RLIntegrityError
from biocrrl.core.protocols import RewardOracle
from biocrrl.rl.trajectory_cache import JaggedTrajectoryCache


def _to_actions_1d(actions: Any, n_envs: int, n_actions: int) -> np.ndarray:
    if isinstance(actions, torch.Tensor):
        arr = actions.detach().cpu().numpy()
    elif hasattr(actions, "numpy") and not isinstance(actions, np.ndarray):
        arr = np.asarray(actions.numpy())
    else:
        arr = np.asarray(actions)
    out = np.asarray(arr, dtype=np.int64).reshape(-1)
    if out.shape != (n_envs,):
        raise RLIntegrityError(f"Expected actions shape ({n_envs},), got {out.shape}.")
    if int(out.min()) < 0 or int(out.max()) >= n_actions:
        raise RLIntegrityError(f"Actions must lie in [0, {n_actions}).")
    return out


def _resolve_allowed_ids(allowed_seq_ids: np.ndarray | None, n_sequences: int) -> np.ndarray:
    if allowed_seq_ids is None:
        return np.arange(n_sequences, dtype=np.int64)
    sids = np.asarray(allowed_seq_ids, dtype=np.int64).reshape(-1)
    if sids.size == 0 or int(sids.min()) < 0 or int(sids.max()) >= n_sequences:
        raise ValueError("allowed_seq_ids must be non-empty and within cache bounds.")
    return sids


class CachedStoppingBatchEnv:
    """Vectorised n_envs active-listening stopping environment over JaggedTrajectoryCache."""

    def __init__(
        self,
        cache: JaggedTrajectoryCache,
        oracle: RewardOracle,
        n_classes: int,
        allowed_seq_ids: np.ndarray | None = None,
        n_envs: int = 32,
        seed: int = 42,
        include_probe: bool = False,
    ) -> None:
        if int(n_classes) < 2 or int(n_envs) < 1:
            raise ValueError("n_classes must be >= 2 and n_envs must be >= 1.")
        self.cache, self.oracle = cache, oracle
        self.n_classes, self.n_actions, self.wait_action = int(n_classes), int(n_classes) + 1, int(n_classes)
        self.n_envs, self.include_probe = int(n_envs), bool(include_probe)
        extra = int(cache.probe_probs.shape[1]) if (self.include_probe and cache.probe_probs is not None) else 0
        self.obs_dim = cache.d_proj + 1 + extra
        self.allowed_seq_ids = _resolve_allowed_ids(allowed_seq_ids, cache.n_sequences)
        self._rng = np.random.default_rng(int(seed))
        self.active_seq_ids = np.zeros(self.n_envs, dtype=np.int64)
        self.cursors = np.zeros(self.n_envs, dtype=np.int32)

    def _sample_seq_ids(self, count: int) -> np.ndarray:
        return self.allowed_seq_ids[self._rng.integers(0, int(self.allowed_seq_ids.size), size=count)]

    def _compute_mask(self) -> np.ndarray:
        mask = np.ones((self.n_envs, self.n_actions), dtype=bool)
        mask[:, self.wait_action] = self.cursors < (self.cache.t_eff[self.active_seq_ids] - 1)
        return mask

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Reset all n_envs slots with freshly sampled allowed sequences."""
        self.active_seq_ids = self._sample_seq_ids(self.n_envs)
        self.cursors.fill(0)
        obs, _ = self.cache.gather_obs(self.active_seq_ids, self.cursors, include_probe=self.include_probe)
        return obs, self._compute_mask()

    def step(
        self, actions: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Advance vectorised environments by one step and auto-reset committed slots."""
        act = _to_actions_1d(actions, self.n_envs, self.n_actions)
        t_eff_active = self.cache.t_eff[self.active_seq_ids]
        if np.any((act == self.wait_action) & (self.cursors >= (t_eff_active - 1))):
            raise RLIntegrityError("WAIT action selected at terminal step where WAIT is masked.")

        current_tau = (
            self.cursors.astype(np.float32) / np.maximum(1.0, (t_eff_active - 1).astype(np.float32))
        ).astype(np.float32, copy=False)
        rewards = np.asarray(self.oracle.score_stopping(self.active_seq_ids, act, current_tau), dtype=np.float32)
        dones = act != self.wait_action

        info: dict[str, Any] = {
            "completed_tau": current_tau[dones] if np.any(dones) else np.empty(0, dtype=np.float32),
            "completed_earliness": np.empty(0, dtype=np.float32),
        }
        if np.any(dones):
            done_sids = self.active_seq_ids[dones]
            info["completed_earliness"] = (
                self.cache.washouts[done_sids] + 1 + self.cursors[dones]
            ).astype(np.float32) / self.cache.lengths[done_sids].astype(np.float32)
            info["completed_seq_ids"] = done_sids
            info["completed_actions"] = act[dones]

        if np.any(~dones):
            self.cursors[~dones] += 1
        if np.any(dones):
            self.active_seq_ids[dones] = self._sample_seq_ids(int(np.sum(dones)))
            self.cursors[dones] = 0

        next_obs, _ = self.cache.gather_obs(self.active_seq_ids, self.cursors, include_probe=self.include_probe)
        return next_obs, self._compute_mask(), rewards, dones, info


def evaluate_stopping_policy_greedy(
    cache: JaggedTrajectoryCache,
    n_classes: int,
    greedy_action_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    seq_ids: np.ndarray | None = None,
    include_probe: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a stopping policy in vectorised lockstep over seq_ids."""
    c_count, wait_action = int(n_classes), int(n_classes)
    eval_ids = _resolve_allowed_ids(seq_ids, cache.n_sequences) if seq_ids is not None else np.arange(cache.n_sequences, dtype=np.int64)
    m_seq = int(eval_ids.size)
    pred_cls = np.empty(m_seq, dtype=np.int64)
    tau_stop = np.empty(m_seq, dtype=np.float32)
    full_earliness = np.empty(m_seq, dtype=np.float32)
    t_eff_eval = cache.t_eff[eval_ids]
    active = np.ones(m_seq, dtype=bool)
    cursor = 0

    while bool(np.any(active)):
        act_idx = np.flatnonzero(active)
        cur_vec = np.full(act_idx.size, cursor, dtype=np.int32)
        obs, tau_vec = cache.gather_obs(eval_ids[act_idx], cur_vec, include_probe=include_probe)
        mask = np.ones((act_idx.size, c_count + 1), dtype=bool)
        mask[:, wait_action] = cursor < (t_eff_eval[act_idx] - 1)

        actions = np.asarray(greedy_action_fn(obs, mask), dtype=np.int64).reshape(-1)
        if actions.shape != (act_idx.size,):
            raise RLIntegrityError("greedy_action_fn returned mismatched action batch size.")
        if np.any((actions == wait_action) & (~mask[:, wait_action])):
            raise RLIntegrityError("WAIT action selected at terminal step where WAIT is masked.")

        commit_local = actions != wait_action
        if np.any(commit_local):
            done_global = act_idx[commit_local]
            pred_cls[done_global] = actions[commit_local]
            tau_stop[done_global] = tau_vec[commit_local]
            done_sids = eval_ids[done_global]
            full_earliness[done_global] = (
                cache.washouts[done_sids] + 1 + cursor
            ).astype(np.float32) / cache.lengths[done_sids].astype(np.float32)
            active[done_global] = False
        cursor += 1

    return pred_cls, tau_stop, full_earliness


def routing_preview_cursors(t_eff: np.ndarray) -> np.ndarray:
    """Post-washout step at which `route_every="sequence"` decides: the end of the first 25%."""
    return np.maximum(0, np.floor(0.25 * np.asarray(t_eff, dtype=np.float64)).astype(np.int64) - 1)


class CachedRoutingBatchEnv:
    """Vectorised n_envs expert-routing environment over OOF log-probs (Strategy 5).

    `step` routing decides at every step and is rewarded at every step, so that credit does not have
    to travel back over hundreds of steps. `sequence` routing is one decision at the 25% preview,
    which then holds for the whole sequence. Both return the episode reward of v14.3 §7.6 in total.
    """

    def __init__(
        self,
        cache: JaggedTrajectoryCache,
        oracle: RewardOracle,
        expert_size_fracs: np.ndarray,
        allowed_seq_ids: np.ndarray | None = None,
        n_envs: int = 32,
        seed: int = 42,
        route_every: Literal["step", "sequence"] = "step",
    ) -> None:
        if cache.oof_log_probs is None:
            raise RLIntegrityError("CachedRoutingBatchEnv requires cache.oof_log_probs.")
        if route_every not in ("step", "sequence"):
            raise ValueError(f"Unsupported route_every mode {route_every!r}.")
        self.cache, self.oracle, self.oof_log_probs = cache, oracle, cache.oof_log_probs
        self.n_experts, self.n_classes = int(self.oof_log_probs.shape[1]), int(self.oof_log_probs.shape[2])
        self.expert_size_fracs = np.asarray(expert_size_fracs, dtype=np.float32).reshape(-1)
        if self.expert_size_fracs.shape != (self.n_experts,):
            raise ValueError("expert_size_fracs length must match number of experts.")
        self.n_envs, self.route_every = int(n_envs), route_every
        self.obs_dim = cache.d_proj + 1 + self.n_experts
        self.allowed_seq_ids = _resolve_allowed_ids(allowed_seq_ids, cache.n_sequences)
        self._rng = np.random.default_rng(int(seed))
        self._start = routing_preview_cursors(cache.t_eff) if route_every == "sequence" else np.zeros(cache.n_sequences, dtype=np.int64)
        self.active_seq_ids = np.zeros(self.n_envs, dtype=np.int64)
        self.cursors = np.zeros(self.n_envs, dtype=np.int32)
        self._prev_expert = np.full(self.n_envs, -1, dtype=np.int64)
        self._sum_log_p = np.zeros((self.n_envs, self.n_classes), dtype=np.float64)

    def _start_episodes(self, slots: np.ndarray) -> None:
        picks = self._rng.integers(0, int(self.allowed_seq_ids.size), size=int(slots.size))
        self.active_seq_ids[slots] = self.allowed_seq_ids[picks]
        self.cursors[slots] = self._start[self.active_seq_ids[slots]]
        self._prev_expert[slots] = -1
        self._sum_log_p[slots] = 0.0

    def _build_obs(self) -> tuple[np.ndarray, np.ndarray]:
        base_obs, _ = self.cache.gather_obs(self.active_seq_ids, self.cursors, include_probe=False)
        prev_onehot = (self._prev_expert[:, None] == np.arange(self.n_experts)).astype(np.float32)
        return np.concatenate([base_obs, prev_onehot], axis=1), np.ones((self.n_envs, self.n_experts), dtype=bool)

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Reset all n_envs routing slots."""
        self._start_episodes(np.arange(self.n_envs))
        return self._build_obs()

    def _score_sequences(self, act: np.ndarray) -> np.ndarray:
        """Score whole sequences read by one expert each."""
        spans = [slice(int(self.cache.offsets[sid]), int(self.cache.offsets[sid + 1])) for sid in self.active_seq_ids]
        experts = [np.full(span.stop - span.start, a, dtype=np.int64) for span, a in zip(spans, act, strict=True)]
        return self.oracle.score_routing(
            self.active_seq_ids, experts, [self.oof_log_probs[span, a, :] for span, a in zip(spans, act, strict=True)],
            [self.expert_size_fracs[e] for e in experts],
        )

    def step(self, actions: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Advance routing episodes; every reward comes from the sealed oracle."""
        act = _to_actions_1d(actions, self.n_envs, self.n_experts)
        if self.route_every == "sequence":
            rewards, dones = self._score_sequences(act), np.ones(self.n_envs, dtype=bool)
        else:
            t_eff = self.cache.t_eff[self.active_seq_ids]
            step_lp = self.oof_log_probs[self.cache.offsets[self.active_seq_ids] + self.cursors, act, :]
            self._sum_log_p += step_lp
            dones = self.cursors >= (t_eff - 1)
            rewards = self.oracle.score_routing_step(
                self.active_seq_ids, act, self._prev_expert, step_lp, self.expert_size_fracs[act], t_eff,
                np.where(dones[:, None], self._sum_log_p, np.nan),
            )
            self._prev_expert = act.copy()
            self.cursors[~dones] += 1
        rewards = np.asarray(rewards, dtype=np.float32)
        if np.any(dones):
            self._start_episodes(np.flatnonzero(dones))
        next_obs, next_mask = self._build_obs()
        return next_obs, next_mask, rewards, dones, {}
