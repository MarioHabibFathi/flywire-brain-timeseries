"""Gymnasium single-stream stopping adapter over JaggedTrajectoryCache."""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from biocrrl.core.exceptions import RLIntegrityError
from biocrrl.core.protocols import RewardOracle
from biocrrl.rl.trajectory_cache import JaggedTrajectoryCache


class SingleStreamStoppingGymEnv(gym.Env[np.ndarray, int]):
    """Standard gymnasium.Env wrapper for single-episode stopping inspection."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        cache: JaggedTrajectoryCache,
        n_classes: int,
        oracle: RewardOracle | None = None,
        allowed_seq_ids: np.ndarray | None = None,
        seed: int = 42,
        include_probe: bool = False,
    ) -> None:
        super().__init__()
        if int(n_classes) < 2:
            raise ValueError(f"n_classes must be >= 2, got {n_classes}.")

        self.cache = cache
        self.n_classes = int(n_classes)
        self.n_actions = self.n_classes + 1
        self.wait_action = self.n_classes
        self.oracle = oracle
        self.include_probe = bool(include_probe)

        if allowed_seq_ids is None:
            self.allowed_seq_ids = np.arange(cache.n_sequences, dtype=np.int64)
        else:
            sids = np.asarray(allowed_seq_ids, dtype=np.int64).reshape(-1)
            if sids.size == 0 or int(sids.min()) < 0 or int(sids.max()) >= cache.n_sequences:
                raise ValueError("allowed_seq_ids must be non-empty and within cache bounds.")
            self.allowed_seq_ids = sids

        extra = (
            int(cache.probe_probs.shape[1])
            if (self.include_probe and cache.probe_probs is not None)
            else 0
        )
        self.obs_dim = cache.d_proj + 1 + extra
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.n_actions)

        self._rng = np.random.default_rng(int(seed))
        self._seq_id: int = int(self.allowed_seq_ids[0])
        self._cursor: int = 0
        self._terminated: bool = True

    def _current_obs_and_tau(self) -> tuple[np.ndarray, float]:
        obs_b, tau_b = self.cache.gather_obs(
            np.array([self._seq_id], dtype=np.int64),
            np.array([self._cursor], dtype=np.int32),
            include_probe=self.include_probe,
        )
        return obs_b[0], float(tau_b[0])

    def _current_mask(self) -> np.ndarray:
        mask = np.ones(self.n_actions, dtype=bool)
        if self._terminated:
            mask[self.wait_action] = False
        else:
            mask[self.wait_action] = self._cursor < int(self.cache.t_eff[self._seq_id] - 1)
        return mask

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset environment to a selected or randomly sampled sequence."""
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

        if options is not None and "seq_id" in options:
            sid = int(options["seq_id"])
            if sid < 0 or sid >= self.cache.n_sequences:
                raise ValueError(f"seq_id={sid} out of bounds [0, {self.cache.n_sequences}).")
            self._seq_id = sid
        else:
            idx = int(self._rng.integers(0, int(self.allowed_seq_ids.size)))
            self._seq_id = int(self.allowed_seq_ids[idx])

        self._cursor = 0
        self._terminated = False
        obs, tau = self._current_obs_and_tau()
        return obs, {"action_mask": self._current_mask(), "seq_id": self._seq_id, "tau": tau}

    def step(
        self, action: int | np.integer
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance single-stream stopping episode by one decision step."""
        if self._terminated:
            raise RLIntegrityError("step() called on terminated episode; call reset() first.")

        act = int(action)
        if act < 0 or act >= self.n_actions:
            raise RLIntegrityError(f"Action {act} out of range [0, {self.n_actions}).")

        t_eff_i = int(self.cache.t_eff[self._seq_id])
        at_terminal = self._cursor >= (t_eff_i - 1)
        if act == self.wait_action and at_terminal:
            raise RLIntegrityError("WAIT action selected at terminal step where WAIT is masked.")

        tau_cur = float(self._cursor) / float(max(1, t_eff_i - 1))
        if self.oracle is None:
            reward = 0.0
        else:
            reward = float(
                np.asarray(self.oracle.score_stopping(self._seq_id, act, tau_cur)).reshape(-1)[0]
            )

        terminated = act != self.wait_action
        if terminated:
            self._terminated = True
        else:
            self._cursor += 1

        obs, _ = self._current_obs_and_tau()
        info = {
            "action_mask": self._current_mask(),
            "seq_id": self._seq_id,
            "tau": tau_cur,
        }
        return obs, reward, terminated, False, info
