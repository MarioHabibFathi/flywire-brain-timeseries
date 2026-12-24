"""Sealed reward oracle for Bio-CR-RL (v14.3 §7.0, §7.1, §7.6)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from biocrrl.core.exceptions import RLIntegrityError
from biocrrl.reservoir.plasticity import normalised_forecast_reward


def _to_np(values: Any, dtype: Any, *, as_1d: bool = False, name: str = "value") -> np.ndarray:
    """Convert scalar, NumPy array, or backend tensor into a contiguous NumPy array."""
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy()
    elif hasattr(values, "numpy") and not isinstance(values, np.ndarray):
        arr = np.asarray(values.numpy())
    else:
        arr = np.asarray(values)
    if not as_1d:
        return np.asarray(arr, dtype=dtype)
    out = np.atleast_1d(np.asarray(arr, dtype=dtype)).reshape(-1)
    if out.size == 0:
        raise RLIntegrityError(f"{name} cannot be empty.")
    return np.ascontiguousarray(out, dtype=dtype)


def _broadcast_int(values: Any, batch_size: int, name: str) -> np.ndarray:
    arr = _to_np(values, np.int64, as_1d=True, name=name)
    if arr.size == 1 and batch_size > 1:
        return np.full(batch_size, int(arr[0]), dtype=np.int64)
    if arr.size != batch_size:
        raise RLIntegrityError(f"{name} batch length {arr.size} != {batch_size}.")
    return arr


def compute_prior_balanced_class_weights(
    y_labels: np.ndarray, n_classes: int, r_max: float = 10.0
) -> np.ndarray:
    """Compute bounded prior-balanced class weights w_tilde (sum_c P(c)*w_tilde(c) = 1)."""
    c_count = int(n_classes)
    if c_count < 1 or float(r_max) <= 0.0:
        raise ValueError("n_classes must be >= 1 and r_max must be positive.")
    y_arr = _to_np(y_labels, np.int64, as_1d=True, name="y_labels")
    if int(y_arr.min()) < 0 or int(y_arr.max()) >= c_count:
        raise ValueError(f"y_labels must lie in [0, {c_count}).")
    counts = np.bincount(y_arr, minlength=c_count).astype(np.float64)
    priors = np.maximum(counts / max(1.0, float(y_arr.size)), 1e-12)
    w_raw = np.minimum(1.0 / (float(c_count) * priors), float(r_max))
    return (w_raw / max(float(np.sum(priors * w_raw)), 1e-12)).astype(np.float64)


class CleanRewardOracle:
    """Sealed reward oracle holding private ground-truth targets (Law 5)."""

    def __init__(
        self,
        *,
        y_labels: np.ndarray | None = None,
        n_classes: int | None = None,
        t_eff: np.ndarray | None = None,
        c_wait: float = 0.1,
        r_floor: float = 1.0,
        gamma_time: float = 0.0,
        r_max: float = 10.0,
        forecast_targets_dt: np.ndarray | None = None,
        sigma_train: float = 1.0,
        gamma_f: float = 0.999,
        c_obs: float = 0.05,
        c_switch: float = 0.05,
        c_size: float = 0.05,
        alpha_step: float = 0.25,
    ) -> None:
        self._c_wait, self._r_floor, self._gamma_time = float(c_wait), float(r_floor), float(gamma_time)
        self._r_max, self._sigma_train, self._gamma_f = float(r_max), float(sigma_train), float(gamma_f)
        self._c_obs, self._c_switch, self._c_size = float(c_obs), float(c_switch), float(c_size)
        self._alpha_step = float(alpha_step)

        self.__y_secret: np.ndarray | None = None
        self.__t_eff: np.ndarray | None = None
        self._n_classes: int | None = None
        self._w_tilde: np.ndarray | None = None
        if y_labels is not None:
            y_arr = _to_np(y_labels, np.int64, as_1d=True, name="y_labels").copy()
            c_count = int(y_arr.max()) + 1 if n_classes is None else int(n_classes)
            if c_count < 2:
                raise ValueError(f"Classification oracle requires n_classes >= 2, got {c_count}.")
            self.__y_secret, self._n_classes = y_arr, c_count
            self._w_tilde = compute_prior_balanced_class_weights(y_arr, c_count, r_max=self._r_max)
            if t_eff is not None:
                t_arr = _to_np(t_eff, np.float64, as_1d=True, name="t_eff").copy()
                if t_arr.shape != y_arr.shape:
                    raise ValueError(f"t_eff shape {t_arr.shape} != y_labels shape {y_arr.shape}.")
                self.__t_eff = t_arr

        self.__forecast_targets: np.ndarray | None = None
        if forecast_targets_dt is not None:
            u_arr = np.array(forecast_targets_dt, dtype=np.float64, copy=True)
            if u_arr.ndim not in (2, 3):
                raise ValueError(f"forecast_targets_dt must be 2D or 3D, got {u_arr.shape}.")
            self.__forecast_targets = u_arr

        self._stopping_queries = self._smdp_queries = self._routing_queries = self._online_queries = 0

    def _task_reward_arrays(self, c_hat: np.ndarray, c_star: int) -> np.ndarray:
        assert self._w_tilde is not None and self._n_classes is not None
        w_c = float(self._w_tilde[c_star])
        return np.where(c_hat == c_star, w_c, -w_c / float(max(1, self._n_classes - 1))).astype(np.float64)

    def score_stopping(self, seq_ids: Any, actions: Any, tau: Any) -> np.ndarray:
        """Score stopping actions (0..C-1 commit, C wait) without exposing labels."""
        if self.__y_secret is None or self._n_classes is None or self._w_tilde is None:
            raise RLIntegrityError("Stopping oracle has no classification targets configured.")
        ids = _to_np(seq_ids, np.int64, as_1d=True, name="seq_ids")
        act = _to_np(actions, np.int64, as_1d=True, name="actions")
        tau_arr = _to_np(tau, np.float64, as_1d=True, name="tau")
        if tau_arr.size == 1 and ids.size > 1:
            tau_arr = np.full(ids.shape, float(tau_arr[0]), dtype=np.float64)
        if act.shape != ids.shape or tau_arr.shape != ids.shape:
            raise RLIntegrityError("seq_ids, actions, and tau must have matching batch length.")

        n_seq, c_count = int(self.__y_secret.size), self._n_classes
        if int(ids.min()) < 0 or int(ids.max()) >= n_seq:
            raise RLIntegrityError(f"seq_ids out of range [0, {n_seq}).")
        if int(act.min()) < 0 or int(act.max()) > c_count:
            raise RLIntegrityError(f"actions must lie in [0, {c_count}].")

        c_star = self.__y_secret[ids]
        t_eff_i = np.ones(ids.shape, dtype=np.float64) if self.__t_eff is None else np.maximum(self.__t_eff[ids], 1.0)
        rewards = np.empty(ids.shape, dtype=np.float64)
        wait_m, ok_m = act == c_count, act == c_star
        bad_m = (act < c_count) & (~ok_m)

        if np.any(wait_m):
            rewards[wait_m] = -self._c_wait / t_eff_i[wait_m]
        if np.any(ok_m):
            tf: Any = 1.0 if (self._gamma_time == 0.0 or self._r_floor == 1.0) else (
                self._r_floor + (1.0 - self._r_floor) * (np.clip(1.0 - tau_arr[ok_m], 0.0, 1.0) ** self._gamma_time)
            )
            rewards[ok_m] = self._w_tilde[c_star[ok_m]] * tf
        if np.any(bad_m):
            rewards[bad_m] = -self._w_tilde[c_star[bad_m]] / float(max(1, c_count - 1))

        self._stopping_queries += int(ids.size)
        return rewards.astype(np.float32)

    def score_brier(self, seq_ids: Any, probs: Any) -> np.ndarray:
        """Score class probabilities (B, C) with 1 - ||onehot(y) - p||^2, in [-1, 1] (v14.3 §7.2)."""
        if self.__y_secret is None or self._n_classes is None:
            raise RLIntegrityError("Brier oracle has no classification targets configured.")
        ids = _to_np(seq_ids, np.int64, as_1d=True, name="seq_ids")
        p = np.atleast_2d(_to_np(probs, np.float64))
        if p.shape != (ids.size, self._n_classes) or int(ids.min()) < 0 or int(ids.max()) >= int(self.__y_secret.size):
            raise RLIntegrityError(f"probs must have shape ({ids.size}, {self._n_classes}) for valid seq_ids, got {p.shape}.")
        self._stopping_queries += int(ids.size)
        return (1.0 - np.sum((np.eye(self._n_classes)[self.__y_secret[ids]] - p) ** 2, axis=1)).astype(np.float32)

    def score_smdp_forecast(self, seq_ids: Any, t_idx: Any, h_eff: Any, preds: Any) -> np.ndarray:
        """Score adaptive SMDP forecasting horizon selections (v14.3 §7.1.B)."""
        if self.__forecast_targets is None:
            raise RLIntegrityError("Forecast oracle has no forecast targets configured.")
        pred_arr = _to_np(preds, np.float64)
        if pred_arr.ndim == 2:
            pred_arr = pred_arr[None, :, :]
        if pred_arr.ndim != 3:
            raise RLIntegrityError(f"preds must be 2D (D, H) or 3D (B, D, H), got {pred_arr.shape}.")

        batch_size, n_dim, h_max = pred_arr.shape
        ids = _broadcast_int(seq_ids, batch_size, "seq_ids")
        t_arr, h_arr = _broadcast_int(t_idx, batch_size, "t_idx"), _broadcast_int(h_eff, batch_size, "h_eff")
        denom = np.sqrt(float(n_dim)) * self._sigma_train + 1e-8
        rewards = np.empty(batch_size, dtype=np.float64)

        for b in range(batch_size):
            u_dt = self.__forecast_targets if self.__forecast_targets.ndim == 2 else self.__forecast_targets[int(ids[b])]
            t0, h_b = int(t_arr[b]), int(h_arr[b])
            if u_dt.shape[0] != n_dim or h_b < 1 or h_b > h_max or t0 < -1 or t0 + h_b >= u_dt.shape[1]:
                raise RLIntegrityError("Invalid SMDP forecast target slice or horizon.")
            e_h = np.linalg.norm(u_dt[:, t0 + 1 : t0 + 1 + h_b] - pred_arr[b, :, :h_b], axis=0) / denom
            rewards[b] = -float(np.sum((self._gamma_f ** np.arange(h_b, dtype=np.float64)) * e_h)) - self._c_obs

        self._smdp_queries += batch_size
        return rewards.astype(np.float32)

    def score_online_forecast(self, t_idx: int, u_pred_d: Any, sigma_target_sq: float) -> float:
        """Score one online 1-step forecast of target column t_idx (v14.3 §7.2)."""
        targets, t = self.__forecast_targets, int(t_idx)
        if targets is None or targets.ndim != 2:
            raise RLIntegrityError("Online forecast scoring requires 2D (D, T) forecast targets.")
        pred = _to_np(u_pred_d, np.float64, as_1d=True, name="u_pred_d")
        if not 0 <= t < targets.shape[1] or pred.size != targets.shape[0]:
            raise RLIntegrityError("Invalid online forecast step or prediction size.")
        self._online_queries += 1
        return normalised_forecast_reward(targets[:, t], pred, sigma_target_sq, self._r_max)

    def score_routing(self, seq_ids: Any, experts: Any, log_p: Any, size_fracs: Any) -> np.ndarray:
        """Score episode-level expert routing trajectories (v14.3 §7.6)."""
        if self.__y_secret is None or self._n_classes is None or self._w_tilde is None:
            raise RLIntegrityError("Routing oracle has no classification targets configured.")
        ids = _to_np(seq_ids, np.int64, as_1d=True, name="seq_ids")
        if int(ids.min()) < 0 or int(ids.max()) >= int(self.__y_secret.size):
            raise RLIntegrityError("seq_ids out of range.")

        if isinstance(experts, (list, tuple)):
            exp_list = [_to_np(e, np.int64, as_1d=True, name="experts") for e in experts]
            lp_list = [_to_np(lp, np.float64) for lp in log_p]
            sf_list = [_to_np(sf, np.float64, as_1d=True, name="size_fracs") for sf in size_fracs]
        else:
            ea, la, sa = _to_np(experts, np.int64), _to_np(log_p, np.float64), _to_np(size_fracs, np.float64)
            exp_list = [ea] if ea.ndim == 1 else [ea[b] for b in range(ea.shape[0])]
            lp_list = [la] if ea.ndim == 1 else [la[b] for b in range(la.shape[0])]
            sf_list = [sa] if ea.ndim == 1 else [sa[b] for b in range(sa.shape[0])]

        batch_size = int(ids.size)
        if not (len(exp_list) == len(lp_list) == len(sf_list) == batch_size):
            raise RLIntegrityError("Routing batch sizes mismatch.")

        rewards = np.empty(batch_size, dtype=np.float64)
        for b in range(batch_size):
            c_star = int(self.__y_secret[int(ids[b])])
            exp_b, lp_b, sf_b = exp_list[b], lp_list[b], sf_list[b]
            t_len = int(exp_b.size)
            if t_len < 1 or lp_b.shape[0] != t_len or sf_b.size != t_len:
                raise RLIntegrityError("Inconsistent routing episode trajectory lengths.")
            r_seq = float(self._task_reward_arrays(np.array([int(np.argmax(np.mean(lp_b, axis=0)))]), c_star)[0])
            r_step = float(np.mean(self._task_reward_arrays(np.argmax(lp_b, axis=1), c_star)))
            n_sw = int(np.sum(exp_b[1:] != exp_b[:-1])) if t_len > 1 else 0
            rewards[b] = (
                (1.0 - self._alpha_step) * r_seq
                + self._alpha_step * r_step
                - self._c_switch * (float(n_sw) / float(t_len))
                - self._c_size * float(np.mean(sf_b))
            )

        self._routing_queries += batch_size
        return rewards.astype(np.float32)

    def score_routing_step(
        self, seq_ids: Any, experts: Any, prev_experts: Any, log_p: Any, size_fracs: Any, t_eff: Any, final_log_p: Any,
    ) -> np.ndarray:
        """Score one routing step per environment; over an episode the scores add up to score_routing.

        prev_experts is -1 on the first step. final_log_p (B, C) holds the summed step log-probs of the
        episodes that end now and NaN rows for the others, which get no sequence term yet.
        """
        if self.__y_secret is None or self._n_classes is None or self._w_tilde is None:
            raise RLIntegrityError("Routing oracle has no classification targets configured.")
        ids, exp = _to_np(seq_ids, np.int64, as_1d=True, name="seq_ids"), _to_np(experts, np.int64, as_1d=True, name="experts")
        prev, steps = _to_np(prev_experts, np.int64, as_1d=True), _to_np(t_eff, np.float64, as_1d=True)
        lp, final, sizes = _to_np(log_p, np.float64), _to_np(final_log_p, np.float64), _to_np(size_fracs, np.float64, as_1d=True)
        rewards = np.empty(ids.size, dtype=np.float64)
        for b, sid in enumerate(ids):
            c_star = int(self.__y_secret[int(sid)])
            r_step = float(self._task_reward_arrays(np.array([int(np.argmax(lp[b]))]), c_star)[0])
            switched = float(prev[b] >= 0 and prev[b] != exp[b])
            rewards[b] = (self._alpha_step * r_step - self._c_switch * switched - self._c_size * sizes[b]) / steps[b]
            if np.isfinite(final[b]).all():
                r_seq = float(self._task_reward_arrays(np.array([int(np.argmax(final[b]))]), c_star)[0])
                rewards[b] += (1.0 - self._alpha_step) * r_seq
        self._routing_queries += int(ids.size)
        return rewards.astype(np.float32)

    @property
    def audit_log(self) -> dict[str, Any]:
        """Return immutable oracle audit statistics."""
        return {"permutation_mode": "none", "stopping_queries": self._stopping_queries, "smdp_queries": self._smdp_queries, "routing_queries": self._routing_queries, "online_queries": self._online_queries, "labels_exposed": False}
