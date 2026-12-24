"""Dual-backend Action-Masked PPO with SMDP duration discounting (v14.3 §7.1)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import torch

from biocrrl.core.config import PPOConfig
from biocrrl.core.protocols import TrainingObserver
from biocrrl.rl.network import DualBackendActorCritic


def compute_smdp_gae(
    rewards: np.ndarray, values: np.ndarray, dones: np.ndarray,
    durations: np.ndarray, last_values: np.ndarray, gamma: float, gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute SMDP Generalized Advantage Estimation with gamma**duration discounting."""
    t_steps, n_envs = rewards.shape
    advantages = np.zeros((t_steps, n_envs), dtype=np.float32)
    gae = np.zeros(n_envs, dtype=np.float32)
    for t in range(t_steps - 1, -1, -1):
        next_val = last_values if t == t_steps - 1 else values[t + 1]
        disc = (float(gamma) ** durations[t]) * (1.0 - dones[t])
        delta = rewards[t] + disc * next_val - values[t]
        gae = delta + disc * float(gae_lambda) * gae
        advantages[t] = gae
    return advantages, advantages + values


def _as_batch_2d(arr: np.ndarray, cols: int) -> np.ndarray:
    a = np.asarray(arr)
    return a.reshape(1, cols) if a.ndim == 1 else a


class ActionMaskedPPO:
    """Action-masked PPO trainer over PyTorch or lazy TensorFlow actor-critic."""

    def __init__(
        self, actor_critic: DualBackendActorCritic, ppo_cfg: PPOConfig,
        backend: Literal["pytorch", "tensorflow"] | None = None, seed: int = 42,
    ) -> None:
        resolved = actor_critic.backend if backend is None else backend
        if resolved != actor_critic.backend:
            raise ValueError(f"PPO backend {resolved!r} != actor_critic backend {actor_critic.backend!r}.")
        self.actor_critic, self.cfg, self.backend = actor_critic, ppo_cfg, resolved
        self.rng = np.random.default_rng(int(seed))
        self._pt_optimizer = (
            torch.optim.AdamW(actor_critic.model.parameters(), lr=float(ppo_cfg.lr), weight_decay=0.0)
            if resolved == "pytorch" else None
        )
        self._tf_optimizer: Any = None
        self._tf_step_fn: Any = None

    def _ensure_tf_step(self) -> Any:
        if self._tf_step_fn is not None:
            return self._tf_step_fn
        import tensorflow as tf  # lazy import (Law 1)

        model = self.actor_critic.model
        self._tf_optimizer = tf.keras.optimizers.AdamW(learning_rate=float(self.cfg.lr), weight_decay=0.0)
        clip_eps, vf_coef, ent_coef, max_grad = (
            float(self.cfg.clip_eps), float(self.cfg.value_coef), float(self.cfg.entropy_coef), float(self.cfg.max_grad_norm),
        )
        obs_dim, n_act = self.actor_critic.obs_dim, self.actor_critic.n_actions

        @tf.function(input_signature=[
            tf.TensorSpec((None, obs_dim), tf.float32), tf.TensorSpec((None, n_act), tf.bool),
            tf.TensorSpec((None,), tf.int32), tf.TensorSpec((None,), tf.float32),
            tf.TensorSpec((None,), tf.float32), tf.TensorSpec((None,), tf.float32),
            tf.TensorSpec((), tf.float32),
        ])
        def _tf_minibatch_step(obs_b: Any, mask_b: Any, act_b: Any, old_lp_b: Any, adv_b: Any, ret_b: Any, ret_std_t: Any) -> tuple[Any, ...]:
            with tf.device(model._tf_device):
                with tf.GradientTape() as tape:
                    logits, values = model(obs_b, training=True)
                    log_probs_all, entropy = model.masked_log_probs_and_entropy(logits, mask_b)
                    idx = tf.stack([tf.range(tf.shape(act_b)[0], dtype=tf.int32), act_b], axis=1)
                    log_ratio = tf.gather_nd(log_probs_all, idx) - old_lp_b
                    ratio = tf.exp(tf.clip_by_value(log_ratio, -20.0, 20.0))
                    surr1, surr2 = ratio * adv_b, tf.clip_by_value(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b
                    policy_loss = -tf.reduce_mean(tf.minimum(surr1, surr2))
                    value_loss = 0.5 * tf.reduce_mean(tf.square((values - ret_b) / ret_std_t))
                    ent_mean = tf.reduce_mean(entropy)
                    total_loss = policy_loss + vf_coef * value_loss - ent_coef * ent_mean
                grads = tape.gradient(total_loss, model.trainable_variables)
                clipped, _ = tf.clip_by_global_norm(grads, max_grad)
                self._tf_optimizer.apply_gradients(zip(clipped, model.trainable_variables))
                return policy_loss, value_loss, ent_mean, total_loss, tf.reduce_mean((ratio - 1.0) - log_ratio)

        self._tf_step_fn = _tf_minibatch_step
        return self._tf_step_fn

    def _pt_minibatch_step(
        self, obs_b: np.ndarray, mask_b: np.ndarray, act_b: np.ndarray,
        old_lp_b: np.ndarray, adv_b: np.ndarray, ret_b: np.ndarray, ret_std: float,
    ) -> tuple[float, float, float, float, float]:
        assert self._pt_optimizer is not None
        model = self.actor_critic.model
        dev = model.trunk_linear.weight.device
        obs_t = torch.as_tensor(obs_b, dtype=torch.float32, device=dev)
        mask_t = torch.as_tensor(mask_b, dtype=torch.bool, device=dev)
        act_t = torch.as_tensor(act_b, dtype=torch.int64, device=dev)
        old_lp_t = torch.as_tensor(old_lp_b, dtype=torch.float32, device=dev)
        adv_t = torch.as_tensor(adv_b, dtype=torch.float32, device=dev)
        ret_t = torch.as_tensor(ret_b, dtype=torch.float32, device=dev)

        logits, values = model(obs_t)
        log_probs_all, entropy = model.masked_log_probs_and_entropy(logits, mask_t)
        log_ratio = log_probs_all.gather(-1, act_t.unsqueeze(-1)).squeeze(-1) - old_lp_t
        ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - float(self.cfg.clip_eps), 1.0 + float(self.cfg.clip_eps)) * adv_t
        policy_loss = -torch.mean(torch.minimum(surr1, surr2))
        value_loss = 0.5 * torch.mean(((values - ret_t) / float(ret_std)) ** 2)
        ent_mean = torch.mean(entropy)
        total_loss = policy_loss + float(self.cfg.value_coef) * value_loss - float(self.cfg.entropy_coef) * ent_mean

        self._pt_optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(self.cfg.max_grad_norm))
        self._pt_optimizer.step()
        with torch.no_grad():
            approx_kl = float(torch.mean((ratio - 1.0) - log_ratio).item())
        return float(policy_loss.item()), float(value_loss.item()), float(ent_mean.item()), float(total_loss.item()), approx_kl

    def update_from_rollout(
        self, obs: np.ndarray, masks: np.ndarray, actions: np.ndarray,
        old_log_probs: np.ndarray, advantages: np.ndarray, returns: np.ndarray,
    ) -> dict[str, float]:
        """Run PPO clipped-surrogate epochs over flattened rollout buffers."""
        n_total = int(obs.shape[0])
        adv_norm = ((advantages - float(np.mean(advantages))) / (float(np.std(advantages)) + 1e-8)).astype(np.float32)
        ret_std = max(float(np.std(returns)), 1e-4)
        mb_size = min(int(self.cfg.minibatch_size), n_total)
        tf_step = self._ensure_tf_step() if self.backend == "tensorflow" else None
        acc, n_mb = np.zeros(5, dtype=np.float64), 0

        for _ in range(int(self.cfg.n_epochs)):
            perm = self.rng.permutation(n_total)
            for start in range(0, n_total, mb_size):
                idx = perm[start : start + mb_size]
                if self.backend == "pytorch":
                    vals = self._pt_minibatch_step(obs[idx], masks[idx], actions[idx], old_log_probs[idx], adv_norm[idx], returns[idx], ret_std)
                else:
                    import tensorflow as tf  # lazy import

                    res = tf_step(
                        tf.convert_to_tensor(obs[idx], tf.float32), tf.convert_to_tensor(masks[idx], tf.bool),
                        tf.convert_to_tensor(actions[idx], tf.int32), tf.convert_to_tensor(old_log_probs[idx], tf.float32),
                        tf.convert_to_tensor(adv_norm[idx], tf.float32), tf.convert_to_tensor(returns[idx], tf.float32),
                        tf.constant(ret_std, tf.float32),
                    )
                    vals = tuple(float(v.numpy()) for v in res)
                acc += np.asarray(vals, dtype=np.float64)
                n_mb += 1

        d = max(n_mb, 1)
        return {"policy_loss": float(acc[0] / d), "value_loss": float(acc[1] / d), "entropy": float(acc[2] / d), "total_loss": float(acc[3] / d), "approx_kl": float(acc[4] / d)}

    def train(
        self, env: Any, total_steps: int, eval_fn: Callable[[DualBackendActorCritic], float] | None = None,
        patience_updates: int = 15, observers: tuple[TrainingObserver, ...] = (),
    ) -> dict[str, Any]:
        """Train actor-critic via rollout collection, SMDP GAE, and early stopping."""
        obs_raw, mask_raw = env.reset()
        obs = _as_batch_2d(np.asarray(obs_raw, dtype=np.float32), self.actor_critic.obs_dim)
        mask = _as_batch_2d(np.asarray(mask_raw, dtype=bool), self.actor_critic.n_actions)
        n_envs, t_roll = int(obs.shape[0]), max(1, int(self.cfg.rollout_steps))

        obs_buf = np.empty((t_roll, n_envs, self.actor_critic.obs_dim), dtype=np.float32)
        mask_buf = np.empty((t_roll, n_envs, self.actor_critic.n_actions), dtype=bool)
        act_buf = np.empty((t_roll, n_envs), dtype=np.int64)
        lp_buf = np.empty((t_roll, n_envs), dtype=np.float32)
        val_buf = np.empty((t_roll, n_envs), dtype=np.float32)
        rew_buf = np.empty((t_roll, n_envs), dtype=np.float32)
        done_buf = np.empty((t_roll, n_envs), dtype=np.float32)
        dur_buf = np.empty((t_roll, n_envs), dtype=np.float32)

        steps_done, update_idx, best_score, no_improve = 0, 0, -np.inf, 0
        best_weights: dict[str, np.ndarray] | None = None
        last_metrics: dict[str, float] = {}

        while steps_done < max(1, int(total_steps)):
            for t in range(t_roll):
                actions, lps, vals = self.actor_critic.act_batch(obs, mask, self.rng, greedy=False)
                next_obs_raw, next_mask_raw, rewards, dones, info = env.step(actions)
                obs_buf[t], mask_buf[t], act_buf[t], lp_buf[t], val_buf[t] = obs, mask, actions, lps, vals
                rew_buf[t] = np.asarray(rewards, dtype=np.float32).reshape(n_envs)
                done_buf[t] = np.asarray(dones, dtype=np.float32).reshape(n_envs)
                durs = info.get("durations") if isinstance(info, dict) else None
                dur_buf[t] = np.ones(n_envs, dtype=np.float32) if durs is None else np.asarray(durs, dtype=np.float32).reshape(n_envs)
                obs = _as_batch_2d(np.asarray(next_obs_raw, dtype=np.float32), self.actor_critic.obs_dim)
                mask = _as_batch_2d(np.asarray(next_mask_raw, dtype=bool), self.actor_critic.n_actions)

            last_vals = self.actor_critic.value_batch(obs)
            adv, ret = compute_smdp_gae(rew_buf, val_buf, done_buf, dur_buf, last_vals, self.cfg.gamma, self.cfg.gae_lambda)
            metrics = self.update_from_rollout(
                obs_buf.reshape(-1, self.actor_critic.obs_dim), mask_buf.reshape(-1, self.actor_critic.n_actions),
                act_buf.reshape(-1), lp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1),
            )
            steps_done += t_roll * n_envs
            update_idx += 1
            metrics["mean_reward"], metrics["env_steps"] = float(np.mean(rew_buf)), float(steps_done)

            if eval_fn is not None:
                score = float(eval_fn(self.actor_critic))
                metrics["eval_score"] = score
                if score > best_score + 1e-6:
                    best_score, best_weights, no_improve = score, self.actor_critic.export_weights_numpy(), 0
                else:
                    no_improve += 1

            for observer in observers:
                observer.on_rollout_end(update_idx, metrics)
            last_metrics = metrics
            if eval_fn is not None and no_improve >= int(patience_updates):
                break

        if best_weights is not None:
            self.actor_critic.load_weights_numpy(best_weights)
        return {"updates": int(update_idx), "env_steps": int(steps_done), "best_eval_score": (None if eval_fn is None else float(best_score)), "final_metrics": last_metrics}


class SMDPForecastBatchEnv:
    """Vectorised SMDP horizon-selection environment over precomputed rollouts."""

    def __init__(
        self, z_dec: np.ndarray, precomp_preds: np.ndarray, oracle: Any,
        horizons: tuple[int, ...], washout: int, n_envs: int, seed: int,
    ) -> None:
        self.z_dec, self.precomp_preds, self.oracle = z_dec, precomp_preds, oracle
        self.horizons = np.asarray(horizons, dtype=np.int64)
        self.washout, self.n_dec, self.n_actions, self.n_envs = int(washout), int(z_dec.shape[0]), int(self.horizons.size), int(n_envs)
        self.obs_dim = int(z_dec.shape[1]) + 1
        self._rng = np.random.default_rng(int(seed))
        self.cursors = np.zeros(self.n_envs, dtype=np.int64)

    def _obs_and_mask(self) -> tuple[np.ndarray, np.ndarray]:
        tau = (self.cursors.astype(np.float32) / float(max(1, self.n_dec - 1)))[:, None]
        obs = np.concatenate([self.z_dec[self.cursors], tau], axis=1).astype(np.float32, copy=False)
        mask = self.horizons[None, :] <= (self.n_dec - self.cursors)[:, None]
        no_valid = ~np.any(mask, axis=1)
        if np.any(no_valid):
            mask[no_valid, 0] = True
        return obs, mask

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Reset all environment slots to random post-washout decision cursors."""
        self.cursors = self._rng.integers(0, max(1, self.n_dec // 2), size=self.n_envs, dtype=np.int64)
        return self._obs_and_mask()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Execute SMDP horizon step and score via sealed CleanRewardOracle."""
        act = np.asarray(actions, dtype=np.int64).reshape(self.n_envs)
        h_eff = np.minimum(self.horizons[act], self.n_dec - self.cursors)
        rewards = np.asarray(
            self.oracle.score_smdp_forecast(np.zeros(self.n_envs, dtype=np.int64), self.washout + self.cursors, h_eff, self.precomp_preds[self.cursors]),
            dtype=np.float32,
        )
        next_cur = self.cursors + h_eff
        dones = next_cur >= self.n_dec
        if np.any(~dones):
            self.cursors[~dones] = next_cur[~dones]
        if np.any(dones):
            self.cursors[dones] = self._rng.integers(0, max(1, self.n_dec // 2), size=int(np.sum(dones)), dtype=np.int64)
        next_obs, next_mask = self._obs_and_mask()
        return next_obs, next_mask, rewards, dones, {"durations": h_eff.astype(np.float32)}
