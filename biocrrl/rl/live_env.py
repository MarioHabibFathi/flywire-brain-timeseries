"""Rollout-synchronised live co-adaptation environment for Strategy 3 (v14.3 §7.3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from biocrrl.core.contracts import ReservoirState
from biocrrl.core.exceptions import RLIntegrityError
from biocrrl.core.protocols import ProjectionOperator, RewardOracle, TrainingObserver
from biocrrl.reservoir import CopyOnWriteSynapses, ReservoirStepper, ThreeFactorPlasticityEngine
from biocrrl.rl.cached_env import _resolve_allowed_ids, _to_actions_1d
from biocrrl.rl.ppo import ActionMaskedPPO, compute_smdp_gae


def _gather_cols(buf: Any, col_idx: np.ndarray, backend: Any) -> Any:
    if buf is None:
        return None
    if isinstance(buf, torch.Tensor):
        idx_t = torch.as_tensor(col_idx, dtype=torch.long, device=buf.device)
        return buf.index_select(1, idx_t).contiguous()
    arr = np.ascontiguousarray(backend.to_numpy(buf)[:, col_idx], dtype=np.float32)
    return backend.to_tensor(arr, "float32")


def _scatter_cols(dst: Any, col_idx: np.ndarray, src: Any, backend: Any) -> Any:
    if dst is None or src is None:
        return dst
    if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
        idx_t = torch.as_tensor(col_idx, dtype=torch.long, device=dst.device)
        dst.index_copy_(1, idx_t, src)
        return dst
    dst_np = np.array(backend.to_numpy(dst), dtype=np.float32, copy=True)
    dst_np[:, col_idx] = np.asarray(backend.to_numpy(src), dtype=np.float32)
    return backend.to_tensor(dst_np, "float32")


def _extract_col_np(buf: Any, col: int, backend: Any) -> np.ndarray:
    if buf is None:
        return np.empty(0, dtype=np.float32)
    if isinstance(buf, torch.Tensor):
        return buf[:, int(col)].detach().cpu().numpy().astype(np.float32, copy=True)
    return np.asarray(backend.to_numpy(buf)[:, int(col)], dtype=np.float32).copy()


class LiveStoppingBatchEnv:
    """Live reservoir batch environment with rollout-constant W_conn and boundary sync."""

    def __init__(
        self,
        sequences_dt: Sequence[np.ndarray],
        washouts: np.ndarray,
        stepper: ReservoirStepper,
        projector: ProjectionOperator,
        cow_synapses: CopyOnWriteSynapses,
        plasticity_engine: ThreeFactorPlasticityEngine,
        oracle: RewardOracle,
        n_classes: int,
        allowed_seq_ids: np.ndarray | None = None,
        n_envs: int = 8,
        k_sub: int = 1,
        seed: int = 42,
    ) -> None:
        if int(n_classes) < 2 or int(n_envs) < 1:
            raise ValueError("n_classes must be >= 2 and n_envs must be >= 1.")
        seqs = tuple(np.ascontiguousarray(s, dtype=np.float32) for s in sequences_dt)
        if not seqs:
            raise ValueError("sequences_dt cannot be empty.")
        n_ch = int(seqs[0].shape[0])
        for s in seqs:
            if s.ndim != 2 or int(s.shape[0]) != n_ch or int(s.shape[1]) < 1:
                raise ValueError(f"All sequences must be 2D ({n_ch}, T_i>=1), got {s.shape}.")

        wash_arr = np.asarray(washouts, dtype=np.int32).reshape(-1)
        if wash_arr.shape != (len(seqs),):
            raise ValueError(f"washouts shape {wash_arr.shape} != ({len(seqs)},).")
        len_arr = np.array([s.shape[1] for s in seqs], dtype=np.int32)
        teff_arr = (len_arr - wash_arr).astype(np.int32)
        if np.any(wash_arr < 0) or np.any(teff_arr < 1):
            raise ValueError("Require washouts >= 0 and lengths > washouts for all sequences.")

        self.sequences_dt, self.washouts, self.lengths, self.t_eff = seqs, wash_arr, len_arr, teff_arr
        self.stepper, self.projector = stepper, projector
        self.cow_synapses, self.plasticity_engine, self.oracle = cow_synapses, plasticity_engine, oracle
        self.n_channels = n_ch
        self.n_classes, self.wait_action, self.n_actions = int(n_classes), int(n_classes), int(n_classes) + 1
        self.obs_dim = int(projector.d_proj) + 1
        self.n_envs, self.k_sub = int(n_envs), max(1, int(k_sub))
        self.allowed_seq_ids = _resolve_allowed_ids(allowed_seq_ids, len(seqs))
        self._rng = np.random.default_rng(int(seed))
        self.state = stepper.init_state(self.n_envs, n_plastic_edges=cow_synapses.n_plastic_edges)
        self.active_seq_ids = np.zeros(self.n_envs, dtype=np.int64)
        self.cursors = np.zeros(self.n_envs, dtype=np.int32)
        # (eligibility trace, reward, dopamine-neuron activity) of each episode since the last sync.
        self._pending_commits: list[tuple[np.ndarray, float, tuple[float, float] | None]] = []
        self._routes_by_compartment = plasticity_engine.cfg.dan_routing == "compartment"

    def _compute_obs_and_mask(self) -> tuple[np.ndarray, np.ndarray]:
        z_db = self.projector.project_with_backend(self.state.x, self.stepper.backend)
        z_bd = np.asarray(self.stepper.backend.to_numpy(z_db), dtype=np.float32).T
        t_eff_act = self.t_eff[self.active_seq_ids]
        tau = (self.cursors.astype(np.float32) / np.maximum(1.0, (t_eff_act - 1).astype(np.float32)))[:, None]
        obs = np.concatenate([z_bd, tau], axis=1).astype(np.float32, copy=False)
        mask = np.ones((self.n_envs, self.n_actions), dtype=bool)
        mask[:, self.wait_action] = self.cursors < (t_eff_act - 1)
        return obs, mask

    def _reset_slots(self, slot_indices: Sequence[int] | np.ndarray) -> None:
        slots = np.asarray(slot_indices, dtype=np.int64).reshape(-1)
        if slots.size == 0:
            return
        done_mask = np.zeros(self.n_envs, dtype=bool)
        done_mask[slots] = True
        self.state.reset_sequence(done_mask)

        new_sids = self.allowed_seq_ids[self._rng.integers(0, int(self.allowed_seq_ids.size), size=int(slots.size))]
        self.active_seq_ids[slots] = new_sids
        self.cursors[slots] = 0

        w_slots = self.washouts[new_sids]
        max_w = int(np.max(w_slots))
        k_cnt = int(slots.size)
        e_cnt = self.cow_synapses.n_plastic_edges
        backend = self.stepper.backend
        sub_state = self.stepper.init_state(k_cnt, n_plastic_edges=e_cnt)
        x_done = np.zeros((self.stepper.circuit.n_neurons, k_cnt), dtype=np.float32)
        e_done = np.zeros((e_cnt, k_cnt), dtype=np.float32)
        w_view = self.cow_synapses.sparse_view()

        for t in range(max_w + 1):
            u_db = np.zeros((self.n_channels, k_cnt), dtype=np.float32)
            for j in np.flatnonzero(t <= w_slots):
                u_db[:, j] = self.sequences_dt[int(new_sids[j])][:, t]
            self.stepper.step_frame(sub_state, u_db, k_sub=self.k_sub, sigma_noise=0.0, w_sparse_override=w_view)
            hit_local = np.flatnonzero(t == w_slots)
            if hit_local.size > 0:
                hit_sub = ReservoirState(
                    x=_gather_cols(sub_state.x, hit_local, backend),
                    eligibility=_gather_cols(sub_state.eligibility, hit_local, backend),
                )
                self.plasticity_engine.accumulate_eligibility(
                    hit_sub, tau_e=self.plasticity_engine.cfg.tau_e, continuous_baseline=True
                )
                x_done[:, hit_local] = backend.to_numpy(hit_sub.x)
                if hit_sub.eligibility is not None:
                    e_done[:, hit_local] = backend.to_numpy(hit_sub.eligibility)

        self.state.x = _scatter_cols(self.state.x, slots, backend.to_tensor(x_done, "float32"), backend)
        if self.state.eligibility is not None:
            self.state.eligibility = _scatter_cols(
                self.state.eligibility, slots, backend.to_tensor(e_done, "float32"), backend
            )

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Reset all environment slots through washout + first post-washout frame."""
        self._pending_commits.clear()
        self._reset_slots(np.arange(self.n_envs, dtype=np.int64))
        return self._compute_obs_and_mask()

    def step(self, actions: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Advance live stopping batch by one frame keeping W_conn constant until sync."""
        act = _to_actions_1d(actions, self.n_envs, self.n_actions)
        t_eff_act = self.t_eff[self.active_seq_ids]
        if np.any((act == self.wait_action) & (self.cursors >= (t_eff_act - 1))):
            raise RLIntegrityError("WAIT action selected at terminal step where WAIT is masked.")

        current_tau = (self.cursors.astype(np.float32) / np.maximum(1.0, (t_eff_act - 1).astype(np.float32))).astype(np.float32, copy=False)
        rewards = np.asarray(self.oracle.score_stopping(self.active_seq_ids, act, current_tau), dtype=np.float32)
        dones = act != self.wait_action
        commit_slots, wait_slots = np.flatnonzero(dones), np.flatnonzero(~dones)

        info: dict[str, Any] = {
            "completed_tau": current_tau[dones] if np.any(dones) else np.empty(0, dtype=np.float32),
            "completed_earliness": np.empty(0, dtype=np.float32),
        }
        backend = self.stepper.backend
        if commit_slots.size > 0:
            done_sids = self.active_seq_ids[commit_slots]
            info["completed_earliness"] = (
                self.washouts[done_sids] + 1 + self.cursors[commit_slots]
            ).astype(np.float32) / self.lengths[done_sids].astype(np.float32)
            info["completed_seq_ids"] = done_sids
            info["completed_actions"] = act[commit_slots]
            for b in commit_slots:
                activity = self.plasticity_engine.dan_activity(_extract_col_np(self.state.x, int(b), backend)) if self._routes_by_compartment else None
                self._pending_commits.append((_extract_col_np(self.state.eligibility, int(b), backend), float(rewards[b]), activity))

        if wait_slots.size > 0:
            self.cursors[wait_slots] += 1
            t_frames = self.washouts[self.active_seq_ids[wait_slots]] + self.cursors[wait_slots]
            u_wait = np.stack(
                [self.sequences_dt[int(self.active_seq_ids[b])][:, int(t_f)] for b, t_f in zip(wait_slots, t_frames)],
                axis=1,
            ).astype(np.float32, copy=False)
            wait_sub = ReservoirState(
                x=_gather_cols(self.state.x, wait_slots, backend),
                eligibility=_gather_cols(self.state.eligibility, wait_slots, backend),
            )
            self.stepper.step_frame(
                wait_sub, u_wait, k_sub=self.k_sub, sigma_noise=0.0, w_sparse_override=self.cow_synapses.sparse_view()
            )
            self.plasticity_engine.accumulate_eligibility(
                wait_sub, tau_e=self.plasticity_engine.cfg.tau_e, continuous_baseline=True
            )
            self.state.x = _scatter_cols(self.state.x, wait_slots, wait_sub.x, backend)
            self.state.eligibility = _scatter_cols(self.state.eligibility, wait_slots, wait_sub.eligibility, backend)

        if commit_slots.size > 0:
            self._reset_slots(commit_slots)

        next_obs, next_mask = self._compute_obs_and_mask()
        return next_obs, next_mask, rewards, dones, info

    def apply_rollout_plasticity_sync(self) -> dict[str, float]:
        """Synchronise pending episode eligibility traces with three-factor CoW update."""
        if not self._pending_commits:
            return {"synced_episodes": 0.0, "mean_abs_dw": 0.0}
        engine = self.plasticity_engine
        rewards = np.asarray([rw for _, rw, _ in self._pending_commits], dtype=np.float32)
        deltas = np.asarray(engine.compute_dopamine_surprise(rewards), dtype=np.float32).reshape(-1)
        modulated = np.zeros(self.cow_synapses.n_plastic_edges, dtype=np.float64)
        for (trace, _, activity), delta in zip(self._pending_commits, deltas, strict=True):
            modulated += engine.route_compartment_modulation(float(delta), activity=activity) * trace
        average = (modulated / len(rewards)).astype(np.float32)
        # Surprise and routing are already in the average, so the update itself is unmodulated.
        diag = engine.step_synapses(average, np.ones_like(average))
        n_synced = float(len(rewards))
        self._pending_commits.clear()
        return {"synced_episodes": n_synced, **diag}


def run_s3_hybrid_coadaptation(
    ppo: ActionMaskedPPO,
    env: LiveStoppingBatchEnv,
    total_steps: int,
    observers: tuple[TrainingObserver, ...] = (),
) -> dict[str, Any]:
    """Run rollout-synchronised PPO + three-factor synaptic co-adaptation (v14.3 §7.3)."""
    obs, mask = env.reset()
    n_envs, t_roll = env.n_envs, max(1, int(ppo.cfg.rollout_steps))
    obs_buf = np.empty((t_roll, n_envs, ppo.actor_critic.obs_dim), dtype=np.float32)
    mask_buf = np.empty((t_roll, n_envs, ppo.actor_critic.n_actions), dtype=bool)
    act_buf = np.empty((t_roll, n_envs), dtype=np.int64)
    lp_buf = np.empty((t_roll, n_envs), dtype=np.float32)
    val_buf = np.empty((t_roll, n_envs), dtype=np.float32)
    rew_buf = np.empty((t_roll, n_envs), dtype=np.float32)
    done_buf = np.empty((t_roll, n_envs), dtype=np.float32)
    dur_buf = np.ones((t_roll, n_envs), dtype=np.float32)

    steps_done, update_idx, kl_shifts, last_metrics = 0, 0, [], {}
    while steps_done < max(1, int(total_steps)):
        w_start = env.cow_synapses.plastic_values_numpy().copy()
        for t in range(t_roll):
            actions, lps, vals = ppo.actor_critic.act_batch(obs, mask, ppo.rng, greedy=False)
            next_obs, next_mask, rewards, dones, _ = env.step(actions)
            obs_buf[t], mask_buf[t], act_buf[t], lp_buf[t], val_buf[t] = obs, mask, actions, lps, vals
            rew_buf[t] = rewards
            done_buf[t] = dones.astype(np.float32)
            obs, mask = next_obs, next_mask

        w_end = env.cow_synapses.plastic_values_numpy()
        if not np.array_equal(w_start, w_end):
            raise RLIntegrityError("W_conn changed inside rollout before plasticity sync boundary.")

        flat_obs = obs_buf.reshape(-1, ppo.actor_critic.obs_dim)
        flat_mask = mask_buf.reshape(-1, ppo.actor_critic.n_actions)
        p_before = ppo.actor_critic.action_probs(flat_obs, flat_mask)
        sync_diag = env.apply_rollout_plasticity_sync()

        last_vals = ppo.actor_critic.value_batch(obs)
        adv, ret = compute_smdp_gae(rew_buf, val_buf, done_buf, dur_buf, last_vals, ppo.cfg.gamma, ppo.cfg.gae_lambda)
        metrics = ppo.update_from_rollout(flat_obs, flat_mask, act_buf.reshape(-1), lp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1))
        p_after = ppo.actor_critic.action_probs(flat_obs, flat_mask)
        kl_shift = float(np.mean(np.sum(p_before * (np.log(np.maximum(p_before, 1e-12)) - np.log(np.maximum(p_after, 1e-12))), axis=-1)))
        kl_shifts.append(kl_shift)

        steps_done += t_roll * n_envs
        update_idx += 1
        metrics["mean_reward"] = float(np.mean(rew_buf))
        metrics["env_steps"] = float(steps_done)
        metrics["policy_kl_shift"] = kl_shift
        metrics["synced_episodes"] = float(sync_diag.get("synced_episodes", 0.0))
        for observer in observers:
            observer.on_rollout_end(update_idx, metrics)
        last_metrics = metrics

    return {
        "updates": int(update_idx),
        "env_steps": int(steps_done),
        "policy_kl_shifts": kl_shifts,
        "plastic_updates": int(env.plasticity_engine.learner_state.n_updates),
        "final_metrics": last_metrics,
    }
