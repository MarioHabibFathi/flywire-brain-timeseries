"""Greedy router evaluation, ARNF/TRCF metrics, and 6 S5 controls (v14.3 §7.6)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from biocrrl.core.exceptions import RLIntegrityError
from biocrrl.rl.cached_env import routing_preview_cursors
from biocrrl.rl.trajectory_cache import JaggedTrajectoryCache


def compute_arnf(
    selected_experts: Sequence[np.ndarray],
    expert_size_fracs: np.ndarray,
) -> float:
    """Compute Active Readout Neuron Fraction (ARNF) across routed trajectories."""
    fracs = np.asarray(expert_size_fracs, dtype=np.float64).reshape(-1)
    if fracs.size == 0 or len(selected_experts) == 0:
        return 0.0
    per_seq = [
        float(np.mean(fracs[np.asarray(seq, dtype=np.int64)]))
        for seq in selected_experts
        if np.asarray(seq).size > 0
    ]
    return float(np.mean(per_seq)) if per_seq else 0.0


def compute_trcf(
    selected_experts: Sequence[np.ndarray],
    expert_size_fracs: np.ndarray,
    routing_variant: str = "readout",
) -> float:
    """Compute True Reservoir Compute Fraction (TRCF) for the routing variant."""
    if routing_variant in ("readout", "input"):
        return 1.0
    if routing_variant == "separate":
        return compute_arnf(selected_experts, expert_size_fracs)
    raise ValueError(f"Unsupported routing_variant {routing_variant!r}.")


def evaluate_routing_policy_greedy(
    cache: JaggedTrajectoryCache,
    greedy_action_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    expert_size_fracs: np.ndarray,
    *,
    route_every: str = "step",
    routing_variant: str = "readout",
) -> dict[str, Any]:
    """Evaluate a learned router over JaggedTrajectoryCache in step or 25%-preview mode."""
    if cache.oof_log_probs is None:
        raise RLIntegrityError("evaluate_routing_policy_greedy requires cache.oof_log_probs.")
    if route_every not in ("step", "sequence"):
        raise ValueError(f"Unsupported route_every mode {route_every!r}.")

    oof_lp = cache.oof_log_probs
    m_seq, n_experts, n_classes = cache.n_sequences, int(oof_lp.shape[1]), int(oof_lp.shape[2])
    fracs = np.asarray(expert_size_fracs, dtype=np.float32).reshape(-1)
    if fracs.shape != (n_experts,):
        raise ValueError(f"expert_size_fracs shape {fracs.shape} != ({n_experts},).")

    prev_onehot = np.zeros((m_seq, n_experts), dtype=np.float32)
    seq_lp_sum = np.zeros((m_seq, n_classes), dtype=np.float64)
    selected_experts: list[np.ndarray] = []

    if route_every == "step":
        selected_experts = [np.empty(int(cache.t_eff[i]), dtype=np.int64) for i in range(m_seq)]
        for cursor in range(int(np.max(cache.t_eff))):
            act_idx = np.flatnonzero(cursor < cache.t_eff)
            cur_vec = np.full(act_idx.size, cursor, dtype=np.int32)
            base_obs, _ = cache.gather_obs(act_idx, cur_vec, include_probe=False)
            obs = np.concatenate([base_obs, prev_onehot[act_idx]], axis=1).astype(np.float32, copy=False)
            mask = np.ones((act_idx.size, n_experts), dtype=bool)
            actions = np.asarray(greedy_action_fn(obs, mask), dtype=np.int64).reshape(-1)
            if actions.shape != (act_idx.size,) or int(actions.min()) < 0 or int(actions.max()) >= n_experts:
                raise RLIntegrityError("greedy_action_fn returned invalid routing actions.")
            flat_idx = cache.offsets[act_idx] + cursor
            seq_lp_sum[act_idx] += oof_lp[flat_idx, actions, :]
            prev_onehot[act_idx] = 0.0
            prev_onehot[act_idx, actions] = 1.0
            for pos, sid in enumerate(act_idx):
                selected_experts[int(sid)][cursor] = int(actions[pos])
    else:
        # One decision with no previous expert, exactly as the router is trained in this mode.
        base_obs, _ = cache.gather_obs(np.arange(m_seq), routing_preview_cursors(cache.t_eff), include_probe=False)
        obs = np.concatenate([base_obs, prev_onehot], axis=1).astype(np.float32, copy=False)
        chosen = np.asarray(greedy_action_fn(obs, np.ones((m_seq, n_experts), dtype=bool)), dtype=np.int64).reshape(-1)
        if chosen.shape != (m_seq,) or int(chosen.min()) < 0 or int(chosen.max()) >= n_experts:
            raise RLIntegrityError("greedy_action_fn returned invalid routing actions.")
        for sid in range(m_seq):
            a_i = int(chosen[sid])
            s0, s1 = int(cache.offsets[sid]), int(cache.offsets[sid + 1])
            seq_lp_sum[sid] = np.sum(oof_lp[s0:s1, a_i, :], axis=0, dtype=np.float64)
            selected_experts.append(np.full(int(cache.t_eff[sid]), a_i, dtype=np.int64))

    seq_log_probs = seq_lp_sum / cache.t_eff[:, None].astype(np.float64)
    pred_classes = np.argmax(seq_log_probs, axis=1).astype(np.int64)
    switch_rates = [
        float(np.sum(seq[1:] != seq[:-1])) / float(seq.size) if seq.size > 1 else 0.0
        for seq in selected_experts
    ]
    steps = np.concatenate(selected_experts) if selected_experts else np.empty(0, dtype=np.int64)
    usage = np.bincount(steps, minlength=n_experts).astype(np.float64) / max(1, steps.size)
    return {
        "expert_usage_fractions": usage,
        "pred_classes": pred_classes,
        "seq_log_probs": seq_log_probs,
        "selected_experts": selected_experts,
        "mean_switch_rate": float(np.mean(switch_rates)) if switch_rates else 0.0,
        "arnf": compute_arnf(selected_experts, fracs),
        "trcf": compute_trcf(selected_experts, fracs, routing_variant=routing_variant),
    }


def evaluate_routing_controls(
    cache: JaggedTrajectoryCache,
    y_true: np.ndarray,
    expert_oof_accs: np.ndarray,
    expert_size_fracs: np.ndarray,
    target_switch_rate: float = 0.1,
    seed: int = 42,
    isolated_region_acc: float | None = None,
) -> dict[str, float]:
    """Evaluate all 6 mandatory S5 routing controls over cached OOF/test expert log-probs.

    `best_isolated_region_acc` is NaN when no isolated-region run was made; it is never replaced
    by a full-brain expert score.
    """
    if cache.oof_log_probs is None:
        raise RLIntegrityError("evaluate_routing_controls requires cache.oof_log_probs.")
    oof_lp = cache.oof_log_probs
    m_seq, n_experts, n_classes = cache.n_sequences, int(oof_lp.shape[1]), int(oof_lp.shape[2])
    y_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    oof_accs = np.asarray(expert_oof_accs, dtype=np.float64).reshape(-1)
    fracs = np.asarray(expert_size_fracs, dtype=np.float64).reshape(-1)
    if y_arr.shape != (m_seq,) or oof_accs.shape != (n_experts,) or fracs.shape != (n_experts,):
        raise ValueError("Mismatched shapes in evaluate_routing_controls.")

    k_star = int(np.argmax(oof_accs))
    best_full_preds = np.empty(m_seq, dtype=np.int64)
    uniform_preds = np.empty(m_seq, dtype=np.int64)
    conf_preds = np.empty(m_seq, dtype=np.int64)
    oracle_hits = np.zeros(m_seq, dtype=bool)
    rand_preds = np.empty(m_seq, dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    p_sw = float(np.clip(target_switch_rate, 0.0, 1.0))

    for sid in range(m_seq):
        s0, s1 = int(cache.offsets[sid]), int(cache.offsets[sid + 1])
        sl = oof_lp[s0:s1]  # (T_eff_i, K, C)
        mean_kc = np.mean(sl, axis=0, dtype=np.float64)  # (K, C)
        best_full_preds[sid] = int(np.argmax(mean_kc[k_star]))
        uniform_preds[sid] = int(np.argmax(np.mean(mean_kc, axis=0)))

        step_max = np.max(sl, axis=2)  # (T_eff_i, K)
        conf_k = np.argmax(step_max, axis=1)
        conf_lp = sl[np.arange(s1 - s0), conf_k, :]
        conf_preds[sid] = int(np.argmax(np.mean(conf_lp, axis=0, dtype=np.float64)))

        exp_preds_i = np.argmax(mean_kc, axis=1)
        oracle_hits[sid] = bool(np.any(exp_preds_i == int(y_arr[sid])))

        t_len = s1 - s0
        cur_k = int(rng.integers(0, n_experts))
        rand_seq = np.empty(t_len, dtype=np.int64)
        rand_seq[0] = cur_k
        for t in range(1, t_len):
            if n_experts > 1 and float(rng.random()) < p_sw:
                cur_k = (cur_k + int(rng.integers(1, n_experts))) % n_experts
            rand_seq[t] = cur_k
        rand_lp = sl[np.arange(t_len), rand_seq, :]
        rand_preds[sid] = int(np.argmax(np.mean(rand_lp, axis=0, dtype=np.float64)))

    del n_classes
    return {
        "best_full_brain_expert_acc": float(np.mean(best_full_preds == y_arr)),
        "best_isolated_region_acc": float("nan") if isolated_region_acc is None else float(isolated_region_acc),
        "uniform_logp_average_acc": float(np.mean(uniform_preds == y_arr)),
        "calibrated_confidence_routing_acc": float(np.mean(conf_preds == y_arr)),
        "switching_matched_random_acc": float(np.mean(rand_preds == y_arr)),
        "oracle_ceiling_acc": float(np.mean(oracle_hits)),
    }
