"""Copy-on-write synapses and three-factor plasticity engine (v14.3 §7.2, §7.5)."""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import scipy.sparse
import torch

from biocrrl.connectome.scaling import step_normalised_power_iteration
from biocrrl.core.config import PlasticityConfig
from biocrrl.core.contracts import ExtractedCircuit, PlasticEdgeIndexMap, PlasticityLearnerState, ReservoirState
from biocrrl.core.protocols import ComputeBackend


def normalised_forecast_reward(u_true_d: np.ndarray, u_pred_d: np.ndarray, sigma_target_sq: float, r_max: float = 10.0) -> float:
    """Return max(-r_max, 1 - ||u - u_hat||^2 / (D * sigma_target_sq + 1e-8)) (v14.3 §7.2)."""
    u_t = np.asarray(u_true_d, dtype=np.float64).reshape(-1)
    u_p = np.asarray(u_pred_d, dtype=np.float64).reshape(-1)
    sq_err = float(np.sum((u_t - u_p) ** 2))
    return float(max(-float(r_max), 1.0 - sq_err / (float(max(1, u_t.size)) * float(sigma_target_sq) + 1e-8)))


def _dan_idx_np(dan_indices: dict[str, torch.Tensor] | None, key: str) -> np.ndarray:
    if dan_indices is None or (t := dan_indices.get(key)) is None or t.numel() == 0:
        return np.empty(0, dtype=np.int64)
    return t.detach().cpu().numpy().astype(np.int64)


def _annotate_compartments(
    circuit: ExtractedCircuit, pmap: PlasticEdgeIndexMap, crow: np.ndarray, col: np.ndarray, vals: np.ndarray
) -> PlasticEdgeIndexMap:
    """Classify postsynaptic neurons into neutral(0), PAM(1), or PPL(2) compartments."""
    if circuit.dan_indices is None or pmap.csr_val_idx.numel() == 0:
        return pmap
    n_neurons = int(circuit.n_neurons)
    is_pam, is_ppl = np.zeros(n_neurons, dtype=bool), np.zeros(n_neurons, dtype=bool)
    is_pam[_dan_idx_np(circuit.dan_indices, "PAM")] = True
    is_ppl[_dan_idx_np(circuit.dan_indices, "PPL1")] = True
    is_ppl[_dan_idx_np(circuit.dan_indices, "PPL2")] = True
    row_of_edge = np.repeat(np.arange(n_neurons, dtype=np.int32), np.diff(crow))
    abs_vals = np.abs(vals).astype(np.float64, copy=False)
    pam_score = np.bincount(row_of_edge, weights=abs_vals * is_pam[col], minlength=n_neurons)
    ppl_score = np.bincount(row_of_edge, weights=abs_vals * is_ppl[col], minlength=n_neurons)
    comp_per_neuron = np.zeros(n_neurons, dtype=np.int32)
    comp_per_neuron[pam_score > ppl_score] = 1
    comp_per_neuron[ppl_score > pam_score] = 2
    post_rows = pmap.post_row_idx.detach().cpu().numpy().astype(np.int64)
    return replace(pmap, compartment_ids=torch.from_numpy(comp_per_neuron[post_rows].astype(np.int32)))


def _build_edge_map(
    csr_val_idx: np.ndarray, post_row_idx: np.ndarray, pre_col_idx: np.ndarray, w_static_row_norm_sq: np.ndarray
) -> PlasticEdgeIndexMap:
    return PlasticEdgeIndexMap(
        csr_val_idx=torch.from_numpy(csr_val_idx.astype(np.int64, copy=False)),
        post_row_idx=torch.from_numpy(post_row_idx.astype(np.int32, copy=False)),
        pre_col_idx=torch.from_numpy(pre_col_idx.astype(np.int32, copy=False)),
        unique_post_neurons=torch.from_numpy(np.unique(post_row_idx).astype(np.int32, copy=False)),
        w_static_row_norm_sq=torch.from_numpy(w_static_row_norm_sq.astype(np.float32, copy=False)),
    )


def resolve_plastic_edge_map(
    circuit: ExtractedCircuit, plastic_set: str = "kc_mbon", custom_edge_mask: np.ndarray | None = None
) -> tuple[PlasticEdgeIndexMap, str, bool]:
    """Resolve plastic edge index map with fallback from empty kc_mbon to selection."""
    crow = circuit.w_init_csr_cpu.crow_indices().detach().cpu().numpy()
    col = circuit.w_init_csr_cpu.col_indices().detach().cpu().numpy()
    vals = circuit.w_init_csr_cpu.values().detach().cpu().numpy()
    n_neurons, n_edges = int(circuit.n_neurons), int(vals.shape[0])

    if plastic_set == "kc_mbon":
        if circuit.kc_mbon_map.csr_val_idx.numel() > 0:
            return _annotate_compartments(circuit, circuit.kc_mbon_map, crow, col, vals), "kc_mbon", False
        warnings.warn("kc_mbon plastic set is empty on this selection; falling back to 'selection'.", RuntimeWarning, stacklevel=2)
        fell_back, target_set = True, "selection"
    elif plastic_set in ("selection", "custom"):
        fell_back, target_set = False, plastic_set
    else:
        raise ValueError(f"Unsupported plastic_set {plastic_set!r}.")

    row_of_edge = np.repeat(np.arange(n_neurons, dtype=np.int32), np.diff(crow))
    if target_set == "selection":
        pmap = _build_edge_map(np.arange(n_edges, dtype=np.int64), row_of_edge, col, np.zeros(n_neurons, dtype=np.float32))
        return _annotate_compartments(circuit, pmap, crow, col, vals), "selection", fell_back

    if custom_edge_mask is None:
        raise ValueError("custom_edge_mask must be provided when plastic_set='custom'.")
    mask_arr = np.asarray(custom_edge_mask)
    if mask_arr.dtype == bool:
        if mask_arr.shape != (n_edges,):
            raise ValueError(f"Boolean custom_edge_mask must have shape ({n_edges},), got {mask_arr.shape}.")
        csr_val_idx = np.flatnonzero(mask_arr).astype(np.int64)
    else:
        csr_val_idx = np.unique(mask_arr.astype(np.int64).reshape(-1))
        if csr_val_idx.size > 0 and (csr_val_idx[0] < 0 or csr_val_idx[-1] >= n_edges):
            raise ValueError(f"custom_edge_mask indices must lie in [0, {n_edges}).")
    if csr_val_idx.size == 0:
        raise ValueError("custom_edge_mask selected zero plastic edges.")

    post_row_idx = row_of_edge[csr_val_idx]
    w_0_sq = np.bincount(row_of_edge, weights=vals.astype(np.float64) ** 2, minlength=n_neurons)
    plastic_row_sq = np.bincount(post_row_idx, weights=vals[csr_val_idx].astype(np.float64) ** 2, minlength=n_neurons)
    pmap = _build_edge_map(csr_val_idx, post_row_idx, col[csr_val_idx], np.maximum(w_0_sq - plastic_row_sq, 0.0).astype(np.float32))
    return _annotate_compartments(circuit, pmap, crow, col, vals), "custom", False


class CopyOnWriteSynapses:
    """Copy-on-write sparse synaptic view storing mutable updates in a 1D edge vector."""

    def __init__(
        self, circuit: ExtractedCircuit, backend: ComputeBackend, base_sparse: Any,
        plastic_map: PlasticEdgeIndexMap, effective_plastic_set: str = "kc_mbon", seed: int = 42,
    ) -> None:
        self._cow_sparse, self._plastic_values = backend.clone_sparse_with_cow(base_sparse, plastic_map)
        self.circuit, self.backend, self.plastic_map = circuit, backend, plastic_map
        self.effective_plastic_set, self.seed = str(effective_plastic_set), int(seed)
        self.w_init_plastic_np = backend.to_numpy(self._plastic_values).astype(np.float32, copy=True)
        self.w_init_plastic = backend.to_tensor(self.w_init_plastic_np, "float32")
        pre_idx_np = plastic_map.pre_col_idx.detach().cpu().numpy().astype(np.int64)
        self.dale_sign_pre_np = circuit.dale_signs.detach().cpu().numpy()[pre_idx_np].astype(np.float32)
        self.dale_sign_pre = backend.to_tensor(self.dale_sign_pre_np, "float32")
        self.w_0_row_norms = backend.to_tensor(circuit.w_0_row_norms, "float32")
        self.n_updates: int = 0
        self.last_spectral_radius: float = float(circuit.spectral_radius_scaled)

    @property
    def n_plastic_edges(self) -> int:
        return int(self.plastic_map.csr_val_idx.numel())

    def sparse_view(self) -> Any:
        return self._cow_sparse

    def plastic_values_numpy(self) -> np.ndarray:
        return self.backend.to_numpy(self._plastic_values).astype(np.float32, copy=True)

    def load_plastic_values(self, values: Any) -> None:
        self._plastic_values = self.backend.to_tensor(np.asarray(values, dtype=np.float32).copy(), "float32")
        self._cow_sparse = self.backend.update_cow_values(self._cow_sparse, self.plastic_map, self._plastic_values)

    def clone_snapshot(self) -> CopyOnWriteSynapses:
        """Create a detached CoW snapshot sharing immutable substrate and initial anchors."""
        clone = self.__class__.__new__(self.__class__)
        for attr in (
            "circuit", "backend", "plastic_map", "effective_plastic_set", "seed", "w_init_plastic_np",
            "w_init_plastic", "dale_sign_pre", "dale_sign_pre_np", "w_0_row_norms", "n_updates", "last_spectral_radius",
        ):
            setattr(clone, attr, getattr(self, attr))
        clone._cow_sparse, _ = self.backend.clone_sparse_with_cow(self._cow_sparse, self.plastic_map)
        clone.load_plastic_values(self.plastic_values_numpy())
        return clone

    def apply_update(
        self, eligibility_1d: Any, delta: Any, eta: float, beta_homeo: float = 1e-2, kappa_max: float = 3.0
    ) -> dict[str, float]:
        prev_np = self.plastic_values_numpy()
        self._plastic_values = self.backend.cow_plastic_update(
            self._plastic_values, self.w_init_plastic, self.dale_sign_pre, eligibility_1d, delta,
            self.plastic_map, self.w_0_row_norms, eta=float(eta), beta_homeo=float(beta_homeo), kappa_max=float(kappa_max),
        )
        self._cow_sparse = self.backend.update_cow_values(self._cow_sparse, self.plastic_map, self._plastic_values)
        self.n_updates += 1

        if self.effective_plastic_set == "selection" and self.n_plastic_edges > 0 and self.n_updates % 50 == 0:
            crow = self.circuit.w_init_csr_cpu.crow_indices().detach().cpu().numpy().astype(np.int32)
            col = self.circuit.w_init_csr_cpu.col_indices().detach().cpu().numpy().astype(np.int32)
            full_vals = self.circuit.w_init_csr_cpu.values().detach().cpu().numpy().astype(np.float64, copy=True)
            full_vals[self.plastic_map.csr_val_idx.detach().cpu().numpy()] = self.plastic_values_numpy().astype(np.float64)
            w_scipy = scipy.sparse.csr_matrix(
                (full_vals, col, crow), shape=(self.circuit.n_neurons, self.circuit.n_neurons), dtype=np.float64
            )
            rho = step_normalised_power_iteration(w_scipy, n_steps=80, tail=20, seed=self.seed)
            self.last_spectral_radius = float(rho)
            if rho > 1.15:
                self.load_plastic_values(self.plastic_values_numpy() * np.float32(1.15 / rho))
                self.last_spectral_radius = 1.15

        cur_np = self.plastic_values_numpy()
        mean_abs_dw = float(np.mean(np.abs(cur_np - prev_np))) if cur_np.size > 0 else 0.0
        return {"n_updates": float(self.n_updates), "mean_abs_dw": mean_abs_dw, "spectral_radius": float(self.last_spectral_radius)}


class ThreeFactorPlasticityEngine:
    """Three-factor dopamine-modulated eligibility plasticity engine."""

    def __init__(
        self, circuit: ExtractedCircuit, backend: ComputeBackend, cow_synapses: CopyOnWriteSynapses, cfg: PlasticityConfig
    ) -> None:
        self.circuit, self.backend, self.cow_synapses, self.cfg = circuit, backend, cow_synapses, cfg
        self.learner_state = PlasticityLearnerState(
            x_bar_post=backend.zeros((circuit.n_neurons,), "float32"),
            r_bar=0.0, s_r=1.0, sigma_target_sq=1.0, n_updates=0, initialised=False,
        )
        assert not hasattr(self.learner_state, "reset_sequence")
        self._post_idx_pt: torch.Tensor | None = None
        self._pre_idx_pt: torch.Tensor | None = None
        self._post_idx_tf: Any = None
        self._pre_idx_tf: Any = None

    def _ema_update_baseline(self, mean_1d: Any, rate: float) -> None:
        if not self.learner_state.initialised:
            self.learner_state.x_bar_post = mean_1d.detach().clone() if isinstance(mean_1d, torch.Tensor) else mean_1d
            self.learner_state.initialised = True
            return
        x_bar = self.backend.to_tensor(self.learner_state.x_bar_post, "float32")
        self.learner_state.x_bar_post = (1.0 - rate) * x_bar + rate * mean_1d

    def accumulate_eligibility(
        self, state: ReservoirState, tau_e: float | None = None, continuous_baseline: bool = False
    ) -> None:
        e_count = self.cow_synapses.n_plastic_edges
        if e_count == 0:
            return
        batch_size = int(state.x.shape[1])
        if state.eligibility is None:
            state.eligibility = self.backend.zeros((e_count, batch_size), "float32")
        inv_te = 1.0 / max(1.0, float(self.cfg.tau_e if tau_e is None else tau_e))
        decay = 1.0 - inv_te

        if isinstance(state.x, torch.Tensor):
            if self._post_idx_pt is None or self._post_idx_pt.device != state.x.device:
                pmap = self.cow_synapses.plastic_map
                self._post_idx_pt = pmap.post_row_idx.to(device=state.x.device, dtype=torch.long)
                self._pre_idx_pt = pmap.pre_col_idx.to(device=state.x.device, dtype=torch.long)
            assert self._post_idx_pt is not None and self._pre_idx_pt is not None
            x_bar = self.learner_state.x_bar_post
            if not isinstance(x_bar, torch.Tensor) or x_bar.device != state.x.device:
                x_bar = self.backend.to_tensor(x_bar, "float32")
            x_post = state.x.index_select(0, self._post_idx_pt)
            x_bar_v = x_bar.index_select(0, self._post_idx_pt).unsqueeze(1)
            x_pre = state.x.index_select(0, self._pre_idx_pt)
            state.eligibility.mul_(decay).add_((x_post - x_bar_v) * x_pre, alpha=inv_te)
            if continuous_baseline:
                self._ema_update_baseline(state.x.mean(dim=1), 1.0 / max(1.0, float(self.cfg.tau_x)))
            return

        if self.backend.name == "tensorflow":
            import tensorflow as tf  # strictly lazy import

            if self._post_idx_tf is None:
                pmap = self.cow_synapses.plastic_map
                self._post_idx_tf = self.backend.to_tensor(pmap.post_row_idx, "int32")
                self._pre_idx_tf = self.backend.to_tensor(pmap.pre_col_idx, "int32")
            x_bar = self.backend.to_tensor(self.learner_state.x_bar_post, "float32")
            x_post = tf.gather(state.x, self._post_idx_tf, axis=0)
            x_bar_v = tf.expand_dims(tf.gather(x_bar, self._post_idx_tf, axis=0), axis=1)
            x_pre = tf.gather(state.x, self._pre_idx_tf, axis=0)
            state.eligibility = float(decay) * state.eligibility + float(inv_te) * ((x_post - x_bar_v) * x_pre)
            if continuous_baseline:
                self._ema_update_baseline(tf.reduce_mean(state.x, axis=1), 1.0 / max(1.0, float(self.cfg.tau_x)))

    def update_episodic_baseline(self, episode_mean_x_nb: Any) -> None:
        ep_t = self.backend.to_tensor(episode_mean_x_nb, "float32")
        if isinstance(ep_t, torch.Tensor):
            ep_1d = ep_t.mean(dim=1) if ep_t.ndim == 2 else ep_t.reshape(-1)
        elif self.backend.name == "tensorflow":
            import tensorflow as tf  # strictly lazy import

            ep_1d = tf.reduce_mean(ep_t, axis=1) if len(ep_t.shape) == 2 else tf.reshape(ep_t, [-1])
        else:
            arr = np.asarray(ep_t, dtype=np.float32)
            ep_1d = arr.mean(axis=1) if arr.ndim == 2 else arr.reshape(-1)
        self._ema_update_baseline(ep_1d, float(self.cfg.gamma_x_ep))

    def compute_dopamine_surprise(self, reward: float | np.ndarray) -> np.ndarray:
        r_arr = np.atleast_1d(np.asarray(reward, dtype=np.float64)).reshape(-1)
        deltas = np.empty_like(r_arr, dtype=np.float32)
        gr = float(self.cfg.gamma_r)
        for k, r_val in enumerate(r_arr):
            r_old, s_old = float(self.learner_state.r_bar), float(self.learner_state.s_r)
            deltas[k] = np.float32(np.clip((r_val - r_old) / (s_old + 1e-6), -5.0, 5.0))
            self.learner_state.r_bar = float((1.0 - gr) * r_old + gr * r_val)
            var_new = (1.0 - gr) * (s_old * s_old) + gr * ((r_val - r_old) ** 2)
            self.learner_state.s_r = float(np.sqrt(max(var_new, 1e-8)))
        return deltas

    def dan_activity(self, x_nb_col: np.ndarray) -> tuple[float, float]:
        """Mean rectified activity of the PAM and PPL dopamine neurons (0 where the circuit has none)."""
        x_arr = np.asarray(x_nb_col, dtype=np.float32)
        x_col = x_arr if x_arr.ndim == 1 else x_arr[:, 0]
        dans = self.circuit.dan_indices
        pools = (_dan_idx_np(dans, "PAM"), np.concatenate([_dan_idx_np(dans, "PPL1"), _dan_idx_np(dans, "PPL2")]))
        pam, ppl = (float(np.mean(np.maximum(x_col[idx], 0.0))) if idx.size > 0 else 0.0 for idx in pools)
        return pam, ppl

    def route_compartment_modulation(
        self, delta_scalar: float, x_nb_col: np.ndarray | None = None, activity: tuple[float, float] | None = None
    ) -> Any:
        """Per-synapse surprise under compartment routing, or the plain scalar under scalar routing."""
        comp = self.cow_synapses.plastic_map.compartment_ids
        if self.cfg.dan_routing != "compartment" or comp is None or comp.numel() == 0:
            return float(delta_scalar)
        comp_np = comp.detach().cpu().numpy()
        pam_gain, ppl_gain = (1.0, 0.5) if delta_scalar >= 0.0 else (0.5, 1.0)
        if activity is None and x_nb_col is not None:
            activity = self.dan_activity(x_nb_col)
        if activity is not None:
            pam_gain, ppl_gain = pam_gain * (1.0 + activity[0]), ppl_gain * (1.0 + activity[1])
        factors = np.ones(comp_np.shape, dtype=np.float32)
        factors[comp_np == 1], factors[comp_np == 2] = np.float32(pam_gain), np.float32(ppl_gain)
        return factors * np.float32(delta_scalar)

    def step_synapses(
        self, eligibility_1d: Any, delta: float | Any, *, online: bool = False, x_nb_col: np.ndarray | None = None
    ) -> dict[str, float]:
        eta = float(self.cfg.eta_online if online else self.cfg.eta)
        is_scalar = isinstance(delta, (int, float, np.floating, np.integer)) or (
            hasattr(delta, "ndim") and int(delta.ndim) == 0
        )
        routed = self.route_compartment_modulation(float(delta), x_nb_col=x_nb_col) if is_scalar else delta
        diag = self.cow_synapses.apply_update(
            eligibility_1d, routed, eta=eta, beta_homeo=self.cfg.beta_homeo, kappa_max=self.cfg.kappa_max
        )
        self.learner_state.n_updates += 1
        return diag

    def update_target_statistics(self, u_true_d: np.ndarray) -> None:
        """Track the target mean and variance by EMA; the prediction error must never enter here."""
        u_t = np.asarray(u_true_d, dtype=np.float64).reshape(-1)
        ls, gs = self.learner_state, float(self.cfg.gamma_sigma)
        mean_old = np.zeros_like(u_t) if ls.u_mean_target is None else ls.u_mean_target
        var_inst = float(np.mean((u_t - mean_old) ** 2))
        ls.u_mean_target = (1.0 - gs) * mean_old + gs * u_t
        ls.sigma_target_sq = float(max((1.0 - gs) * ls.sigma_target_sq + gs * var_inst, 1e-8))

    def compute_forecast_reward(self, u_true_d: np.ndarray, u_pred_d: np.ndarray, r_max: float = 10.0) -> float:
        """Score a 1-step forecast with the current target variance, then update the statistics."""
        reward = normalised_forecast_reward(u_true_d, u_pred_d, self.learner_state.sigma_target_sq, r_max)
        self.update_target_statistics(u_true_d)
        return reward
