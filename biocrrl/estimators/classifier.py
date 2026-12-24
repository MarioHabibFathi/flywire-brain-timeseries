"""Tier 3A sklearn>=1.4-compliant BioCRRLClassifier (v14.3 §9.3, v14.4 §6.1)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExtractedCircuit, ResourceEstimate
from biocrrl.core.hardware import MemoryEstimator, _resolve_device, resolve_k_sub
from biocrrl.core.protocols import TrainingObserver
from biocrrl.estimators.base import BaseBioCRRL
from biocrrl.estimators.platform_adapter import CLASSIFIER_CAPABILITIES, get_classifier_search_space
from biocrrl.preprocessing import compute_safe_washout, normalize_input_collection
from biocrrl.strategies.factory import ClassificationStrategyFactory


class BioCRRLClassifier(ClassifierMixin, BaseBioCRRL):
    """Drop-in scikit-learn>=1.4 Bio-CR-RL time series classifier."""

    _TASK_TYPE = "classification"
    capabilities = CLASSIFIER_CAPABILITIES

    def __init__(
        self,
        selection: str = "ALL",
        membership: str = "synapse",
        null_model: str = "none",
        null_index: int = 0,
        strategy: str = "static_ridge",
        backend: str = "pytorch",
        tracking: Any = (),
        seed: int = 42,
        device: str = "auto",
        batch_size: int = 32,
        vram_gb: float = 8.0,
        ram_gb: float = 64.0,
        enable_fallbacks: bool = True,
        weight_norm: str = "none",
        theta_syn: int = 3,
        synaptic_dropout: float = 0.0,
        exclude_modulatory: bool = False,
        rho_target: float = 1.0,
        alpha: float = 0.2,
        activation: str = "tanh",
        k_sub: int | str = "auto",
        sigma_noise: float = 1e-5,
        input_mode: str = "A",
        sensory_set: str = "neuropil",
        modality_map: str = "auto",
        gamma_in: float = 0.1,
        append_observed_mask: bool = False,
        early_norm_mode: str = "causal",
        population: str = "all",
        pooling: str = "multiscale",
        lambda0: float = 1e-4,
        use_cv: bool = False,
        class_weight: str = "none",
        d_proj: int = 512,
        k_proj: int = 4,
        calibrate_temperature: bool = True,
        plastic_set: str = "kc_mbon",
        eta: float = 0.05,
        dan_routing: str = "scalar",
        reward_type: str = "prior_balanced",
        max_epochs: int = 50,
        c_wait: float = 0.1,
        r_floor: float = 1.0,
        gamma_time: float = 0.0,
        gamma_fb_class: float = 0.1,
        k_refine: int = 3,
        routing_variant: str = "readout",
        route_every: str = "step",
        c_switch: float = 0.05,
        c_size: float = 0.05,
        permutation_control: str = "none",
        ppo_gamma: float = 1.0,
        ppo_lr: float = 3e-4,
        n_envs: int = 32,
        rollout_steps: int = 128,
        max_steps: int = 50_000,
        hidden_dim: int = 128,
        obs_probe_logits: bool = False,
        tensorboard_dir: str = "d:/Time sereis RL/artifacts/tensorboard",
        mlflow_tracking_uri: str = "sqlite:///d:/Time sereis RL/artifacts/mlflow/mlflow.db",
        mlflow_artifact_location: str = "file:///d:/Time sereis RL/artifacts/mlflow/runs",
        experiment_name: str = "biocrrl",
        run_name: str | None = None,
        connections_path: str = "data/connectome/proofread_connections_783.feather",
        annotations_path: str = "data/connectome/annotations_schlegel2024/Supplemental_file1_neuron_annotations.tsv",
        taxonomy_path: str = "configs/taxonomy/default.yaml",
        cache_dir: str = "data/connectome/cache_v14",
    ) -> None:
        self._store_init_params(locals())

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        circuit: ExtractedCircuit | None = None,
        observers: Sequence[TrainingObserver] = (),
    ) -> BioCRRLClassifier:
        """Fit the configured classification strategy on (M, D, T), (M, T), or jagged inputs."""
        items = normalize_input_collection(X)
        y_arr = np.asarray(y)
        if y_arr.ndim != 1 or y_arr.shape[0] != len(items):
            raise ValueError(f"y must be 1D of length {len(items)}, got shape {y_arr.shape}.")

        lengths = [int(arr.shape[1]) for arr in items]
        median_len = float(np.median(lengths))
        total_eff = int(sum(max(1, ln - int(compute_safe_washout(ln))) for ln in lengths))
        n_classes = int(np.unique(y_arr).shape[0])

        cfg = self._build_config("classification")
        obs_tuple = self._build_observers(cfg, observers)
        resolved_circuit = self._resolve_circuit(cfg, circuit)
        plan = self._resolve_plan(
            cfg, resolved_circuit, n_samples=len(items), median_length=median_len,
            total_eff_steps=total_eff, n_classes=n_classes, observers=obs_tuple,
        )
        strategy = ClassificationStrategyFactory.create(cfg)
        set_resolver = getattr(strategy, "set_region_resolver", None)
        if circuit is None and callable(set_resolver):
            set_resolver(self._make_region_resolver(cfg))
        with self._closing_observers_on_error(obs_tuple):
            strategy.fit(resolved_circuit, X, y_arr, plan, observers=obs_tuple)
        self.config_ = cfg
        self.circuit_ = resolved_circuit
        self.plan_ = plan
        self.strategy_ = strategy
        self.classes_ = getattr(strategy, "classes_", np.unique(y_arr))
        self.diagnostics_ = self._with_provenance(strategy.get_diagnostics(), resolved_circuit)
        self.is_fitted_ = True
        return self

    def _make_region_resolver(self, cfg: BioCRRLConfig) -> Callable[[str], ExtractedCircuit]:
        """Return region -> circuit, differing from this fit's circuit only in the selection query."""
        def _resolve(region: str) -> ExtractedCircuit:
            selection = cfg.selection.model_copy(update={"query": region})
            return self._resolve_circuit(cfg.model_copy(update={"selection": selection}))
        return _resolve

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels for input series X."""
        check_is_fitted(self, ("is_fitted_", "strategy_"))
        return self.strategy_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict calibrated class probabilities for input series X."""
        check_is_fitted(self, ("is_fitted_", "strategy_"))
        return self.strategy_.predict_proba(X)

    def predict_early(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Predict class labels and stopping earliness (y_pred, tau)."""
        check_is_fitted(self, ("is_fitted_", "strategy_"))
        return self.strategy_.predict_early(X)

    def estimate_resources(
        self,
        X: Any = None,
        *,
        circuit: ExtractedCircuit | None = None,
    ) -> ResourceEstimate:
        """Estimate VRAM and host RAM footprint in MB before fitting."""
        cfg = self._build_config("classification")
        resolved_circuit = self._resolve_circuit(cfg, circuit)
        if X is not None:
            items = normalize_input_collection(X)
            n_samples = len(items)
            lengths = [int(arr.shape[1]) for arr in items]
            total_eff = int(sum(max(1, ln - int(compute_safe_washout(ln))) for ln in lengths))
            median_len = float(np.median(lengths))
        else:
            n_samples, total_eff, median_len = 1, 100, 100.0
        _ = resolve_k_sub(cfg.reservoir.k_sub, median_len)
        return MemoryEstimator.estimate(
            n_neurons=resolved_circuit.n_neurons,
            n_edges=resolved_circuit.n_edges,
            n_plastic_edges=int(resolved_circuit.kc_mbon_map.csr_val_idx.numel()),
            batch_size=int(cfg.hardware.batch_size),
            d_proj=int(cfg.readout.d_proj),
            k_proj=int(cfg.readout.k_proj),
            n_samples=n_samples,
            total_eff_steps=total_eff,
            n_regions=len(cfg.strategy.routing_candidates),
            n_classes=int(cfg.task.n_classes or 2),
            strategy=cfg.strategy.name,
            pooling_mode=cfg.readout.pooling,
            host_feature_dtype=cfg.hardware.host_feature_dtype,
            gram_chunk_cols=int(cfg.readout.gram_chunk_cols),
            device=_resolve_device(cfg.backend, cfg.hardware.device),
        )

    @staticmethod
    def get_search_space() -> dict[str, Any]:
        """Return hyperparameter search space for classifier tuning."""
        return get_classifier_search_space()
