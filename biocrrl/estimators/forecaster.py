"""Tier 3A sklearn>=1.4-compliant BioCRRLForecaster (v14.3 §9.3, v14.4 §6.1)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.utils.validation import check_is_fitted

from biocrrl.core.contracts import ExtractedCircuit, ResourceEstimate
from biocrrl.core.hardware import MemoryEstimator, _resolve_device, resolve_k_sub
from biocrrl.core.protocols import TrainingObserver
from biocrrl.estimators.base import BaseBioCRRL
from biocrrl.estimators.platform_adapter import FORECASTER_CAPABILITIES, get_forecaster_search_space
from biocrrl.preprocessing import compute_safe_washout
from biocrrl.strategies.factory import ForecastingStrategyFactory


def _infer_series_length(y: Any) -> int:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        return int(arr.shape[0])
    if arr.ndim == 2:
        return int(arr.shape[1])
    raise ValueError(f"Forecast target must be 1D (T,) or 2D (D, T), got {arr.ndim}D.")


class BioCRRLForecaster(RegressorMixin, BaseBioCRRL):
    """Drop-in scikit-learn>=1.4 Bio-CR-RL time series forecaster."""

    _TASK_TYPE = "forecasting"
    capabilities = FORECASTER_CAPABILITIES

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
        sigma_in_noise: float = 0.0,
        input_mode: str = "A",
        sensory_set: str = "neuropil",
        modality_map: str = "auto",
        gamma_in: float = 0.1,
        append_observed_mask: bool = False,
        population: str = "all",
        pooling: str = "multiscale",
        lambda0: float = 1e-4,
        d_proj: int = 512,
        k_proj: int = 4,
        lambda_rls: float = 0.995,
        lambda_reg: float = 1e-2,
        plastic_set: str = "kc_mbon",
        eta: float = 0.05,
        eta_online: float = 1e-3,
        dan_routing: str = "scalar",
        max_epochs: int = 50,
        forecast_mode: str = "direct",
        horizon: int = 24,
        protocol: str = "A",
        c_obs: float = 0.05,
        gamma_f: float = 0.999,
        smdp_horizons: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 96),
        gamma_fb_forecast: float = 0.5,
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
        y: Any,
        X: Any | None = None,
        *,
        circuit: ExtractedCircuit | None = None,
        observers: Sequence[TrainingObserver] = (),
    ) -> BioCRRLForecaster:
        """Fit the configured forecasting strategy on 1D (T,) or 2D (D, T) series y."""
        t_len = _infer_series_length(y)
        t_post = max(1, t_len - int(compute_safe_washout(t_len)))

        cfg = self._build_config("forecasting")
        obs_tuple = self._build_observers(cfg, observers)
        resolved_circuit = self._resolve_circuit(cfg, circuit)
        plan = self._resolve_plan(
            cfg, resolved_circuit, n_samples=t_post, median_length=float(t_len),
            total_eff_steps=t_post, n_classes=1, observers=obs_tuple,
        )
        strategy = ForecastingStrategyFactory.create(cfg)
        with self._closing_observers_on_error(obs_tuple):
            strategy.fit(resolved_circuit, y, X, plan, observers=obs_tuple)
        self.config_ = cfg
        self.circuit_ = resolved_circuit
        self.plan_ = plan
        self.strategy_ = strategy
        self.diagnostics_ = self._with_provenance(strategy.get_diagnostics(), resolved_circuit)
        self.is_fitted_ = True
        return self

    def predict(
        self,
        fh: Sequence[int] | None = None,
        y_context: np.ndarray | None = None,
    ) -> np.ndarray:
        """Generate multi-step physical-scale forecasts of shape (D, len(fh))."""
        check_is_fitted(self, ("is_fitted_", "strategy_", "config_"))
        resolved_fh = range(1, int(self.config_.task.horizon) + 1) if fh is None else fh
        return self.strategy_.predict(resolved_fh, y_context=y_context)

    def predict_adaptive(self, y_stream: np.ndarray) -> dict[str, np.ndarray]:
        """Generate prequential or adaptive-horizon SMDP forecasts over streaming y_stream."""
        check_is_fitted(self, ("is_fitted_", "strategy_"))
        return self.strategy_.predict_adaptive(y_stream)

    def update(self, y_new: np.ndarray, X_new: np.ndarray | None = None) -> dict[str, float]:
        """Update online learner state with newly observed streaming targets."""
        check_is_fitted(self, ("is_fitted_", "strategy_"))
        return self.strategy_.update_stream(y_new, X_new=X_new)

    def update_stream(self, y_new: np.ndarray, X_new: np.ndarray | None = None) -> dict[str, float]:
        """Alias for update(), matching ForecastingStrategy.update_stream."""
        return self.update(y_new, X_new=X_new)

    def estimate_resources(
        self,
        y: Any = None,
        *,
        circuit: ExtractedCircuit | None = None,
    ) -> ResourceEstimate:
        """Estimate VRAM and host RAM footprint in MB before fitting."""
        cfg = self._build_config("forecasting")
        resolved_circuit = self._resolve_circuit(cfg, circuit)
        if y is not None:
            t_len = _infer_series_length(y)
            t_post = max(1, t_len - int(compute_safe_washout(t_len)))
        else:
            t_len, t_post = 200, 180
        _ = resolve_k_sub(cfg.reservoir.k_sub, float(t_len))
        return MemoryEstimator.estimate(
            n_neurons=resolved_circuit.n_neurons,
            n_edges=resolved_circuit.n_edges,
            n_plastic_edges=int(resolved_circuit.kc_mbon_map.csr_val_idx.numel()),
            batch_size=int(cfg.hardware.batch_size),
            d_proj=int(cfg.readout.d_proj),
            k_proj=int(cfg.readout.k_proj),
            n_samples=t_post,
            total_eff_steps=t_post,
            n_regions=len(cfg.strategy.routing_candidates),
            n_classes=1,
            strategy=cfg.strategy.name,
            pooling_mode=cfg.readout.pooling,
            host_feature_dtype=cfg.hardware.host_feature_dtype,
            gram_chunk_cols=int(cfg.readout.gram_chunk_cols),
            device=_resolve_device(cfg.backend, cfg.hardware.device),
        )

    @staticmethod
    def get_search_space() -> dict[str, Any]:
        """Return hyperparameter search space for forecaster tuning."""
        return get_forecaster_search_space()
