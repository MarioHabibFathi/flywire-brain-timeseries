"""Runtime-checkable structural protocols for Bio-CR-RL subsystems (v14.4 §4.2)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit, PlasticEdgeIndexMap


@runtime_checkable
class ComputeBackend(Protocol):
    """Abstraction over PyTorch and TensorFlow sparse/dense tensor kernels."""

    @property
    def name(self) -> str:
        """Return canonical backend identifier ('pytorch' or 'tensorflow')."""

    @property
    def device_name(self) -> str:
        """Return target execution device string."""

    def to_tensor(self, array: Any, dtype: str | None = None) -> Any:
        """Convert host array or tensor to backend tensor on target device."""

    def to_numpy(self, tensor: Any) -> np.ndarray:
        """Copy backend tensor to a NumPy array on host."""

    def zeros(self, shape: tuple[int, ...], dtype: str = "float32") -> Any:
        """Allocate zero-initialized backend tensor."""

    def build_sparse_csr(
        self,
        crow_indices: Any,
        col_indices: Any,
        values: Any,
        shape: tuple[int, int],
    ) -> Any:
        """Construct a backend sparse matrix from canonical sorted CSR int32 arrays."""

    def clone_sparse_with_cow(
        self,
        base_sparse: Any,
        plastic_map: PlasticEdgeIndexMap,
    ) -> tuple[Any, Any]:
        """Create a copy-on-write sparse view and mutable 1D plastic values buffer."""

    def update_cow_values(
        self,
        cow_sparse: Any,
        plastic_map: PlasticEdgeIndexMap,
        plastic_values: Any,
    ) -> Any:
        """Apply 1D plastic synapse values onto a CoW sparse matrix view."""

    def spmm(self, sparse_mat: Any, dense_x: Any) -> Any:
        """Multiply sparse (M, N) matrix by neuron-major dense (N, B) matrix."""

    def reservoir_step(
        self,
        w_sparse: Any,
        x_prev: Any,
        u_proj: Any,
        alpha: float,
        activation: str = "tanh",
        bias: float = 0.0,
        noise_nb: Any | None = None,
        noise_std: float = 0.0,
        rng: Any | None = None,
    ) -> Any:
        """Advance leaky-integrator reservoir state by one micro-step."""

    def cow_plastic_update(
        self,
        plastic_values: Any,
        w_init_plastic: Any,
        dale_sign_pre: Any,
        eligibility_1d: Any,
        delta: Any,
        plastic_map: PlasticEdgeIndexMap,
        w_0_row_norms: Any,
        eta: float,
        beta_homeo: float = 1e-2,
        kappa_max: float = 3.0,
    ) -> Any:
        """Update 1D plastic synapse vector via O(|E_plastic|) three-factor + homeostasis rule."""


@runtime_checkable
class ProjectionOperator(Protocol):
    """Linear random projection operator for neuron-major (N, B) states."""

    @property
    def d_proj(self) -> int:
        """Return projected output feature dimensionality."""

    def project_nb(self, x_nb: Any) -> Any:
        """Project neuron-major (N, B) tensor into (d_proj, B) representation."""


@runtime_checkable
class ReadoutSolver(Protocol):
    """Linear or recursive readout solver with weights in (D_out, D_feat)."""

    @property
    def weights(self) -> Any:
        """Return readout weight matrix in (D_out, D_feat) layout."""

    @property
    def bias(self) -> Any:
        """Return readout bias vector."""

    def predict_raw(self, features_bf: Any) -> Any:
        """Compute uncalibrated logits or regression outputs for (B, D_feat) features."""

    def predict_proba(self, features_bf: Any) -> Any:
        """Compute calibrated class probabilities for (B, D_feat) features."""


@runtime_checkable
class RewardOracle(Protocol):
    """Sealed reward oracle encapsulating ground-truth targets away from RL."""

    def score_stopping(self, seq_ids: Any, actions: Any, tau: Any) -> Any:
        """Score active-listening stopping actions without exposing ground-truth labels."""

    def score_smdp_forecast(self, seq_ids: Any, t_idx: Any, h_eff: Any, preds: Any) -> Any:
        """Score adaptive SMDP forecasting horizon selections."""

    def score_online_forecast(self, t_idx: int, u_pred_d: Any, sigma_target_sq: float) -> float:
        """Score one online 1-step forecast of target column t_idx, normalised by target variance."""

    def score_brier(self, seq_ids: Any, probs: Any) -> Any:
        """Score predicted class probabilities by 1 - squared error to the one-hot label."""

    def score_routing(self, seq_ids: Any, experts: Any, log_p: Any, size_fracs: Any) -> Any:
        """Score connectome expert routing decisions with size/switch penalties."""

    def score_routing_step(
        self, seq_ids: Any, experts: Any, prev_experts: Any, log_p: Any, size_fracs: Any, t_eff: Any, final_log_p: Any,
    ) -> Any:
        """Score one step of each routing episode; an episode's step scores add up to score_routing."""

    @property
    def audit_log(self) -> dict[str, Any]:
        """Return immutable oracle audit statistics."""


@runtime_checkable
class TrainingObserver(Protocol):
    """Observer callback interface for TensorBoard, MLflow, or custom loggers."""

    def on_fit_start(self, circuit: ExtractedCircuit, plan: ExecutionPlan) -> None:
        """Handle start of training fit with circuit and resolved execution plan."""

    def on_fallback_triggered(self, reason: str, plan: ExecutionPlan) -> None:
        """Record hardware resource fallback event."""

    def on_step_end(self, step: int, metrics: dict[str, float], cow_synapses: Any = None) -> None:
        """Record step metrics and optional CoW synapse diagnostics."""

    def on_rollout_end(self, rollout: int, metrics: dict[str, float]) -> None:
        """Record PPO/RL rollout metrics."""

    def on_fit_end(self, diagnostics: dict[str, Any]) -> None:
        """Flush and finalize observer resources at end of fit."""


@runtime_checkable
class ClassificationStrategy(Protocol):
    """Polymorphic strategy protocol for time series classification."""

    def fit(
        self,
        circuit: ExtractedCircuit,
        X: Any,
        y: np.ndarray,
        plan: ExecutionPlan,
        observers: tuple[TrainingObserver, ...] = (),
    ) -> ClassificationStrategy:
        """Train classification strategy and return self."""

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels for input series X."""

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities for input series X."""

    def predict_early(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Predict labels and stopping times (y_pred, tau) for early classification."""

    def export_state(self) -> dict[str, Any]:
        """Export serializable strategy state dictionary."""

    def get_diagnostics(self) -> dict[str, Any]:
        """Return strategy training and inference diagnostics."""


@runtime_checkable
class ForecastingStrategy(Protocol):
    """Polymorphic strategy protocol for time series forecasting."""

    def fit(
        self,
        circuit: ExtractedCircuit,
        y: Any,
        X: Any | None,
        plan: ExecutionPlan,
        observers: tuple[TrainingObserver, ...] = (),
    ) -> ForecastingStrategy:
        """Train forecasting strategy and return self."""

    def predict(self, fh: Sequence[int], y_context: np.ndarray | None = None) -> np.ndarray:
        """Generate multi-step forecasts over horizon indices fh."""

    def predict_adaptive(self, y_stream: np.ndarray) -> dict[str, np.ndarray]:
        """Generate adaptive-horizon SMDP forecasts over streaming observations."""

    def update_stream(self, y_new: np.ndarray, X_new: np.ndarray | None = None) -> dict[str, float]:
        """Update online learner state with newly observed streaming targets."""

    def export_state(self) -> dict[str, Any]:
        """Export serializable strategy state dictionary."""

    def get_diagnostics(self) -> dict[str, Any]:
        """Return strategy training and inference diagnostics."""
