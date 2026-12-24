"""Self-describing platform capabilities, hyperparameter spaces, and UI bridge."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit

_SHARED_STRATEGIES: tuple[str, ...] = (
    "static_ridge",
    "s1_active_rl",
    "s2_plasticity",
    "s3_hybrid",
    "s4_feedback",
    "s5_routing",
)

# Valid SelectionParser queries only: single super-regions, unions, and a set difference.
_SEARCH_SELECTIONS: tuple[str, ...] = (
    "ALL", "CX", "MB", "AL_AMM", "LX", "OL", "SNP", "INP", "VLNP", "VMNP", "PENP", "GNATH",
    "CX+MB", "AL_L+AL_R+MB", "ALL-OL",
)

CLASSIFIER_CAPABILITIES: dict[str, Any] = {
    "task_type": "classification",
    "multivariate": True,
    "unequal_length": True,
    "missing_values": True,
    "early_classification": True,
    "probabilistic": True,
    "dual_backend": ("pytorch", "tensorflow"),
    "experiment_tracking": ("tensorboard", "mlflow"),
    "safe_serialization": "zip+json+safetensors",
    "strategies": _SHARED_STRATEGIES,
}

FORECASTER_CAPABILITIES: dict[str, Any] = {
    "task_type": "forecasting",
    "multivariate": True,
    "unequal_length": False,
    "missing_values": False,
    "early_classification": False,
    "probabilistic": False,
    "streaming_online": True,
    "adaptive_horizon": True,
    "forecast_modes": ("direct", "recursive", "mimo", "adaptive"),
    "protocols": ("A", "B"),
    "dual_backend": ("pytorch", "tensorflow"),
    "experiment_tracking": ("tensorboard", "mlflow"),
    "safe_serialization": "zip+json+safetensors",
    "strategies": _SHARED_STRATEGIES,
}


def get_classifier_search_space() -> dict[str, Any]:
    """Return hyperparameter search-space specification for BioCRRLClassifier."""
    return {
        "selection": list(_SEARCH_SELECTIONS),
        "strategy": list(_SHARED_STRATEGIES),
        "rho_target": {"type": "float", "low": 0.5, "high": 1.2, "log": False},
        "alpha": {"type": "float", "low": 0.05, "high": 0.8, "log": False},
        "gamma_in": {"type": "float", "low": 0.01, "high": 1.0, "log": True},
        "lambda0": {"type": "float", "low": 1e-6, "high": 1e-1, "log": True},
        "c_wait": {"type": "float", "low": 0.0, "high": 0.5, "log": False},
        "eta": {"type": "float", "low": 1e-3, "high": 0.2, "log": True},
        "gamma_fb_class": {"type": "float", "low": 0.0, "high": 0.5, "log": False},
        "k_refine": {"type": "int", "low": 1, "high": 5},
        "c_switch": {"type": "float", "low": 0.0, "high": 0.2, "log": False},
        "c_size": {"type": "float", "low": 0.0, "high": 0.2, "log": False},
        "d_proj": [128, 256, 512, 1024],
        "k_proj": [2, 4, 8],
        "pooling": [
            "multiscale",
            "mean",
            "terminal",
            "projected_multiscale",
            "projected_mean",
            "projected_terminal",
        ],
        "input_mode": ["A", "B", "C", "C_energy_matched"],
        "weight_norm": ["none", "in_strength"],
    }


def get_forecaster_search_space() -> dict[str, Any]:
    """Return hyperparameter search-space specification for BioCRRLForecaster."""
    return {
        "selection": list(_SEARCH_SELECTIONS),
        "strategy": list(_SHARED_STRATEGIES),
        "forecast_mode": ["direct", "recursive", "mimo", "adaptive"],
        "protocol": ["A", "B"],
        "rho_target": {"type": "float", "low": 0.5, "high": 1.2, "log": False},
        "alpha": {"type": "float", "low": 0.05, "high": 0.8, "log": False},
        "gamma_in": {"type": "float", "low": 0.01, "high": 1.0, "log": True},
        "lambda0": {"type": "float", "low": 1e-6, "high": 1e-1, "log": True},
        "c_obs": {"type": "float", "low": 0.0, "high": 0.3, "log": False},
        "gamma_f": {"type": "float", "low": 0.95, "high": 0.9999, "log": False},
        "eta_online": {"type": "float", "low": 1e-4, "high": 5e-2, "log": True},
        "gamma_fb_forecast": {"type": "float", "low": 0.0, "high": 1.0, "log": False},
        "k_refine": {"type": "int", "low": 1, "high": 5},
        "lambda_rls": {"type": "float", "low": 0.95, "high": 1.0, "log": False},
        "lambda_reg": {"type": "float", "low": 1e-4, "high": 1.0, "log": True},
        "d_proj": [128, 256, 512, 1024],
        "k_proj": [2, 4, 8],
        "input_mode": ["A", "B", "C", "C_energy_matched"],
        "weight_norm": ["none", "in_strength"],
    }


class UIProgressObserver:
    """Lightweight TrainingObserver bridging training events to user callbacks."""

    def __init__(
        self,
        *,
        on_fit_start_cb: Callable[[ExtractedCircuit, ExecutionPlan], None] | None = None,
        on_fallback_cb: Callable[[str, ExecutionPlan], None] | None = None,
        on_step_cb: Callable[[int, dict[str, float], Any], None] | None = None,
        on_rollout_cb: Callable[[int, dict[str, float]], None] | None = None,
        on_fit_end_cb: Callable[[dict[str, Any]], None] | None = None,
        on_fit_error_cb: Callable[[BaseException], None] | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self._on_fit_start_cb = on_fit_start_cb
        self._on_fallback_cb = on_fallback_cb
        self._on_step_cb = on_step_cb
        self._on_rollout_cb = on_rollout_cb
        self._on_fit_end_cb = on_fit_end_cb
        self._on_fit_error_cb = on_fit_error_cb
        self._on_event = on_event

    def on_fit_start(self, circuit: ExtractedCircuit, plan: ExecutionPlan) -> None:
        """Forward fit start event to registered callback."""
        if self._on_fit_start_cb is not None:
            self._on_fit_start_cb(circuit, plan)
        if self._on_event is not None:
            self._on_event("fit_start", {"n_neurons": circuit.n_neurons, "device": plan.device})

    def on_fallback_triggered(self, reason: str, plan: ExecutionPlan) -> None:
        """Forward hardware fallback notification to registered callback."""
        if self._on_fallback_cb is not None:
            self._on_fallback_cb(reason, plan)
        if self._on_event is not None:
            self._on_event("fallback", {"reason": reason, "device": plan.device, "batch_size": plan.batch_size})

    def on_step_end(self, step: int, metrics: dict[str, float], cow_synapses: Any = None) -> None:
        """Forward training step metrics to registered callback."""
        if self._on_step_cb is not None:
            self._on_step_cb(step, metrics, cow_synapses)
        if self._on_event is not None:
            self._on_event("step_end", {"step": step, **metrics})

    def on_rollout_end(self, rollout: int, metrics: dict[str, float]) -> None:
        """Forward RL rollout metrics to registered callback."""
        if self._on_rollout_cb is not None:
            self._on_rollout_cb(rollout, metrics)
        if self._on_event is not None:
            self._on_event("rollout_end", {"rollout": rollout, **metrics})

    def on_fit_end(self, diagnostics: dict[str, Any]) -> None:
        """Forward fit completion diagnostics to registered callback."""
        if self._on_fit_end_cb is not None:
            self._on_fit_end_cb(diagnostics)
        if self._on_event is not None:
            self._on_event("fit_end", dict(diagnostics))

    def on_fit_error(self, exc: BaseException) -> None:
        """Forward a failed or interrupted fit to registered callback."""
        if self._on_fit_error_cb is not None:
            self._on_fit_error_cb(exc)
        if self._on_event is not None:
            self._on_event("fit_error", {"error": f"{type(exc).__name__}: {exc}"})
