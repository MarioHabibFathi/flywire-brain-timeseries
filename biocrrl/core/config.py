"""Frozen Pydantic v2 configuration schemas and flat-param adapter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

_STRATEGY_ALIASES: dict[str, str] = {
    "ridge": "static_ridge",
    "active_rl": "s1_active_rl",
    "plasticity": "s2_plasticity",
    "hybrid": "s3_hybrid",
    "feedback": "s4_feedback",
    "routing": "s5_routing",
}


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NTSignConfig(_FrozenModel):
    """Neurotransmitter sign mapping enforcing Dale's law (v14.3 §3.2)."""

    acetylcholine: Literal[-1, 1] = 1
    gaba: Literal[-1, 1] = -1
    glutamate: Literal[-1, 1] = -1
    dopamine: Literal[-1, 1] = 1
    serotonin: Literal[-1, 1] = 1
    octopamine: Literal[-1, 1] = 1


class ConnectomeConfig(_FrozenModel):
    """Connectome ingestion and preprocessing parameters."""

    version: int = 783
    connections_path: str = "data/connectome/proofread_connections_783.feather"
    annotations_path: str = "data/connectome/annotations_schlegel2024/Supplemental_file1_neuron_annotations.tsv"
    taxonomy_path: str = "configs/taxonomy/default.yaml"
    cache_dir: str = "data/connectome/cache_v14"
    theta_syn: int = 3
    nt_signs: NTSignConfig = Field(default_factory=NTSignConfig)
    exclude_modulatory: bool = False
    weight_norm: Literal["none", "in_strength"] = "none"
    synaptic_dropout: float = 0.0


class SelectionConfig(_FrozenModel):
    """FlyWire circuit selection query and null model configuration."""

    query: str = "ALL"
    membership: Literal["synapse", "neuron"] = "synapse"
    null_model: Literal["none", "er", "ws", "ms", "snowball"] = "none"
    null_index: int = 0

    @field_validator("query", mode="before")
    @classmethod
    def _restore_yaml_no(cls, value: Any) -> Any:
        return "NO" if value is False else value  # YAML 1.1 reads the unquoted neuropil name NO as false.


class ReservoirConfig(_FrozenModel):
    """Leaky-integrator reservoir dynamics and spectral normalization."""

    rho_target: float = 1.0
    alpha: float = 0.2
    bias: float = 0.0
    activation: Literal["tanh", "rate"] = "tanh"
    k_sub: int | Literal["auto"] = "auto"
    sigma_noise: float = 1e-5
    sigma_in_noise: float = 0.0


class InputConfig(_FrozenModel):
    """Sensory input encoding and injection parameters."""

    mode: Literal["A", "B", "C", "C_energy_matched"] = "A"
    sensory_set: Literal["neuropil", "afferent"] = "neuropil"
    modality_map: Literal[
        "auto",
        "olfactory",
        "mechanosensory",
        "visual",
        "shared",
        "partitioned",
        "explicit",
    ] = "auto"
    explicit_map: tuple[tuple[int, str], ...] = ()
    include_visual_in_shared: bool = False
    gamma_in: float = 0.1
    p_inject: float = 0.2
    append_observed_mask: bool = False
    # Early-stopping input scaling (S1, S3): running statistics ("causal") or whole-series z-scores ("full").
    early_norm_mode: Literal["causal", "full"] = "causal"


class ReadoutConfig(_FrozenModel):
    """Pooling, random projection, ridge, calibration, and RLS readout parameters."""

    population: Literal["all", "output", "non_sensory"] = "all"
    pooling: Literal[
        "multiscale",
        "mean",
        "terminal",
        "projected_multiscale",
        "projected_mean",
        "projected_terminal",
    ] = "multiscale"
    lambda0: float = 1e-4
    lambda_grid: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
    use_cv: bool = False
    class_weight: Literal["none", "balanced"] = "none"
    d_proj: int = 512
    k_proj: int = 4
    gram_chunk_cols: int = 2048
    calibrate_temperature: bool = True
    default_beta: float = 10.0
    lambda_rls: float = 0.995
    lambda_reg: float = 1e-2
    rls_warmup_steps: int = 200


class PPOConfig(_FrozenModel):
    """PPO policy optimization parameters."""

    gamma: float = 1.0
    gae_lambda: float = 0.95
    n_envs: int = 32
    rollout_steps: int = 128
    n_epochs: int = 4
    minibatch_size: int = 256
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    max_steps: int = 50_000
    patience_updates: int = 15
    hidden_dim: int = 128
    obs_probe_logits: bool = False


class PlasticityConfig(_FrozenModel):
    """Three-factor modulated synaptic plasticity parameters."""

    plastic_set: Literal["kc_mbon", "selection", "custom"] = "kc_mbon"
    eta: float = 0.05
    eta_online: float = 1e-3
    beta_homeo: float = 1e-2
    kappa_max: float = 3.0
    tau_e: float = 20.0
    tau_x: float = 100.0
    gamma_x_ep: float = 0.05
    gamma_r: float = 0.05
    gamma_sigma: float = 0.01
    dan_routing: Literal["scalar", "compartment"] = "scalar"
    reward_type: Literal["prior_balanced", "brier"] = "prior_balanced"
    max_epochs: int = 50
    patience_epochs: int = 5
    use_online_rls: bool = True


class StrategyConfig(_FrozenModel):
    """Training, RL reward shaping, feedback, and routing strategy configuration."""

    name: Literal[
        "static_ridge",
        "s1_active_rl",
        "s2_plasticity",
        "s3_hybrid",
        "s4_feedback",
        "s5_routing",
    ] = "static_ridge"
    c_wait: float = 0.1
    r_floor: float = 1.0
    gamma_time: float = 0.0
    r_max: float = 10.0
    c_obs: float = 0.05
    gamma_f: float = 0.999
    smdp_horizons: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 96)
    gamma_fb_forecast: float = 0.5
    gamma_fb_class: float = 0.1
    k_refine: int = 3
    polyak_alpha: float = 0.5
    routing_candidates: tuple[str, ...] = (
        "CX", "MB", "AL_AMM", "LX", "OL", "SNP", "INP", "VLNP", "VMNP", "PENP", "GNATH",
    )
    routing_variant: Literal["readout", "input", "separate"] = "readout"
    route_every: Literal["step", "sequence"] = "step"
    alpha_step: float = 0.25
    c_switch: float = 0.05
    c_size: float = 0.05
    permutation_control: Literal["none", "label_permute", "reward_permute"] = "none"

    @field_validator("name", mode="before")
    @classmethod
    def _normalize_strategy_name(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _STRATEGY_ALIASES.get(value, value)
        return value


class TaskConfig(_FrozenModel):
    """Task metadata configuration."""

    type: Literal["classification", "forecasting"] = "classification"
    forecast_mode: Literal["direct", "recursive", "mimo", "adaptive"] = "direct"
    horizon: int = 24
    protocol: Literal["A", "B"] = "A"
    channel_independent: bool = False
    global_model: bool = True
    n_classes: int | None = None


class HardwareConfig(_FrozenModel):
    """Device, batching, and VRAM/RAM budget parameters."""

    device: Literal["auto", "cuda", "cpu"] = "auto"
    batch_size: int = 32
    vram_gb: float = 8.0
    ram_gb: float = 64.0
    host_feature_dtype: Literal["float32", "float16"] = "float32"
    enable_fallbacks: bool = True


class TrackingConfig(_FrozenModel):
    """Experiment tracking destinations anchored on D:\\ workspace."""

    tensorboard_dir: str = "d:/Time sereis RL/artifacts/tensorboard"
    mlflow_tracking_uri: str = "sqlite:///d:/Time sereis RL/artifacts/mlflow/mlflow.db"
    mlflow_artifact_location: str = "file:///d:/Time sereis RL/artifacts/mlflow/runs"
    experiment_name: str = "biocrrl"
    run_name: str | None = None


_FLAT_PARAM_ALIASES: dict[str, tuple[str, str]] = {
    "selection": ("selection", "query"),
    "input_mode": ("input", "mode"),
    "ppo_gamma": ("ppo", "gamma"),
    "ppo_lr": ("ppo", "lr"),
    "strategy": ("strategy", "name"),
    "task_type": ("task", "type"),
}


class BioCRRLConfig(_FrozenModel):
    """Top-level immutable Bio-CR-RL configuration aggregate."""

    backend: Literal["pytorch", "tensorflow"] = "pytorch"
    tracking: tuple[Literal["tensorboard", "mlflow"], ...] = ()
    seed: int = 42
    connectome: ConnectomeConfig = Field(default_factory=ConnectomeConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    reservoir: ReservoirConfig = Field(default_factory=ReservoirConfig)
    input: InputConfig = Field(default_factory=InputConfig)
    readout: ReadoutConfig = Field(default_factory=ReadoutConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    plasticity: PlasticityConfig = Field(default_factory=PlasticityConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    task: TaskConfig = Field(default_factory=TaskConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    tracking_config: TrackingConfig = Field(default_factory=TrackingConfig)

    def sha256(self) -> str:
        """Compute canonical SHA-256 hex digest of this configuration."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_yaml(cls, path: str | Path) -> BioCRRLConfig:
        """Load and validate configuration from a YAML file."""
        with Path(path).open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.model_validate(raw)

    @classmethod
    def from_flat_params(cls, **kwargs: Any) -> BioCRRLConfig:
        """Construct nested BioCRRLConfig from flat estimator keyword arguments."""
        sections: dict[str, dict[str, Any]] = {}
        top_level: dict[str, Any] = {}
        for key, value in kwargs.items():
            if key in ("backend", "seed"):
                top_level[key] = value
                continue
            if key == "tracking":
                if isinstance(value, str):
                    top_level["tracking"] = (value,) if value else ()
                elif isinstance(value, list):
                    top_level["tracking"] = tuple(value)
                else:
                    top_level["tracking"] = value
                continue
            if key in cls.model_fields and isinstance(value, (dict, BaseModel)):
                top_level[key] = value
                continue
            if key not in _FLAT_PARAM_ROUTE:
                raise ValueError(f"Unknown configuration parameter: {key!r}")
            section, field_name = _FLAT_PARAM_ROUTE[key]
            if isinstance(value, list) and key in (
                "explicit_map", "lambda_grid", "smdp_horizons", "routing_candidates",
            ):
                value = tuple(value)
            sections.setdefault(section, {})[field_name] = value

        for section, fields in sections.items():
            existing = top_level.get(section)
            if isinstance(existing, BaseModel):
                top_level[section] = existing.model_copy(update=fields)
            elif isinstance(existing, dict):
                top_level[section] = {**existing, **fields}
            else:
                top_level[section] = fields
        return cls.model_validate(top_level)


def _build_flat_param_route() -> dict[str, tuple[str, str]]:
    route = dict(_FLAT_PARAM_ALIASES)
    sub_models: tuple[tuple[str, type[BaseModel]], ...] = (
        ("connectome", ConnectomeConfig),
        ("selection", SelectionConfig),
        ("reservoir", ReservoirConfig),
        ("input", InputConfig),
        ("readout", ReadoutConfig),
        ("ppo", PPOConfig),
        ("plasticity", PlasticityConfig),
        ("strategy", StrategyConfig),
        ("task", TaskConfig),
        ("hardware", HardwareConfig),
        ("tracking_config", TrackingConfig),
    )
    for section, model_cls in sub_models:
        for fname in model_cls.model_fields:
            route.setdefault(fname, (section, fname))
    return route


_FLAT_PARAM_ROUTE: dict[str, tuple[str, str]] = _build_flat_param_route()
