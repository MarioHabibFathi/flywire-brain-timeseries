"""Declarative hyperparameter table for the sidebar: one ParamSpec per control, no Streamlit code."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

CLS, FC = "classification", "forecasting"
STATIC, S1, S2, S3, S4, S5 = (
    "static_ridge", "s1_active_rl", "s2_plasticity", "s3_hybrid", "s4_feedback", "s5_routing",
)


@dataclass(frozen=True)
class SpecContext:
    """What visibility rules can see: task, strategy, current control values, and test length."""

    task_type: str
    strategy: str
    values: Mapping[str, Any] = field(default_factory=dict)
    test_length: int | None = None


@dataclass(frozen=True)
class Rule:
    """Composable predicate over a SpecContext (Specification pattern)."""

    test: Callable[[SpecContext], bool]

    def __call__(self, ctx: SpecContext) -> bool:
        return self.test(ctx)

    def __and__(self, other: Rule) -> Rule:
        return Rule(lambda c: self(c) and other(c))

    def __or__(self, other: Rule) -> Rule:
        return Rule(lambda c: self(c) or other(c))

    def __invert__(self) -> Rule:
        return Rule(lambda c: not self(c))


def strategy_in(*names: str) -> Rule:
    """True when the selected strategy is one of names."""
    return Rule(lambda c: c.strategy in names)


def value_in(name: str, *options: Any) -> Rule:
    """True when control `name` currently holds one of options."""
    return Rule(lambda c: c.values.get(name) in options)


ALWAYS = Rule(lambda c: True)
IS_CLS = Rule(lambda c: c.task_type == CLS)
IS_FC = Rule(lambda c: c.task_type == FC)
PROJECTED = Rule(lambda c: str(c.values.get("pooling", "")).startswith("projected_"))
ADAPTIVE = value_in("forecast_mode", "adaptive")
PROTOCOL_B = value_in("protocol", "B")
S2_STREAM = strategy_in(S2) & PROTOCOL_B
CLS_PPO = IS_CLS & strategy_in(S1, S3, S5)
ANY_PPO = CLS_PPO | strategy_in(S1, S3)
FC_RLS = IS_FC & ((strategy_in(STATIC, S4) & ADAPTIVE) | strategy_in(S2, S3))


@dataclass(frozen=True)
class ParamSpec:
    """One control. `show` hides irrelevant controls; `blocked` lists (rule, reason) pairs that disable it.

    A control whose name the task's estimator does not accept is also disabled, by the renderer.
    """

    name: str
    label: str
    kind: str
    section: str
    help: str = ""
    options: tuple[Any, ...] = ()
    labels: Mapping[Any, str] = field(default_factory=dict)
    low: float | None = None
    high: float | None = None
    step: float | None = None
    fmt: str | None = None
    show: Rule = ALWAYS
    blocked: tuple[tuple[Rule, str], ...] = ()
    options_for: tuple[tuple[Rule, tuple[Any, ...]], ...] = ()
    high_from: Callable[[SpecContext], int | None] | None = None

    def allowed_options(self, ctx: SpecContext) -> tuple[Any, ...]:
        """Options the current strategy really honours."""
        return next((opts for rule, opts in self.options_for if rule(ctx)), self.options)

    def upper(self, ctx: SpecContext) -> float | None:
        """Upper bound, taken from the dataset when the spec asks for it."""
        dynamic = self.high_from(ctx) if self.high_from else None
        return self.high if dynamic is None else dynamic

    def block_reason(self, ctx: SpecContext) -> str | None:
        """First reason this control has no effect in the current context, or None."""
        return next((reason for rule, reason in self.blocked if rule(ctx)), None)

    def coerce(self, value: Any, ctx: SpecContext, default: Any) -> Any:
        """Return value if still legal in this context, the nearest bound, or the default."""
        options = self.allowed_options(ctx)
        if self.kind == "flags":
            return tuple(v for v in options if v in value)
        if options:
            return value if value in options else default
        if self.low is not None:
            value = max(value, self.low)
        high = self.upper(ctx)
        return value if high is None else min(value, high)


@dataclass(frozen=True)
class Section:
    """One collapsible sidebar panel."""

    key: str
    title: str
    icon: str
    expanded: bool = False


SECTIONS: tuple[Section, ...] = (
    Section("connectome", "Connectome Topology & Null Controls", ":material/neurology:", True),
    Section("reservoir", "Reservoir Dynamics & Sensory Input", ":material/bolt:"),
    Section("readout", "Readout, Projection & Regularisation", ":material/straighten:"),
    Section("strategy", "Strategy & Task Hyperparameters", ":material/target:"),
    Section("hardware", "Hardware Budget & Tracking", ":material/memory:"),
)

_CONNECTOME = (
    ParamSpec("null_model", "Null / surrogate model", "select", "connectome",
              "Replaces the real wiring with a matched surrogate. 'snowball' also loads the full brain.",
              ("none", "er", "ws", "ms", "snowball"),
              {"none": "Real FlyWire v783", "er": "Erdős–Rényi random", "ws": "Watts–Strogatz small-world",
               "ms": "Maslov–Sneppen degree-preserving", "snowball": "Connected BFS subgraph"}),
    ParamSpec("null_index", "Null replicate", "number", "connectome",
              "Draws another surrogate for the same Seed. Changing Seed draws a new one too, but also changes the model.",
              low=0, high=99, step=1, show=~value_in("null_model", "none")),
    ParamSpec("membership", "Neuron membership", "select", "connectome",
              "How neurons are assigned to the selected neuropils.", ("synapse", "neuron")),
    ParamSpec("theta_syn", "Synapse threshold", "slider", "connectome",
              "Minimum synapse count for a connection to be kept.", low=1, high=20, step=1),
    ParamSpec("weight_norm", "Weight normalisation", "select", "connectome", "", ("none", "in_strength"),
              {"none": "None (raw hub structure)", "in_strength": "In-strength"}),
    ParamSpec("exclude_modulatory", "Exclude modulatory neurons", "checkbox", "connectome",
              "Drops dopamine, serotonin and octopamine neurons."),
    ParamSpec("synaptic_dropout", "Synaptic dropout", "slider", "connectome",
              "Fraction of connections removed at random. Each Seed removes a different set.",
              low=0.0, high=0.8, step=0.05),
)

_RESERVOIR = (
    ParamSpec("alpha", "Leak rate (alpha)", "slider", "reservoir", "", low=0.01, high=1.0, step=0.01),
    ParamSpec("rho_target", "Spectral radius (rho)", "slider", "reservoir",
              "Each new value extracts and caches a new circuit.", low=0.1, high=1.5, step=0.05),
    ParamSpec("activation", "Activation", "select", "reservoir", "", ("tanh", "rate"), {"rate": "rate (rectified)"}),
    ParamSpec("k_sub", "Micro-steps per sample (k_sub)", "select", "reservoir",
              "Auto: 3 when the median length is below 50, otherwise 1.", ("auto", *range(1, 11))),
    ParamSpec("sigma_noise", "Reservoir noise", "select", "reservoir",
              "Used during S2 online synaptic adaptation and Tab 3 Connectome SNR diagnostics. Feature harvesting "
              "and trajectory caching run deterministically at 0.0 (v14.3 §3.5).",
              (0.0, 1e-6, 1e-5, 1e-4, 1e-3)),
    ParamSpec("input_mode", "Input mode", "select", "reservoir", "", ("A", "B", "C", "C_energy_matched"),
              {"A": "A: sparse sensory uniform", "B": "B: Bernoulli injection", "C": "C: global Gaussian",
               "C_energy_matched": "C: energy-matched Gaussian"}),
    ParamSpec("gamma_in", "Input gain (gamma_in)", "slider", "reservoir", "", low=0.01, high=2.0, step=0.01),
    ParamSpec("sensory_set", "Sensory pool", "select", "reservoir", "", ("neuropil", "afferent"),
              show=~value_in("input_mode", "C")),
    ParamSpec("modality_map", "Modality map", "select", "reservoir",
              "Small selections fall back to another pool when the chosen one has too few neurons.",
              ("auto", "olfactory", "mechanosensory", "visual", "shared", "partitioned"),
              show=~value_in("input_mode", "C")),
    ParamSpec("append_observed_mask", "Append missing-value mask", "checkbox", "reservoir",
              "Adds observed/missing indicator channels.", show=IS_CLS),
    ParamSpec("early_norm_mode", "Early-stopping normalisation", "select", "reservoir",
              "Causal: each step is scaled with statistics of the values seen so far (no look-ahead). Full: gaps "
              "are filled causally, then each whole series is z-normalised, as in archives distributed "
              "z-normalised; the scale of later values then reaches earlier decisions.",
              ("causal", "full"), {"causal": "causal (running statistics)", "full": "full series (z-normalised)"},
              show=IS_CLS & strategy_in(S1, S3)),
)

_POOLED = IS_CLS & strategy_in(STATIC, S2, S4)
_NEEDS_PROJECTION = "Only used with a projected pooling mode."
_READOUT = (
    ParamSpec("pooling", "Pooling", "select", "readout", "How reservoir states are summarised over time.",
              ("multiscale", "mean", "terminal", "projected_multiscale", "projected_mean", "projected_terminal"),
              show=_POOLED),
    ParamSpec("population", "Readout population", "select", "readout",
              "Circuits with fewer than 10 output neurons use all neurons. 'Non-sensory' leaves out every neuron that "
              "receives the input directly; if none is left, all are used.",
              ("all", "output", "non_sensory"),
              {"output": "output (MBON + CX_out + DN)", "non_sensory": "non-sensory"}, show=_POOLED,
              blocked=((PROJECTED, "Projected pooling always reads every neuron."),)),
    ParamSpec("lambda0", "Ridge strength (lambda0)", "select_slider", "readout", "",
              (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0),
              show=IS_FC | strategy_in(STATIC, S2, S4, S5),
              blocked=((IS_CLS & strategy_in(STATIC, S2) & value_in("use_cv", True), "Chosen by cross-validation."),
                       (IS_FC & ((strategy_in(STATIC) & ADAPTIVE) | (strategy_in(S2) & (ADAPTIVE | PROTOCOL_B))),
                        "Online RLS is used here; set lambda_reg instead."))),
    ParamSpec("use_cv", "Tune lambda0 by cross-validation", "checkbox", "readout", "",
              show=IS_FC | strategy_in(STATIC, S2, S4)),
    ParamSpec("class_weight", "Class weighting", "select", "readout", "", ("none", "balanced"),
              show=IS_CLS & strategy_in(STATIC, S2, S4, S5)),
    ParamSpec("d_proj", "Projection size (d_proj)", "select", "readout",
              "S5 regional experts are capped at 256.", (128, 256, 512, 1024, 2048),
              blocked=((IS_CLS & strategy_in(STATIC) & ~PROJECTED, _NEEDS_PROJECTION),)),
    ParamSpec("k_proj", "Projection sparsity (k_proj)", "select", "readout", "", (2, 4, 8),
              blocked=((IS_CLS & strategy_in(STATIC) & ~PROJECTED, _NEEDS_PROJECTION),)),
    ParamSpec("calibrate_temperature", "Calibrate probabilities", "checkbox", "readout",
              "Fits a softmax temperature out of fold.", show=_POOLED),
    ParamSpec("lambda_rls", "RLS forgetting factor", "slider", "readout", "1.0 never forgets.",
              low=0.95, high=1.0, step=0.001, fmt="%.3f", show=FC_RLS | (IS_CLS & strategy_in(S2))),
    ParamSpec("lambda_reg", "RLS regularisation", "select_slider", "readout", "", (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
              show=FC_RLS | (IS_CLS & strategy_in(S2))),
)

_TASK = (
    ParamSpec("forecast_mode", "Forecast mode", "select", "strategy",
              "Direct fits one readout per step ahead; mimo fits all steps jointly; recursive feeds forecasts back.",
              ("direct", "recursive", "mimo", "adaptive"), show=IS_FC,
              blocked=((strategy_in(S1, S3, S5), "This strategy always forecasts recursively, one step at a time."),
                       (S2_STREAM, "S2 under protocol B always uses online RLS."))),
    ParamSpec("horizon", "Forecast horizon", "number", "strategy",
              "Follows the dataset; cannot exceed the test length.", low=1, step=1, show=IS_FC,
              high_from=lambda c: c.test_length),
    ParamSpec("protocol", "Evaluation protocol", "select", "strategy",
              "B also scores a one-pass stream over the test series. Only S2 trains differently under B.",
              ("A", "B"), {"A": "A: frozen test", "B": "B: continuous stream"}, show=IS_FC),
    ParamSpec("sigma_in_noise", "Input noise (training)", "slider", "strategy", "Stabilises recursive forecasts.",
              low=0.0, high=0.5, step=0.01,
              show=IS_FC & strategy_in(STATIC, S2, S4) & value_in("forecast_mode", "recursive") & ~S2_STREAM,
              blocked=((strategy_in(S4), "S4 does not read this setting yet."),)),
)

_STREAMING_ETA = "S3 forecasting adapts online; set the online learning rate instead."
_STRATEGY = (
    ParamSpec("c_wait", "Waiting cost (c_wait)", "slider", "strategy", "Higher values stop earlier.",
              low=0.0, high=1.0, step=0.01, show=IS_CLS & strategy_in(S1, S3)),
    ParamSpec("c_obs", "Observation cost (c_obs)", "slider", "strategy", "Higher values favour longer horizons.",
              low=0.0, high=0.5, step=0.01, show=IS_FC & strategy_in(S1, S3)),
    ParamSpec("gamma_f", "Forecast discount (gamma_f)", "slider", "strategy", "Also used as the PPO discount.",
              low=0.95, high=1.0, step=0.001, fmt="%.3f", show=IS_FC & strategy_in(S1, S3)),
    ParamSpec("plastic_set", "Plastic synapses", "select", "strategy",
              "Selections without KC->MBON synapses fall back to all synapses.", ("kc_mbon", "selection"),
              {"kc_mbon": "KC->MBON", "selection": "All subcircuit synapses"}, show=strategy_in(S2, S3)),
    ParamSpec("eta", "Learning rate (eta)", "number", "strategy", "", low=1e-4, high=0.5, step=0.005, fmt="%.4f",
              show=strategy_in(S2, S3),
              blocked=((IS_FC & strategy_in(S3), _STREAMING_ETA),
                       (IS_FC & S2_STREAM, "Protocol B uses the online learning rate."))),
    ParamSpec("eta_online", "Online learning rate", "number", "strategy", "",
              low=1e-5, high=0.05, step=0.0005, fmt="%.5f", show=IS_FC & strategy_in(S2, S3),
              blocked=((strategy_in(S2) & ~PROTOCOL_B, "S2 uses this under protocol B only."),)),
    ParamSpec("dan_routing", "Dopamine routing", "select", "strategy", "", ("scalar", "compartment"),
              {"compartment": "compartment (PAM / PPL1 / PPL2)"}, show=strategy_in(S2, S3)),
    ParamSpec("reward_type", "Plasticity reward", "select", "strategy",
              "Prior-balanced rewards right or wrong; Brier rewards how close the class probabilities were.",
              ("prior_balanced", "brier"), show=IS_CLS & strategy_in(S2)),
    ParamSpec("max_epochs", "Plasticity epochs (max)", "slider", "strategy", "Large training sets run fewer epochs.",
              low=1, high=100, step=1, show=strategy_in(S2, S3),
              blocked=((~(IS_CLS & strategy_in(S2)), "Only S2 classification trains in epochs."),)),
    ParamSpec("gamma_fb_class", "Feedback gain", "slider", "strategy", "", low=0.0, high=0.5, step=0.01,
              show=IS_CLS & strategy_in(S4)),
    ParamSpec("gamma_fb_forecast", "Feedback gain", "slider", "strategy", "", low=0.0, high=1.0, step=0.01,
              show=IS_FC & strategy_in(S4)),
    ParamSpec("k_refine", "Refinement passes", "slider", "strategy", "", low=1, high=8, step=1, show=strategy_in(S4)),
    ParamSpec("routing_variant", "Routing variant", "select", "strategy", "", ("readout", "input", "separate"),
              show=strategy_in(S5), blocked=((ALWAYS, "Only readout routing is implemented."),)),
    ParamSpec("route_every", "Routing decision", "select", "strategy",
              "The router is trained and evaluated in this mode.", ("step", "sequence"),
              {"step": "every step", "sequence": "once per sequence (25% preview)"}, show=strategy_in(S5),
              blocked=((IS_FC, "S5 forecasting uses fixed regional weights, not a router."),)),
    ParamSpec("c_switch", "Switching cost", "slider", "strategy", "", low=0.0, high=0.3, step=0.01,
              show=strategy_in(S5), blocked=((IS_FC, "S5 forecasting never switches regions."),)),
    ParamSpec("c_size", "Region size cost", "slider", "strategy", "", low=0.0, high=0.3, step=0.01,
              show=strategy_in(S5)),
    ParamSpec("ppo_lr", "PPO learning rate", "number", "strategy", "", low=1e-5, high=1e-2, step=1e-4, fmt="%.5f",
              show=ANY_PPO),
    ParamSpec("ppo_gamma", "PPO discount", "slider", "strategy", "", low=0.9, high=1.0, step=0.005, fmt="%.3f",
              show=CLS_PPO),
    ParamSpec("n_envs", "Parallel environments", "slider", "strategy", "Reduced for small training sets.",
              low=4, high=64, step=4, show=ANY_PPO),
    ParamSpec("rollout_steps", "Rollout steps", "select", "strategy", "", (32, 64, 128, 256), show=ANY_PPO),
    ParamSpec("max_steps", "PPO steps (max)", "number", "strategy", "Small datasets stop earlier.",
              low=1_000, high=200_000, step=1_000, show=ANY_PPO),
    ParamSpec("hidden_dim", "Policy hidden size", "select", "strategy", "", (64, 128, 256), show=ANY_PPO),
    ParamSpec("obs_probe_logits", "Show the policy class probabilities", "checkbox", "strategy",
              "Adds a supervised class probe to what the policy sees. Report such runs as 'RL + probe features'.",
              show=IS_CLS & strategy_in(S1)),
    ParamSpec("permutation_control", "Negative control", "select", "strategy",
              "Sanity check: shuffled labels or rewards should remove the learned signal.",
              ("none", "label_permute", "reward_permute"),
              {"label_permute": "permute labels", "reward_permute": "permute rewards"},
              show=strategy_in(S1, S2, S3, S5),
              options_for=((IS_FC, ("none", "reward_permute")),),
              blocked=((IS_FC & strategy_in(S5), "S5 forecasting has no reward to permute."),)),
)

_HARDWARE = (
    ParamSpec("device", "Device", "select", "hardware", "", ("auto", "cuda", "cpu")),
    ParamSpec("batch_size", "Batch size", "select", "hardware", "", (4, 8, 16, 32, 64, 128),
              blocked=((IS_FC & ~strategy_in(S1, S3), "This strategy processes the series one step at a time."),)),
    ParamSpec("vram_gb", "VRAM budget (GB)", "number", "hardware", "", low=0.5, high=96.0, step=0.5, fmt="%.1f"),
    ParamSpec("ram_gb", "Host RAM budget (GB)", "number", "hardware", "", low=1.0, high=1024.0, step=1.0, fmt="%.1f"),
    ParamSpec("enable_fallbacks", "Shrink the run to fit the budget", "checkbox", "hardware",
              "May reduce the batch size, change pooling, or move to CPU. When off, an oversized run fails."),
    ParamSpec("tracking", "Tracking", "flags", "hardware", "Logs the run to the workspace tracking folder.",
              ("tensorboard", "mlflow"), {"tensorboard": "Log to TensorBoard", "mlflow": "Log to MLflow"}),
    ParamSpec("experiment_name", "Experiment name", "text", "hardware", "",
              show=~value_in("tracking", ())),
    ParamSpec("run_name", "Run name (optional)", "text", "hardware", "", show=~value_in("tracking", ())),
)

PARAM_SPECS: tuple[ParamSpec, ...] = (*_CONNECTOME, *_RESERVOIR, *_READOUT, *_TASK, *_STRATEGY, *_HARDWARE)

# Everything that changes the circuit or the memory estimate.
ESTIMATE_PARAMS = (
    "selection", "membership", "null_model", "null_index", "theta_syn", "weight_norm", "exclude_modulatory",
    "synaptic_dropout", "rho_target", "seed", "strategy", "backend", "device", "batch_size", "pooling",
    "d_proj", "k_proj",
)
