"""Sidebar configuration: core selectors, circuit selection, hyperparameter panels, estimate, and Run button."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np

from biocrrl.app import runner
from biocrrl.app.contracts import BackendChoice, LoadedDatasetBundle, SidebarSelection, TaskType
from biocrrl.app.param_specs import ESTIMATE_PARAMS, PARAM_SPECS, SECTIONS, ParamSpec, SpecContext
from biocrrl.connectome.parser import ResolvedSelection, SelectionParser
from biocrrl.connectome.taxonomy import TaxonomyRegistry
from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.exceptions import BioCRRLError

_PREFIX = "sidebar_config_"
_STORE = f"{_PREFIX}store"
_DATASET_FIELDS = ("horizon", "protocol")

CORE_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("task_type", "Task", "select", "core", "", ("classification", "forecasting"),
              {"classification": "Classification", "forecasting": "Forecasting"}),
    ParamSpec("strategy", "Strategy", "select", "core", "",
              ("static_ridge", "s1_active_rl", "s2_plasticity", "s3_hybrid", "s4_feedback", "s5_routing"),
              {"static_ridge": "Static reservoir + ridge / online RLS",
               "s1_active_rl": "S1: active early stopping / horizon selection (PPO)",
               "s2_plasticity": "S2: dopaminergic three-factor plasticity",
               "s3_hybrid": "S3: hybrid plasticity + PPO", "s4_feedback": "S4: closed-loop feedback",
               "s5_routing": "S5: 11-region connectome routing"}),
    ParamSpec("backend", "Compute backend", "select", "core", "", ("pytorch", "tensorflow", "both"),
              {"pytorch": "PyTorch", "tensorflow": "TensorFlow", "both": "Compare both (PyTorch vs TensorFlow)"}),
    ParamSpec("seed", "Seed", "number", "core", "", low=0, high=999_999, step=1),
)

SUPER_REGION_ROLES: dict[str, str] = {
    "CX": "central complex: navigation", "MB": "mushroom body: associative learning",
    "AL_AMM": "antennal lobe + AMMC: smell, hearing", "LX": "lateral complex + horn: innate behaviour",
    "OL": "optic lobes: vision", "SNP": "superior neuropils: association",
    "INP": "inferior neuropils: MB-CX relay", "VLNP": "ventrolateral: visual and auditory features",
    "VMNP": "ventromedial: premotor", "PENP": "periesophageal: taste, internal state",
    "GNATH": "gnathal ganglia: feeding, descending motor",
}


@dataclass(frozen=True)
class CoreSelection:
    """Always-visible choices that the other panels depend on."""

    task_type: TaskType
    strategy: str
    backend: BackendChoice
    seed: int


@dataclass(frozen=True)
class SelectionStatus:
    """Outcome of parsing one selection expression."""

    query: str
    resolved: ResolvedSelection | None
    error: str | None = None


@lru_cache(maxsize=4)
def param_defaults(task_type: TaskType) -> Mapping[str, Any]:
    """Defaults from the config schema, overridden by the task estimator's own signature."""
    config = BioCRRLConfig(task={"type": task_type}).model_dump()
    nested = {k: v for section in config.values() if isinstance(section, dict) for k, v in section.items()}
    estimator = runner.build_estimator(task_type, {}).get_params(deep=False)
    return {**nested, **estimator, "task_type": "classification"}


@lru_cache(maxsize=1)
def _taxonomy() -> TaxonomyRegistry:
    return TaxonomyRegistry(BioCRRLConfig().connectome.taxonomy_path)


def resolve_selection(query: str) -> SelectionStatus:
    """Parse a selection expression, returning the reason instead of raising when it is invalid."""
    try:
        return SelectionStatus(query, SelectionParser(_taxonomy()).parse(query))
    except BioCRRLError as exc:
        return SelectionStatus(query, None, str(exc))


def disabled_reason(spec: ParamSpec, ctx: SpecContext) -> str | None:
    """Why the backend would ignore this control right now, or None when it is live."""
    if spec.name not in runner.accepted_params(ctx.task_type):  # type: ignore[arg-type]
        return f"The {ctx.task_type} estimator does not support this yet."
    return spec.block_reason(ctx)


def collect_params(core: CoreSelection, query: str, ctx: SpecContext) -> dict[str, Any]:
    """Build constructor kwargs from every live control; hidden and disabled ones keep estimator defaults."""
    params = {s.name: ctx.values[s.name] for s in PARAM_SPECS if s.show(ctx) and disabled_reason(s, ctx) is None}
    backend = "pytorch" if core.backend == "both" else core.backend
    return {**params, "selection": query, "strategy": core.strategy, "backend": backend, "seed": core.seed}


def dataset_token(bundle: LoadedDatasetBundle) -> tuple[Any, ...]:
    """Identity of a dataset; a new token resets horizon and protocol to that dataset's values."""
    lengths = tuple(np.shape(x)[-1] for x in (() if bundle.X_train is None else bundle.X_train))
    return (bundle.name, bundle.task_type, np.shape(bundle.y_train), np.shape(bundle.y_test), lengths,
            *(bundle.metadata.get(name) for name in _DATASET_FIELDS))


def forecast_steps(bundle: LoadedDatasetBundle | None) -> int | None:
    """Number of forecastable test steps, or None when no forecasting dataset is loaded."""
    if bundle is None or bundle.task_type != "forecasting":
        return None
    return int(np.atleast_2d(np.asarray(bundle.y_test)).shape[1])


def run_blocker(core: CoreSelection, bundle: LoadedDatasetBundle | None, status: SelectionStatus) -> str | None:
    """Reason the experiment cannot start, or None."""
    if bundle is None:
        return "Load a dataset to run."
    if bundle.task_type != core.task_type:
        return f"The loaded dataset is for {bundle.task_type}."
    return None if status.error is None else "Fix the circuit selection to run."


def estimate_key(bundle: LoadedDatasetBundle, params: Mapping[str, Any]) -> tuple[Any, ...]:
    """Cache key over everything that changes the memory estimate."""
    return (dataset_token(bundle), *(params.get(name) for name in ESTIMATE_PARAMS))


@lru_cache(maxsize=1)
def hardware_label() -> tuple[str, bool]:
    """Return (GPU name or fallback text, CUDA available)."""
    import torch

    has_gpu = torch.cuda.is_available()
    return (torch.cuda.get_device_name(0) if has_gpu else "No CUDA GPU: running on CPU"), has_gpu


def _seed_state(st: Any, key: str, value: Any) -> None:
    if key not in st.session_state:
        st.session_state[key] = value


def _native(widget: str, extra: Callable[[ParamSpec, SpecContext], dict[str, Any]]) -> Callable[..., Any]:
    """Adapt one Streamlit widget to the common renderer signature."""
    def render(st: Any, spec: ParamSpec, key: str, value: Any, ctx: SpecContext, **kw: Any) -> Any:
        _seed_state(st, key, value)
        return getattr(st, widget)(spec.label, key=key, **extra(spec, ctx), **kw)
    return render


def _choice_args(spec: ParamSpec, ctx: SpecContext) -> dict[str, Any]:
    return {"options": spec.allowed_options(ctx),
            "format_func": lambda v: spec.labels.get(v, f"{v:g}" if isinstance(v, float) else str(v))}


def _numeric_args(spec: ParamSpec, ctx: SpecContext) -> dict[str, Any]:
    return {"min_value": spec.low, "max_value": spec.upper(ctx), "step": spec.step, "format": spec.fmt}


def _text(st: Any, spec: ParamSpec, key: str, value: Any, ctx: SpecContext, **kw: Any) -> str | None:
    _seed_state(st, key, value or "")
    return st.text_input(spec.label, key=key, **kw).strip() or param_defaults(ctx.task_type)[spec.name]


def _flags(st: Any, spec: ParamSpec, key: str, value: Any, ctx: SpecContext, **kw: Any) -> tuple[Any, ...]:
    for option in spec.options:
        _seed_state(st, f"{key}_{option}", option in value)
    return tuple(o for o in spec.options if st.checkbox(spec.labels[o], key=f"{key}_{o}", **kw))


WIDGETS: dict[str, Callable[..., Any]] = {
    "select": _native("selectbox", _choice_args),
    "select_slider": _native("select_slider", _choice_args),
    "slider": _native("slider", _numeric_args),
    "number": _native("number_input", _numeric_args),
    "checkbox": _native("checkbox", lambda spec, ctx: {}),
    "text": _text,
    "flags": _flags,
}


def _current_value(st: Any, spec: ParamSpec, ctx: SpecContext) -> Any:
    """Value after the user's latest edit, legal for ctx; falls back to the remembered value, then the default."""
    key, default = _PREFIX + spec.name, param_defaults(ctx.task_type)[spec.name]
    remembered = st.session_state.setdefault(_STORE, {}).get(spec.name, default)
    if spec.kind == "flags":
        remembered = tuple(v for v in spec.options if st.session_state.get(f"{key}_{v}", v in remembered))
        return spec.coerce(remembered, ctx, default)
    value = st.session_state.get(key, remembered)
    if spec.kind == "text":
        return value or default
    legal = spec.coerce(value, ctx, default)
    if key in st.session_state and legal != value:
        st.session_state[key] = legal  # e.g. the horizon after switching to a shorter test series
    return legal


def _render_field(st: Any, spec: ParamSpec, ctx: SpecContext, reason: str | None = None) -> Any:
    """Draw one control. A disabled one shows the default the backend will use and keeps the user's own value."""
    render = WIDGETS[spec.kind]
    if reason is not None:
        value, key = param_defaults(ctx.task_type)[spec.name], f"{_PREFIX}{spec.name}_off_{ctx.task_type}"
        return render(st, spec, key, value, ctx, help=f"Not active. {reason}", disabled=True)
    value = render(st, spec, _PREFIX + spec.name, _current_value(st, spec, ctx), ctx, help=spec.help or None)
    st.session_state[_STORE][spec.name] = value
    return value


def _pick_super_region(st: Any) -> str:
    return st.selectbox("Super-region", options=tuple(_taxonomy().super_regions), key=f"{_PREFIX}super_region",
                        format_func=lambda code: f"{code} ({SUPER_REGION_ROLES.get(code, 'no description')})")


def _pick_all(st: Any) -> str:
    st.caption("Largest circuit: slow to load and memory-hungry.")
    return "ALL"


def _pick_atomic(st: Any) -> str:
    return "+".join(st.multiselect("Neuropils", options=_taxonomy().neuropils, key=f"{_PREFIX}neuropils"))


def _pick_expression(st: Any) -> str:
    _seed_state(st, f"{_PREFIX}expression", "CX+MB")
    return st.text_input("Expression", key=f"{_PREFIX}expression",
                         help="Join super-regions or neuropils with + and -, e.g. ALL-OL or AL_L+AL_R+MB-NO.").strip()


SELECTION_MODES: dict[str, Callable[[Any], str]] = {
    "11 functional super-regions": _pick_super_region,
    "Full brain (ALL)": _pick_all,
    "Individual neuropils": _pick_atomic,
    "Custom expression (+/-)": _pick_expression,
}


def _render_selection(st: Any, null_model: str) -> SelectionStatus:
    mode = st.selectbox("Selection mode", options=tuple(SELECTION_MODES), key=f"{_PREFIX}selection_mode")
    status = resolve_selection(SELECTION_MODES[mode](st))
    if status.resolved is None:
        st.error(status.error)
        return status
    count, layer = len(status.resolved.neuropils), status.resolved.canonical_layer
    st.badge(f"{count} neuropil{'s' if count != 1 else ''}, Layer {layer}", icon=":material/check:", color="green")
    if null_model == "snowball" and layer == 5:
        st.warning("A snowball of the full brain is the real circuit, not a surrogate. Pick a smaller selection.")
    return status


def _sync_dataset_defaults(st: Any, bundle: LoadedDatasetBundle | None) -> None:
    """On a dataset change, reset horizon and protocol to the dataset's own values."""
    key = f"{_PREFIX}dataset_token"
    if forecast_steps(bundle) is None or st.session_state.get(key) == (token := dataset_token(bundle)):
        return
    st.session_state[key] = token
    for name in _DATASET_FIELDS:
        default = param_defaults("forecasting")[name]
        st.session_state[_PREFIX + name] = type(default)(bundle.metadata.get(name) or default)


def _render_estimate(st: Any, bundle: LoadedDatasetBundle | None, params: dict[str, Any], blocked: bool) -> None:
    cache, last = st.session_state.setdefault(f"{_PREFIX}estimates", {}), f"{_PREFIX}last_estimate"
    key = None if blocked or bundle is None else estimate_key(bundle, params)
    if st.button("Estimate memory", key=f"{_PREFIX}estimate", disabled=key is None, width="stretch",
                 help="Loads the circuit, so large selections can take a while. Computed before any fallback."):
        data = bundle.X_train if bundle.task_type == "classification" else bundle.y_train
        try:
            with st.spinner("Loading circuit..."):
                estimate = runner.build_estimator(bundle.task_type, params).estimate_resources(data)
            cache[key] = (estimate.vram_mb, estimate.ram_mb)
        except (BioCRRLError, ValueError, RuntimeError, OSError, MemoryError) as exc:
            st.error(f"Could not estimate memory: {exc}")
    if key in cache:
        st.session_state[last] = key
    if last not in st.session_state:
        return
    shown = cache[st.session_state[last]]
    for column, label, value in zip(st.columns(2), ("VRAM (MB)", "Host RAM (MB)"), shown):
        column.metric(label, f"{value:,.0f}")
    if key != st.session_state[last]:
        st.caption(":orange[Out of date: settings changed since this estimate.]")


def render_core_selectors(st: Any) -> CoreSelection:
    """Render task, strategy, backend, and seed."""
    ctx = SpecContext("classification", "")
    return CoreSelection(**{spec.name: _render_field(st, spec, ctx) for spec in CORE_SPECS})


def render_sidebar_config(st: Any, core: CoreSelection, bundle: LoadedDatasetBundle | None) -> SidebarSelection:
    """Render every hyperparameter panel, the memory estimate, and the Run button."""
    _sync_dataset_defaults(st, bundle)
    ctx = SpecContext(core.task_type, core.strategy, {}, forecast_steps(bundle))
    ctx = replace(ctx, values={spec.name: _current_value(st, spec, ctx) for spec in PARAM_SPECS})
    values, status = dict(ctx.values), SelectionStatus("", None)
    for section in SECTIONS:
        with st.expander(section.title, expanded=section.expanded, icon=section.icon):
            if section.key == "connectome":
                status = _render_selection(st, values["null_model"])
            if section.key == "hardware":
                name, has_gpu = hardware_label()
                st.badge(name, icon=":material/memory:", color="green" if has_gpu else "gray")
            for spec in (s for s in PARAM_SPECS if s.section == section.key and s.show(ctx)):
                reason = disabled_reason(spec, ctx)
                rendered = _render_field(st, spec, ctx, reason)
                values[spec.name] = values[spec.name] if reason else rendered
    params = collect_params(core, status.query, replace(ctx, values=values))
    blocker = run_blocker(core, bundle, status)
    _render_estimate(st, bundle, params, blocked=blocker is not None)
    clicked = st.button("Run experiment", key=f"{_PREFIX}run", type="primary", icon=":material/play_arrow:",
                        disabled=blocker is not None, width="stretch")
    if blocker:
        st.caption(blocker)
    return SidebarSelection(core.task_type, core.strategy, core.backend, params, bool(clicked) and blocker is None)
