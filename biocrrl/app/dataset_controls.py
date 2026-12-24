"""Declarative widget tables for the dataset panel: chaos parameters and the shared download prompt."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_KEY = "dataset_panel_"


@dataclass(frozen=True)
class Control:
    """One generator setting: `kind` is "slider" (one value) or "range" (two values); `arg` is the generator keyword."""

    arg: str
    label: str
    low: float
    high: float
    value: float | tuple[float, float]
    step: float
    kind: str = "slider"
    help: str = ""


_MG_HELP = "tau < 16.8: periodic limit cycle; tau = 17: canonical chaos; tau >= 30: high-dimensional hyperchaos."
CHAOS_CONTROLS: dict[str, tuple[Control, ...]] = {
    "Mackey-Glass (Protocol A)": (Control("tau_stationary", "Delay tau", 5.0, 100.0, 17.0, 0.5, help=_MG_HELP),),
    "Mackey-Glass (drifting tau, Protocol B)": (
        Control("tau_stationary", "Warm-up tau", 5.0, 100.0, 17.0, 0.5, help=_MG_HELP),
        Control("tau_drift_range", "Stream drift range (tau min, tau max)", 5.0, 100.0, (17.0, 30.0), 0.5, "range",
                "The stream follows tau(n) = mid + half * sin(2 pi n / 10000) over this range."),
    ),
    "Lorenz-63 (Protocol A)": (Control("rho_stationary", "Rayleigh rho", 10.0, 60.0, 28.0, 0.5),),
    "Lorenz-63 (drifting rho, Protocol B)": (
        Control("rho_drift_range", "Stream drift range (rho min, rho max)", 10.0, 60.0, (24.0, 32.0), 0.5, "range",
                "Warm-up uses rho = 28; the stream follows rho(n) = mid + half * cos(2 pi n / 5000)."),
    ),
    "Lorenz-96 (Protocol A)": (
        Control("forcing_stationary", "Forcing F", 1.0, 20.0, 8.0, 0.5),
        Control("dim", "Dimension D (channels)", 4, 40, 8, 1),
    ),
}


def render_controls(st: Any, system: str) -> dict[str, Any]:
    """Render the generator settings of one system and return them as generator keyword arguments."""
    settings: dict[str, Any] = {}
    for c in CHAOS_CONTROLS.get(system, ()):
        key = f"{_KEY}chaos_{c.arg}_{system}"
        number = int if isinstance(c.step, int) else float
        value = st.slider(c.label, number(c.low), number(c.high), c.value, step=number(c.step), key=key,
                          help=c.help or None)
        settings[c.arg] = tuple(number(v) for v in value) if c.kind == "range" else number(value)
    return settings


def offer_download(st: Any, name: str, where: str, button: str, key: str, fetch: Callable[[], Any]) -> Any:
    """Explain that `name` is missing, and run `fetch` only when the user clicks the download button."""
    st.info(f"{name} is not on this machine yet. Downloads are stored in {where}.")
    if not st.button(button, key=_KEY + key):
        return None
    with st.spinner(f"Downloading {name}..."):
        return fetch()


def availability(name: str, local: set[str]) -> str:
    """Selectbox label telling whether a dataset is already on disk."""
    return f"{name}  ✓ local" if name in local else f"{name}  ⬇ downloadable"
