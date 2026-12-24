"""Pure display builders for the experiment tab: figures, tables, and the training log (no Streamlit)."""

from __future__ import annotations

import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from biocrrl.app.contracts import LoadedDatasetBundle

# Validated reference palette (dataviz skill): the same hues, stepped per surface.
_PALETTES: dict[bool, dict[str, Any]] = {
    False: {
        "blue": "#257de0", "orange": "#f47230", "muted": "#8a8a8a", "ink": "#666666",
        "ramp": ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
    },
    True: {
        "blue": "#338ced", "orange": "#e76624", "muted": "#8a8a8a", "ink": "#9c9c9c",
        "ramp": ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"],
    },
}
_MAX_ANNOTATED_CLASSES = 12

S5_CONTROL_LABELS: dict[str, str] = {
    "best_full_brain_expert_acc": "Best single expert (full-brain run)",
    "best_isolated_region_acc": "Best region run alone (isolated circuit)",
    "uniform_logp_average_acc": "Uniform average of all experts",
    "calibrated_confidence_routing_acc": "Most-confident expert at each step",
    "switching_matched_random_acc": "Random routing (matched switch rate)",
    "oracle_ceiling_acc": "Oracle ceiling (any expert correct)",
}
S5_CARDS: tuple[tuple[str, str, str], ...] = (
    ("arnf", "ARNF", "Share of neurons read out, on average."),
    ("trcf", "TRCF", "Share of the reservoir actually simulated."),
    ("mean_switch_rate", "Switch rate", "Expert changes per step."),
)
METRIC_SPECS: dict[str, tuple[str, str, str]] = {
    "accuracy": ("Test accuracy", ".4f", "Share of test series classified correctly."),
    "balanced_accuracy": ("Balanced accuracy", ".4f", "Mean recall over classes."),
    "macro_f1": ("Macro-F1", ".4f", "Unweighted mean F1 over classes."),
    "nrmse": ("NRMSE", ".4f", "RMSE divided by the training standard deviation. Lower is better."),
    "smape": ("sMAPE", ".2f", "Symmetric percentage error, 0 to 200. Lower is better."),
    "mase": ("MASE", ".4f", "Error relative to the seasonal naive forecast. Below 1 beats it."),
    "vpt_lyapunov": ("VPT (Lyapunov times)", ".3f", "Time until the error passes 0.4. Capped at the forecast horizon."),
}


def _layout(fig: Any, *, height: int, x_title: str, y_title: str, legend: bool = False) -> Any:
    fig.update_layout(
        height=height, margin={"l": 8, "r": 8, "t": 36, "b": 8}, showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    fig.update_xaxes(title_text=x_title, automargin=True)
    fig.update_yaxes(title_text=y_title, automargin=True)
    return fig


def confusion_table(targets: Any, predictions: Any) -> tuple[list[str], np.ndarray]:
    """Return class names (union of true and predicted) and the count matrix, true classes in rows."""
    from sklearn.metrics import confusion_matrix

    y_true, y_pred = np.asarray(targets).reshape(-1), np.asarray(predictions).reshape(-1)
    labels = np.unique(np.concatenate([y_true, y_pred]))
    return [str(v) for v in labels], confusion_matrix(y_true, y_pred, labels=labels)


def confusion_figure(labels: Sequence[str], counts: np.ndarray, dark: bool = False) -> Any:
    """Heatmap of counts, coloured by the share of each true class."""
    import plotly.graph_objects as go

    share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    names = [f"{name}\u200b" for name in labels]  # Zero-width suffix keeps numeric labels categorical.
    fig = go.Figure(
        go.Heatmap(
            z=share, x=names, y=names, text=counts, zmin=0.0, zmax=1.0, xgap=2, ygap=2,
            colorscale=_PALETTES[dark]["ramp"], colorbar={"title": "Share of<br>true class", "tickformat": ".0%"},
            texttemplate="%{text}" if len(labels) <= _MAX_ANNOTATED_CLASSES else None,
            hovertemplate="True %{y}<br>Predicted %{x}<br>%{text} series (%{z:.1%})<extra></extra>",
        )
    )
    _layout(fig, height=min(640, 220 + 32 * len(labels)), x_title="Predicted class", y_title="True class")
    fig.update_xaxes(type="category", showgrid=False)
    fig.update_yaxes(type="category", showgrid=False, autorange="reversed")
    return fig


def earliness_table(earliness: Any, n_bins: int = 20) -> list[dict[str, float]]:
    """Histogram of the share of each series read before the model committed."""
    counts, edges = np.histogram(np.asarray(earliness, dtype=np.float64), bins=n_bins, range=(0.0, 1.0))
    return [
        {"From": float(lo), "To": float(hi), "Series": int(c)}
        for lo, hi, c in zip(edges[:-1], edges[1:], counts, strict=True)
    ]


def earliness_figure(earliness: Any, dark: bool = False) -> Any:
    """Early-exit histogram with the mean marked."""
    import plotly.graph_objects as go

    rows, pal = earliness_table(earliness), _PALETTES[dark]
    mean = float(np.mean(np.asarray(earliness, dtype=np.float64)))
    fig = go.Figure(
        go.Bar(
            x=[0.5 * (r["From"] + r["To"]) for r in rows], y=[r["Series"] for r in rows],
            customdata=[[r["From"], r["To"]] for r in rows], marker={"color": pal["blue"], "cornerradius": 4},
            hovertemplate="%{customdata[0]:.0%} to %{customdata[1]:.0%} read<br>%{y} series<extra></extra>",
        )
    )
    fig.add_vline(
        x=mean, line={"color": pal["ink"], "width": 1.5, "dash": "6px,4px"},
        annotation={"text": f"Mean {mean:.1%}", "yanchor": "bottom", "yref": "paper", "y": 1.0},
    )
    _layout(fig, height=300, x_title="Fraction of the series read before stopping", y_title="Test series")
    fig.update_layout(bargap=0.08)
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    return fig


def s5_control_rows(router_accuracy: float | None, controls: dict[str, float]) -> list[dict[str, Any]]:
    """Learned router next to its routing controls; a control that was not run (NaN) has no accuracy."""
    rows = [] if router_accuracy is None else [{"Routing": "Learned router (this model)", "Accuracy": router_accuracy}]
    return rows + [{"Routing": S5_CONTROL_LABELS.get(k, k), "Accuracy": _finite_or_none(v)} for k, v in controls.items()]


def _finite_or_none(value: Any) -> float | None:
    """Accuracy cell: a control that was not run is NaN in memory and null in a reloaded checkpoint."""
    return float(value) if value is not None and np.isfinite(value) else None


def region_weight_rows(names: Sequence[str], weights: Sequence[float]) -> list[dict[str, Any]]:
    """Share of every regional expert (mixture weight, or how often the router chose it), largest first."""
    rows = [{"Region": str(n), "Weight": float(w)} for n, w in zip(names, weights, strict=True)]
    return sorted(rows, key=lambda row: -row["Weight"])


def region_weight_figure(rows: Sequence[dict[str, Any]], dark: bool = False, x_title: str = "Mixture weight") -> Any:
    """Horizontal bars of each region's share: forecasting mixture weights or classification routing usage."""
    import plotly.graph_objects as go

    fig = go.Figure(
        go.Bar(
            x=[r["Weight"] for r in rows], y=[r["Region"] for r in rows], orientation="h",
            marker={"color": _PALETTES[dark]["blue"], "cornerradius": 4},
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    _layout(fig, height=110 + 28 * len(rows), x_title=x_title, y_title="")
    fig.update_layout(bargap=0.35)
    fig.update_xaxes(tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(autorange="reversed", type="category")
    return fig


def trajectory_rows(target: np.ndarray, forecast: np.ndarray) -> list[dict[str, float]]:
    """Per-step table twin of a trajectory plot (1D arrays)."""
    return [
        {"Step": i + 1, "Ground truth": float(t), "Forecast": float(p), "Error": float(p - t)}
        for i, (t, p) in enumerate(zip(target, forecast, strict=True))
    ]


def trajectory_figure(
    target: np.ndarray, forecast: np.ndarray, context: np.ndarray | None = None, dark: bool = False
) -> Any:
    """Ground truth vs forecast for one channel; step 0 is the last training observation."""
    import plotly.graph_objects as go

    pal, steps = _PALETTES[dark], np.arange(1, len(target) + 1)
    fig = go.Figure()

    def _line(x: np.ndarray, y: np.ndarray, name: str, color: str) -> None:
        fig.add_trace(
            go.Scatter(x=x, y=y, name=name, mode="lines+markers" if len(x) == 1 else "lines",
                       line={"color": color, "width": 2}, marker={"size": 8},
                       hovertemplate="%{y:.4g}")
        )

    if context is not None and len(context):
        _line(np.arange(1 - len(context), 1), context, "Training series (tail)", pal["muted"])
        fig.add_vline(x=0, line={"color": pal["ink"], "width": 1})
    _line(steps, target, "Ground truth", pal["blue"])
    _line(steps, forecast, "Forecast", pal["orange"])
    _layout(fig, height=380, x_title="Steps after the end of training", y_title="Value", legend=True)
    fig.update_layout(hovermode="x unified")
    return fig


def _lengths(X: Any) -> tuple[int, int]:
    lengths = [np.shape(item)[-1] for item in X]
    return min(lengths), max(lengths)


def channel_count(bundle: LoadedDatasetBundle) -> int:
    """Number of channels D in the loaded data."""
    if bundle.task_type == "forecasting":
        return int(np.atleast_2d(bundle.y_train).shape[0])
    return int(np.atleast_2d(bundle.X_train[0]).shape[0])


def _crc(values: Any) -> int:
    arr = np.asarray(values)
    return zlib.crc32((arr.astype(str) if arr.dtype == object else arr).tobytes())


def bundle_fingerprint(bundle: LoadedDatasetBundle) -> tuple[Any, ...]:
    """Cheap identity of the loaded data, so regenerated data under the same name is noticed."""
    parts: list[Any] = [bundle.name, bundle.task_type, np.shape(bundle.y_train), np.shape(bundle.y_test)]
    parts += [_crc(bundle.y_train), _crc(bundle.y_test)]
    if bundle.task_type == "classification":
        parts += [_crc(bundle.X_train[0]), _crc(bundle.X_train[-1]), _crc(bundle.X_test[0])]
    return tuple(parts)


def dataset_summary(bundle: LoadedDatasetBundle, params: dict[str, Any]) -> list[tuple[str, str]]:
    """Header cards for the active dataset."""
    d = channel_count(bundle)
    if bundle.task_type == "forecasting":
        t_train, t_test = np.atleast_2d(bundle.y_train).shape[1], np.atleast_2d(bundle.y_test).shape[1]
        asked = int(params.get("horizon", 24))
        horizon = str(asked) if asked <= t_test else f"{t_test} (of {asked})"
        return [("Dataset", bundle.name), ("Train steps", f"{t_train:,}"), ("Test steps", f"{t_test:,}"),
                ("Horizon H", horizon), ("Channels D", str(d))]
    lo, hi = _lengths(bundle.X_train)
    return [("Dataset", bundle.name), ("Train series", f"{len(bundle.X_train):,}"),
            ("Test series", f"{len(bundle.X_test):,}"), ("Classes", str(len(np.unique(bundle.y_train)))),
            ("Channels D", str(d)), ("Length T", str(lo) if lo == hi else f"{lo} to {hi}")]


def dual_cards(res: Any) -> tuple[tuple[str, str, str | None], ...]:
    """Headline cards (label, value, help) of a DualBackendComparisonResult."""
    ratio = res.tensorflow_wall_time_s / max(res.pytorch_wall_time_s, 1e-9)
    diff_of = "class probabilities" if res.task_type == "classification" else "forecast values"
    return (("Max abs difference", f"{res.prediction_max_abs_diff:.2e}", f"Largest gap between {diff_of}."),
            ("Agreement", f"{res.agreement_rate:.2%}", "Equal labels, or forecasts equal within 1e-4."),
            ("PyTorch wall time (s)", f"{res.pytorch_wall_time_s:.2f}", None),
            ("TensorFlow wall time (s)", f"{res.tensorflow_wall_time_s:.2f}", "Includes TensorFlow start-up."),
            ("Time ratio (TF / PyTorch)", f"{ratio:.2f}x", "Above 1 means PyTorch was faster."))


def dual_rows(first: dict[str, float], second: dict[str, float]) -> list[dict[str, Any]]:
    """PyTorch and TensorFlow metrics side by side."""
    return [
        {"Metric": METRIC_SPECS.get(k, (k,))[0], "PyTorch": v, "TensorFlow": second[k], "Difference": second[k] - v}
        for k, v in first.items()
    ]


def _numbers(payload: dict[str, Any], *skip: str) -> str:
    return ", ".join(f"{k} {v:.4g}" for k, v in payload.items() if k not in skip and isinstance(v, (int, float)))


_EVENT_LINES: dict[str, Callable[[dict[str, Any]], str]] = {
    "fit_start": lambda p: f"Training started on {p['device']} with {p['n_neurons']:,} neurons",
    "fallback": lambda p: f"Hardware fallback: {p['reason']} (batch size {p['batch_size']})",
    "step_end": lambda p: f"Plasticity step {p['step']:,}: {_numbers(p, 'step')}",
    "rollout_end": lambda p: f"RL update {p['rollout']:,}: {_numbers(p, 'rollout')}",
    "fit_end": lambda p: "Training finished, scoring the test split",
}
_REPEATED = frozenset({"step_end", "rollout_end"})


@dataclass
class ProgressLog:
    """Turns training events into a log. Totals are unknown (early stopping), so no percentage is given."""

    publish: Callable[[str], None]
    min_interval_s: float = 0.25
    entries: list[tuple[str, str]] = field(default_factory=list)
    _last_publish: float = float("-inf")

    def handle(self, name: str, payload: dict[str, Any]) -> None:
        """Observer callback: consecutive steps share one line; publishing them is rate limited."""
        repeated = name in _REPEATED
        if repeated and self.entries and self.entries[-1][0] == name:
            self.entries.pop()
        self.entries.append((name, _EVENT_LINES[name](payload)))
        now = time.monotonic()
        if not repeated or now - self._last_publish >= self.min_interval_s:
            self._last_publish = now
            self.publish("\n".join(self.lines()))

    def lines(self) -> tuple[str, ...]:
        """Current log text, one entry per line."""
        return tuple(line for _, line in self.entries)
