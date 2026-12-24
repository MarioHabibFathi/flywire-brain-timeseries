"""Pure summaries and Plotly figure builders for the data and connectome explorer tabs (no Streamlit)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from biocrrl.core.contracts import ExtractedCircuit

MAX_POINTS = 1000
NOT_AVAILABLE = "not available"
_SERIES = {False: ("#257de0", "#f47230", "#00b894"), True: ("#338ced", "#e76624", "#00a888")}
_RED = {False: "#ec4647", True: "#eb6263"}
_INK = {False: "#666666", True: "#9c9c9c"}
_GRID = {False: "#e7e7e7", True: "#303030"}
_BLUES = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")


# --- time series -----------------------------------------------------------------------------
def decimate_indices(y: np.ndarray, max_points: int = MAX_POINTS) -> np.ndarray:
    """Indices keeping the minimum and maximum of each time bucket, so spikes survive downsampling."""
    n = int(y.size)
    if n <= max_points:
        return np.arange(n)
    width = int(np.ceil(n / max(1, max_points // 2)))
    n_buckets = int(np.ceil(n / width))
    padded = np.full(n_buckets * width, np.nan)
    padded[:n] = y
    blocks = padded.reshape(n_buckets, width)
    missing = ~np.isfinite(blocks)
    start = np.arange(n_buckets) * width
    low = start + np.where(missing, np.inf, blocks).argmin(axis=1)
    high = start + np.where(missing, -np.inf, blocks).argmax(axis=1)
    return np.unique(np.concatenate([[0, n - 1], low, high]).clip(0, n - 1))


def class_balance(y_train: np.ndarray, y_test: np.ndarray) -> list[dict[str, Any]]:
    """Per-class sample counts for both splits, covering classes present in either one."""
    train, test = np.asarray(y_train), np.asarray(y_test)
    return [
        {"class": str(c), "train": int(np.sum(train == c)), "test": int(np.sum(test == c))}
        for c in dict.fromkeys([*np.unique(train).tolist(), *np.unique(test).tolist()])
    ]


def collection_summary(split: str, items: list[np.ndarray]) -> dict[str, Any]:
    """Sample count, length range, and missing share of one classification split."""
    lengths = np.array([a.shape[1] for a in items])
    total = sum(a.size for a in items)
    missing = sum(int(a.size - np.isfinite(a).sum()) for a in items)
    return {
        "split": split, "samples": len(items), "channels": int(items[0].shape[0]),
        "min length": int(lengths.min()), "median length": float(np.median(lengths)),
        "max length": int(lengths.max()), "% missing": 100.0 * missing / max(1, total),
    }


def series_stats(split: str, y: np.ndarray) -> list[dict[str, Any]]:
    """Per-channel mean, std, min, max, and missing share of a (D, T) series."""
    rows = []
    reducers = {"mean": np.mean, "std": np.std, "min": np.min, "max": np.max}
    for d, row in enumerate(np.atleast_2d(np.asarray(y, dtype=np.float64))):
        ok = row[np.isfinite(row)]
        stats = {k: float(f(ok)) if ok.size else None for k, f in reducers.items()}
        rows.append({"split": split, "channel": d, "steps": row.size, **stats,
                     "% missing": 100.0 * (row.size - ok.size) / max(1, row.size)})
    return rows


def _style(fig: Any, dark: bool, height: int, **layout: Any) -> Any:
    """Apply the shared chart chrome: transparent surface, muted ink, hairline grid."""
    fig.update_layout(
        template="none", height=height, margin={"l": 64, "r": 16, "t": 48, "b": 48},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": 'system-ui, "Segoe UI", sans-serif', "size": 12, "color": _INK[dark]},
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.02, "yanchor": "bottom"},
        **layout,
    )
    axis = {"gridcolor": _GRID[dark], "linecolor": _GRID[dark], "zeroline": False, "automargin": True}
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def class_waveform_figure(items: list[np.ndarray], y: np.ndarray, classes: list[Any], channel: int,
                          per_class: int = 3, dark: bool = False) -> Any:
    """One panel per class with its first few samples overlaid, on shared axes."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    labels = np.asarray(y)
    cols = min(3, max(1, len(classes)))
    rows = int(np.ceil(len(classes) / cols))
    fig = make_subplots(rows=rows, cols=cols, shared_xaxes="all", shared_yaxes="all",
                        subplot_titles=[f"Class {c}" for c in classes],
                        vertical_spacing=0.16 / rows, horizontal_spacing=0.03)
    for p, cls in enumerate(classes):
        for k, i in enumerate(np.flatnonzero(labels == cls)[:per_class]):
            row = np.asarray(items[i][channel], dtype=np.float64)
            t = decimate_indices(row)
            fig.add_trace(
                go.Scatter(x=t, y=row[t], mode="lines", name=f"Trace {k + 1}", legendgroup=str(k),
                           showlegend=p == 0, line={"width": 2, "color": _SERIES[dark][k]},
                           hovertemplate=f"sample {i}<br>step %{{x}}<br>%{{y:.4g}}<extra></extra>"),
                row=p // cols + 1, col=p % cols + 1,
            )
    fig = _style(fig, dark, 60 + 230 * rows)
    fig.update_xaxes(title_text="Time step", row=rows)
    return fig.update_layout(legend={"y": 1 + 34 / (230 * rows)}, margin={"t": 68})


def class_balance_figure(balance: list[dict[str, Any]], dark: bool = False) -> Any:
    """Grouped train/test sample counts per class."""
    import plotly.graph_objects as go

    fig = go.Figure([
        go.Bar(x=[r["class"] for r in balance], y=[r[split] for r in balance], name=split.capitalize(),
               marker_color=_SERIES[dark][k], hovertemplate="class %{x}<br>%{y} samples<extra>" + split + "</extra>")
        for k, split in enumerate(("train", "test"))
    ])
    fig = _style(fig, dark, 300, barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_xaxes(type="category", title_text="Class", showgrid=False)
    fig.update_yaxes(title_text="Samples")
    return fig


def forecast_split_figure(y_train: np.ndarray, y_test: np.ndarray, channels: list[int], dark: bool = False) -> Any:
    """One stacked panel per channel: the training series followed by the test series."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    n, n_train = len(channels), y_train.shape[1]
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.12 / n,
                        subplot_titles=[f"Channel {c}" for c in channels] if n > 1 else None)
    for r, c in enumerate(channels, start=1):
        for k, (name, y, offset) in enumerate((("Train", y_train, 0), ("Test", y_test, n_train))):
            t = decimate_indices(y[c])
            fig.add_trace(
                go.Scatter(x=t + offset, y=y[c][t], mode="lines", name=name, legendgroup=name, showlegend=r == 1,
                           line={"width": 2, "color": _SERIES[dark][k]},
                           hovertemplate="step %{x}<br>%{y:.4g}<extra>" + name + "</extra>"),
                row=r, col=1,
            )
    fig = _style(fig, dark, 130 + 170 * n)
    fig.add_vline(x=n_train - 0.5, line={"width": 1, "color": _INK[dark]})
    fig.update_xaxes(title_text="Time step", row=n)
    return fig


def phase_portrait_figure(y: np.ndarray, dark: bool = False, max_points: int = 4000) -> Any:
    """3D trajectory of a three-channel series, thinned with one stride common to all channels."""
    import plotly.graph_objects as go

    pts = np.asarray(y)[:, :: max(1, int(np.ceil(y.shape[1] / max_points)))]
    fig = go.Figure(go.Scatter3d(x=pts[0], y=pts[1], z=pts[2], mode="lines",
                                 line={"width": 2, "color": _SERIES[dark][0]},
                                 hovertemplate="%{x:.3g}, %{y:.3g}, %{z:.3g}<extra></extra>"))
    axis = {"gridcolor": _GRID[dark], "showbackground": False, "zeroline": False}
    scene = {f"{a}axis": {**axis, "title": {"text": f"Channel {i}"}} for i, a in enumerate("xyz")}
    return _style(fig, dark, 460, scene={**scene, "camera": {"eye": {"x": 1.7, "y": 1.7, "z": 1.1}}})


# --- circuit ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class CircuitAnalysis:
    """Fixed-size summaries of a circuit; safe to keep in session state at any circuit size."""

    n_excitatory: int
    n_inhibitory: int
    grid_counts: np.ndarray  # rows = postsynaptic bin, columns = presynaptic bin
    grid_cell_size: np.ndarray
    degree_edges: np.ndarray
    in_degree_hist: np.ndarray
    out_degree_hist: np.ndarray
    zero_degree: tuple[int, int]  # neurons with no (incoming, outgoing) connection
    max_degree: tuple[int, int]
    weight_edges: np.ndarray
    weight_hist: np.ndarray


def degrees(crow: np.ndarray, col: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(in, out) degree. The extractor builds W[post, pre], so row counts are in-degree."""
    return np.diff(crow), np.bincount(col, minlength=n)


def bin_adjacency(
    crow: np.ndarray, col: np.ndarray, rank: np.ndarray, grid: int = 128
) -> tuple[np.ndarray, np.ndarray]:
    """Count connections in a grid of at most `grid` x `grid` cells; also return each cell's capacity."""
    n = rank.size
    g = max(1, min(grid, n))
    cell = (rank.astype(np.int64) * g // max(1, n)).astype(np.int32)
    flat = np.repeat(cell, np.diff(crow)) * g + cell[col]
    size = np.bincount(cell, minlength=g).astype(np.float64)
    return np.bincount(flat, minlength=g * g).reshape(g, g), np.outer(size, size)


def analyse_circuit(circuit: ExtractedCircuit, grid: int = 128) -> CircuitAnalysis:
    """Reduce a circuit to its adjacency grid, degree histograms, and signed-weight histogram."""
    w = circuit.w_init_csr_cpu
    crow, col, val = (t.detach().cpu().numpy() for t in (w.crow_indices(), w.col_indices(), w.values()))
    n = int(circuit.n_neurons)
    rank = np.empty(n, dtype=np.int64)
    rank[np.argsort(circuit.primary_neuropils, kind="stable")] = np.arange(n)
    counts, capacity = bin_adjacency(crow, col, rank, grid)
    k_in, k_out = degrees(crow, col, n)
    k_max = int(max(k_in.max(initial=0), k_out.max(initial=0), 1))
    d_edges = np.unique(np.round(np.geomspace(1, k_max + 1, 36)).astype(np.int64))
    bound = float(np.abs(val).max(initial=0.0)) or 1.0
    w_hist, w_edges = np.histogram(val, bins=100, range=(-bound, bound))
    return CircuitAnalysis(
        n_excitatory=int((val > 0).sum()), n_inhibitory=int((val < 0).sum()),
        grid_counts=counts, grid_cell_size=capacity, degree_edges=d_edges,
        in_degree_hist=np.histogram(k_in, d_edges)[0], out_degree_hist=np.histogram(k_out, d_edges)[0],
        zero_degree=(int((k_in == 0).sum()), int((k_out == 0).sum())),
        max_degree=(int(k_in.max(initial=0)), int(k_out.max(initial=0))),
        weight_edges=w_edges, weight_hist=w_hist,
    )


def circuit_cards(
    circuit: ExtractedCircuit, a: CircuitAnalysis, pool: tuple[str, int] | None
) -> list[tuple[str, str, str]]:
    """(label, value, help) for each metric card; a card without a source reads 'not available'."""
    n, e = circuit.n_neurons, circuit.n_edges
    ratio = f"{a.n_excitatory / a.n_inhibitory:.2f} : 1" if a.n_inhibitory else NOT_AVAILABLE
    cyclic = circuit.spectral_radius_raw >= 1e-8  # same cut-off as scale_connectome_weights
    return [
        ("Neurons (N)", f"{n:,}", "Neurons kept after synapse-count pruning."),
        ("Connections (|E|)", f"{e:,}", "Directed neuron pairs; the synapses of one pair are merged into one weight."),
        ("Density", f"{100 * e / (n * (n - 1)):.4g}%" if n > 1 else NOT_AVAILABLE, "|E| / (N(N-1)), no self-loops."),
        ("Raw spectral radius", f"{circuit.spectral_radius_raw:.4g}", "Before scaling."),
        ("Scaled spectral radius", f"{circuit.spectral_radius_scaled:.4g}" if cyclic else NOT_AVAILABLE,
         "The scaling target, not a new measurement. With a zero raw radius the largest singular value is used."),
        ("Dale E : I ratio", ratio, f"{a.n_excitatory:,} excitatory and {a.n_inhibitory:,} inhibitory connections."),
        ("Plastic KC->MBON edges", f"{int(circuit.kc_mbon_map.csr_val_idx.numel()):,}",
         "Always 0 for null models that do not keep neuron identity."),
        ("ESP delta", f"{circuit.esp_delta:.3g} ({'passed' if circuit.esp_passed else 'failed'})",
         "Passes below 0.001. Measured when the circuit was first cached, possibly with a different alpha."),
        ("Sensory pool (tier)", f"{pool[0]} ({pool[1]})" if pool else NOT_AVAILABLE,
         "Tier 0: requested pool, 1: other sensory pool, 2: relay neuropils, 3: every neuron. Needs a dataset."),
    ]


def adjacency_figure(a: CircuitAnalysis, dark: bool = False) -> Any:
    """Log-coloured connection density per grid cell; empty cells stay blank."""
    import plotly.graph_objects as go

    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(a.grid_counts > 0, np.log10(100.0 * a.grid_counts / a.grid_cell_size), np.nan)
    ticks = np.arange(np.floor(np.nanmin(z)), np.ceil(np.nanmax(z)) + 1) if np.isfinite(z).any() else np.array([])
    fig = go.Figure(go.Heatmap(
        z=z, customdata=a.grid_counts, colorscale=list(_BLUES[::-1] if dark else _BLUES),
        colorbar={"title": {"text": "Density"}, "tickvals": ticks, "ticktext": [f"{10.0 ** v:g}%" for v in ticks],
                  "thickness": 12},
        hovertemplate="post bin %{y}, pre bin %{x}<br>%{customdata} connections<extra></extra>",
    ))
    fig = _style(fig, dark, 460)
    fig.update_xaxes(title_text="Presynaptic neuron bin", showgrid=False)
    fig.update_yaxes(title_text="Postsynaptic neuron bin", autorange="reversed", showgrid=False)
    return fig


def degree_figure(a: CircuitAnalysis, dark: bool = False) -> Any:
    """In- and out-degree distributions on log-log axes, normalised by bin width."""
    import plotly.graph_objects as go

    lo, hi = a.degree_edges[:-1], a.degree_edges[1:]
    fig = go.Figure()
    for k, (name, hist) in enumerate((("In-degree", a.in_degree_hist), ("Out-degree", a.out_degree_hist))):
        keep = hist > 0
        fig.add_trace(go.Scatter(
            x=np.sqrt(lo * np.maximum(lo, hi - 1.0))[keep], y=(hist / (hi - lo))[keep], mode="lines+markers", name=name,
            line={"width": 2, "color": _SERIES[dark][k]}, marker={"size": 8},
            customdata=np.column_stack([lo, hi - 1, hist])[keep],
            hovertemplate="degree %{customdata[0]}-%{customdata[1]}<br>%{customdata[2]} neurons<extra></extra>",
        ))
    fig = _style(fig, dark, 360)
    fig.update_xaxes(type="log", title_text="Degree (connections per neuron)", dtick=1)
    fig.update_yaxes(type="log", title_text="Neurons per unit of degree", dtick=1)
    return fig


def weight_figure(a: CircuitAnalysis, dark: bool = False) -> Any:
    """Signed weight histogram, inhibitory below zero and excitatory above, with a log count axis."""
    import plotly.graph_objects as go

    mid = 0.5 * (a.weight_edges[:-1] + a.weight_edges[1:])
    sides = (("Inhibitory (< 0)", mid < 0, _RED[dark]), ("Excitatory (> 0)", mid > 0, _SERIES[dark][0]))
    fig = go.Figure([
        go.Bar(x=mid[side], y=a.weight_hist[side], name=name, marker_color=color,
               hovertemplate="weight %{x:.3g}<br>%{y} connections<extra>" + name + "</extra>")
        for name, side, color in sides
    ])
    fig = _style(fig, dark, 360, bargap=0.15, barmode="overlay")
    fig.update_xaxes(title_text="Scaled synaptic weight")
    fig.update_yaxes(type="log", title_text="Connections (log scale)", dtick=1)
    return fig


def propagation_figure(rows: list[dict[str, Any]], dark: bool = False) -> Any:
    """Arrival step and SNR per neuropil in two panels sharing the neuropil axis."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("Arrival step", "SNR (dB)"))
    for col, key in enumerate(("arrival step", "SNR (dB)"), start=1):
        shown = [r for r in rows if r[key] is not None]
        fig.add_trace(go.Scatter(
            x=[r[key] for r in shown], y=[r["neuropil"] for r in shown], mode="markers", showlegend=False,
            marker={"size": 8, "color": _SERIES[dark][0]}, hovertemplate="%{y}<br>" + key + ": %{x:.4g}<extra></extra>",
        ), row=1, col=col)
    fig = _style(fig, dark, 110 + 17 * len(rows))
    fig.update_yaxes(categoryorder="array", categoryarray=[r["neuropil"] for r in rows][::-1], dtick=1,
                     range=[-0.7, len(rows) - 0.3])
    return fig
