"""Leaderboard sections of the experiment tab: published SOTA and classic baselines (v14.5 S2/S3)."""

from __future__ import annotations

from typing import Any

from biocrrl.experiments import leaderboard as lb

_ACCURACY = "%.4f"
_FORECAST_COLUMNS = {"nrmse": "NRMSE", "smape": "sMAPE", "mase": "MASE", "vpt_lyapunov": "VPT (Lyapunov times)"}


def _table(st: Any, rows: list[dict[str, Any]], key: str, score_label: str, fmt: str) -> None:
    st.dataframe(rows, hide_index=True, width="stretch", key=key, column_config={
        "Score": st.column_config.NumberColumn(score_label, format=fmt),
        "Rank": st.column_config.NumberColumn(format="%d"),
        "This model minus method": st.column_config.NumberColumn(format="%+.4f"),
    })


def _standing_cards(st: Any, score: float, ref: lb.BenchmarkReference) -> None:
    place = lb.standing(score, ref.published, ref.metric)
    if place is None:
        return
    rank, first, cutoff = st.columns(3)
    rank.metric("Rank among published", f"#{place.rank} of {place.n_published + 1}",
                help="Standard competition ranking: 1 + the number of published methods that scored better.")
    first.metric("Gap to #1 published", f"{place.gap_to_first:+.4f}")
    cutoff.metric(f"Gap to top-{min(lb.TOP_N, place.n_published)} cutoff", f"{place.gap_to_cutoff:+.4f}")


def render_classification(st: Any, view: Any, key: str) -> None:
    ref, score = view.reference, float(view.scored["metrics"]["accuracy"])
    _standing_cards(st, score, ref)
    show_classic = bool(view.baselines) and st.checkbox(
        "Show classic 1-NN ED / DTW baselines", value=True, key=f"{key}_classic")
    pinned = lb.classic_classification(ref, view.baselines) if show_classic else {}
    _table(st, lb.leaderboard_rows(score, ref, pinned=pinned), f"{key}_top", "Accuracy", _ACCURACY)
    if ref.published:
        with st.expander(f"Show all {len(ref.published)} published models & full ranking"):
            _table(st, lb.leaderboard_rows(score, ref, top_n=None), f"{key}_all", "Accuracy", _ACCURACY)
    st.caption("Published accuracies are for the official train/test split (resample 0): aeon reference results "
               "and the UCR archive's own 1-NN baselines.")
    if ref.note:
        st.warning(ref.note)


def render_forecasting(st: Any, view: Any, key: str) -> None:
    ref, metrics = view.reference, view.scored["metrics"]
    if ref.classic and st.checkbox("Show classic forecasting baselines (Naive, Seasonal Naive, Drift, Mean, SES)",
                                   value=True, key=f"{key}_classic"):
        rows = lb.classic_forecast_rows(metrics, ref)
        st.dataframe(rows, hide_index=True, width="stretch", key=f"{key}_classic_table", column_config={
            **{k: st.column_config.NumberColumn(v, format="%.4f") for k, v in _FORECAST_COLUMNS.items()},
            "This model minus method": st.column_config.NumberColumn(
                f"This model minus method ({_FORECAST_COLUMNS[ref.metric]})", format="%+.4f")})
        st.caption(f"Same series, horizon and observed steps as this model; sorted by {_FORECAST_COLUMNS[ref.metric]} "
                   f"({'higher' if lb.HIGHER_IS_BETTER[ref.metric] else 'lower'} is better).")
    if ref.published and "mase" in metrics:
        st.markdown("**Published Monash results (mean MASE)**")
        _standing_cards(st, float(metrics["mase"]), ref)
        _table(st, lb.leaderboard_rows(float(metrics["mase"]), ref), f"{key}_top", "MASE", "%.3f")
        with st.expander("Show all published Monash models"):
            _table(st, lb.leaderboard_rows(float(metrics["mase"]), ref, top_n=None), f"{key}_all", "MASE", "%.3f")
        st.caption("Published Monash scores are archive-wide aggregates across all series in the dataset "
                   "(Godahewa et al., NeurIPS 2021, and later additions on forecastingdata.org); this model's MASE "
                   "is for the active series only. The classic baselines above are scored on the exact active series.")
