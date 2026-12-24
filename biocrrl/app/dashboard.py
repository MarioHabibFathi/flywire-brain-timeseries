"""Top-level workbench shell: sidebar, five tabs, and the experiment-tracking tab."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from biocrrl.app.contracts import LoadedDatasetBundle, SidebarSelection
from biocrrl.app.dataset_panel import render_dataset_panel
from biocrrl.app.sidebar_config import render_core_selectors, render_sidebar_config
from biocrrl.app.tab_ablation import render_ablation_tab
from biocrrl.app.tab_experiment import render_experiment_tab
from biocrrl.app.tab_explorer import render_connectome_tab, render_data_tab
from biocrrl.core.config import BioCRRLConfig

_LEADERBOARD_LIMIT = 200
_LEADERBOARD_PARAMS = ("alpha", "gamma_in", "rho_target", "lambda0", "seed")
_SQLITE_PREFIX = "sqlite:///"

TabRenderer = Callable[[Any, LoadedDatasetBundle | None, SidebarSelection], None]


def get_tracking_launch_commands(cfg: BioCRRLConfig | None = None) -> dict[str, str]:
    """Return the TensorBoard and MLflow CLI / .bat launch commands."""
    t_cfg = (cfg or BioCRRLConfig()).tracking_config
    return {
        "tensorboard_cli": f'tensorboard --logdir "{t_cfg.tensorboard_dir}" --port 6006',
        "mlflow_cli": (
            f'mlflow ui --backend-store-uri "{t_cfg.mlflow_tracking_uri}" '
            f'--default-artifact-root "{t_cfg.mlflow_artifact_location}" --port 5000'
        ),
        "tensorboard_bat": "run_tensorboard.bat",
        "mlflow_bat": "run_mlflow.bat",
        "tensorboard_url": "http://localhost:6006",
        "mlflow_url": "http://localhost:5000",
    }


def list_tensorboard_runs(tb_dir: str) -> list[dict[str, Any]]:
    """List TensorBoard run folders, newest first."""
    root = Path(tb_dir)
    if not root.is_dir():
        return []
    stamped = sorted(((p.stat().st_mtime, p.name) for p in root.iterdir() if p.is_dir()), reverse=True)
    return [{"Run folder": name, "Last modified": datetime.fromtimestamp(ts)} for ts, name in stamped]


def _key_values(conn: sqlite3.Connection, table: str, run_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Read one MLflow key/value table (latest_metrics, params, tags) grouped by run."""
    marks = ",".join("?" * len(run_ids))
    grouped: dict[str, dict[str, Any]] = {run_id: {} for run_id in run_ids}
    query = f"SELECT run_uuid, key, value FROM {table} WHERE run_uuid IN ({marks})"
    for run_id, key, value in conn.execute(query, run_ids):
        grouped[run_id][key] = value
    return grouped


def query_mlflow_leaderboard(tracking_uri: str, limit: int = _LEADERBOARD_LIMIT) -> list[dict[str, Any]]:
    """Join active MLflow runs with their metrics, params, and tags, newest first (read-only)."""
    if not tracking_uri.startswith(_SQLITE_PREFIX):
        raise ValueError(f"Only SQLite MLflow stores can be listed here, got {tracking_uri!r}.")
    db_path = Path(tracking_uri[len(_SQLITE_PREFIX) :])
    if not db_path.is_file():
        return []
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        runs = conn.execute(
            "SELECT run_uuid, name, status, start_time, end_time FROM runs "
            "WHERE lifecycle_stage = 'active' ORDER BY start_time DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        ids = [row[0] for row in runs]
        metrics, params, tags = (
            _key_values(conn, table, ids) if ids else {} for table in ("latest_metrics", "params", "tags")
        )
    return [
        {
            "Run": name,
            "Backend": tags[run_id].get("backend"),
            "Strategy": tags[run_id].get("strategy"),
            "Selection": tags[run_id].get("selection"),
            "Status": status,
            "Started": datetime.fromtimestamp(start / 1000.0) if start else None,
            "Duration (s)": (end - start) / 1000.0 if start and end else None,
            **{key: params[run_id].get(key) for key in _LEADERBOARD_PARAMS},
            **metrics[run_id],
        }
        for run_id, name, status, start, end in runs
    ]


def render_tracking_tab(st: Any, cfg: BioCRRLConfig) -> None:
    """Show the MLflow run table, TensorBoard folders, and launch commands."""
    t_cfg, cmds = cfg.tracking_config, get_tracking_launch_commands(cfg)
    st.subheader("MLflow runs")
    try:
        rows = query_mlflow_leaderboard(t_cfg.mlflow_tracking_uri)
    except (ValueError, sqlite3.Error) as exc:
        st.error(f"Could not read the MLflow store: {exc}")
        rows = []
    if rows:
        st.caption(
            "Metrics are those logged during training (for example `train_accuracy`). "
            "Test scores are in the Run Experiment tab. Click a column header to sort."
        )
        st.dataframe(rows, width="stretch", hide_index=True, key="dashboard_mlflow_runs")
    else:
        st.info("No MLflow runs yet. Turn on MLflow in the sidebar and run an experiment.")

    st.subheader("TensorBoard runs")
    folders = list_tensorboard_runs(t_cfg.tensorboard_dir)
    if folders:
        st.dataframe(folders, width="stretch", hide_index=True, key="dashboard_tb_runs")
    else:
        st.info(f"No TensorBoard runs in {t_cfg.tensorboard_dir}.")

    st.subheader("Open the full viewers")
    for title, name in (("TensorBoard", "tensorboard"), ("MLflow", "mlflow")):
        url = cmds[f"{name}_url"]
        st.markdown(f"**{title}**: run `{cmds[f'{name}_bat']}` or the command below, then open [{url}]({url}).")
        st.code(cmds[f"{name}_cli"], language="powershell")


def _tracking_tab(st: Any, _bundle: LoadedDatasetBundle | None, selection: SidebarSelection) -> None:
    keys = ("experiment_name", "run_name", "tensorboard_dir", "mlflow_tracking_uri", "mlflow_artifact_location")
    chosen = {k: selection.estimator_params[k] for k in keys if k in selection.estimator_params}
    render_tracking_tab(st, BioCRRLConfig.from_flat_params(**chosen))


def _data_tab(st: Any, bundle: LoadedDatasetBundle | None, _selection: SidebarSelection) -> None:
    render_data_tab(st, bundle)


TABS: tuple[tuple[str, TabRenderer], ...] = (
    ("🚀 Run Experiment", render_experiment_tab),
    ("📊 Data Explorer", _data_tab),
    ("🧠 Connectome", render_connectome_tab),
    ("🔬 Ablation & Search", render_ablation_tab),
    ("📈 Tracking", _tracking_tab),
)


def render_dashboard() -> None:
    """Render the Bio-CR-RL workbench (imports streamlit lazily)."""
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import streamlit as st

    st.set_page_config(page_title="Bio-CR-RL Workbench", page_icon="🧠", layout="wide")
    st.title("Bio-CR-RL Workbench")
    st.caption("FlyWire connectome reservoirs and reinforcement learning for time series")
    with st.sidebar:
        core = render_core_selectors(st)
        bundle = render_dataset_panel(st, core.task_type)
        selection = render_sidebar_config(st, core, bundle)
    for container, (_, render) in zip(st.tabs([label for label, _ in TABS]), TABS, strict=True):
        with container:
            render(st, bundle, selection)


if __name__ == "__main__":
    render_dashboard()
