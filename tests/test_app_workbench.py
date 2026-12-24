"""Integrated workbench tests: full-page render, real run through the page, and tracking tab."""

from __future__ import annotations

import shutil
import sqlite3
import uuid
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from biocrrl.app import dashboard
from biocrrl.app.contracts import TMP_DIR
from biocrrl.core.config import BioCRRLConfig

_SCRIPT = str(Path(dashboard.__file__))


@pytest.fixture
def scratch() -> Path:
    folder = TMP_DIR / f"test_workbench_{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def _page() -> AppTest:
    at = AppTest.from_file(_SCRIPT, default_timeout=120).run()
    assert not at.exception, at.exception
    return at




def test_page_renders_all_tabs() -> None:
    at = _page()
    assert [tab.label for tab in at.tabs][: len(dashboard.TABS)] == [label for label, _ in dashboard.TABS]


def _set(at: AppTest, key: str, value: object) -> AppTest:
    at.selectbox(key=key).set_value(value).run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("task", ["classification", "forecasting"])
def test_run_button_trains_and_shows_scores(task: str) -> None:
    """Switch task and source on the assembled page, press Run, and read the scores back."""
    at = _page()
    _set(at, "sidebar_config_task_type", task)
    source = at.selectbox(key=f"dataset_panel_source_{task}")
    if task == "classification":
        _set(at, source.key, next(o for o in source.options if "Synthetic" in o))
    _set(at, "sidebar_config_device", "cpu")
    run = next(b for b in at.button if "Run" in b.label and b.key.startswith("sidebar_config"))
    assert not run.disabled
    run.click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    labels = " ".join(m.label for m in at.metric).lower()
    assert ("accuracy" if task == "classification" else "nrmse") in labels


def _mlflow_store(path: Path) -> str:
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE runs (run_uuid, name, status, start_time, end_time, lifecycle_stage);
            CREATE TABLE latest_metrics (run_uuid, key, value);
            CREATE TABLE params (run_uuid, key, value);
            CREATE TABLE tags (run_uuid, key, value);
            INSERT INTO runs VALUES ('a','old','FINISHED',1000,3000,'active');
            INSERT INTO runs VALUES ('b','new','RUNNING',5000,NULL,'active');
            INSERT INTO runs VALUES ('c','gone','FINISHED',9000,9500,'deleted');
            INSERT INTO latest_metrics VALUES ('a','train_accuracy',0.9);
            INSERT INTO params VALUES ('a','alpha','0.2');
            INSERT INTO tags VALUES ('a','strategy','static_ridge');
            """
        )
    conn.close()
    return f"sqlite:///{path.as_posix()}"


def test_leaderboard_joins_runs_newest_first(scratch: Path) -> None:
    rows = dashboard.query_mlflow_leaderboard(_mlflow_store(scratch / "m.db"))
    assert [r["Run"] for r in rows] == ["new", "old"]
    assert rows[1]["train_accuracy"] == 0.9 and rows[1]["alpha"] == "0.2"
    assert rows[1]["Strategy"] == "static_ridge" and rows[1]["Duration (s)"] == 2.0
    assert rows[0]["Duration (s)"] is None


def test_leaderboard_missing_empty_and_unsupported_stores(scratch: Path) -> None:
    missing = scratch / "none.db"
    assert dashboard.query_mlflow_leaderboard(f"sqlite:///{missing.as_posix()}") == []
    assert not missing.exists()
    with pytest.raises(ValueError, match="Only SQLite"):
        dashboard.query_mlflow_leaderboard("http://localhost:5000")
    (scratch / "bad.db").write_bytes(b"not a database" * 100)
    with pytest.raises(sqlite3.Error):
        dashboard.query_mlflow_leaderboard(f"sqlite:///{(scratch / 'bad.db').as_posix()}")


def test_real_store_paths_and_folders(scratch: Path) -> None:
    (scratch / "run_x").mkdir()
    assert [r["Run folder"] for r in dashboard.list_tensorboard_runs(str(scratch))] == ["run_x"]
    assert dashboard.list_tensorboard_runs(str(scratch / "none")) == []
    assert "--port 6006" in dashboard.get_tracking_launch_commands(BioCRRLConfig())["tensorboard_cli"]
