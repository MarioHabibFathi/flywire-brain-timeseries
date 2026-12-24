"""MLflow observer with strict lazy import and D:\\ SQLite tracking (v14.4 §5, §6.1)."""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit

_TMP_ROOT = Path("d:/Time sereis RL/.tmp")


def _ensure_uri_parent_dirs(tracking_uri: str, artifact_location: str) -> None:
    """Create parent directories on disk for sqlite:/// and file:/// URIs."""
    if tracking_uri.startswith("sqlite:///"):
        db_raw = tracking_uri[len("sqlite:///") :]
        if db_raw and db_raw != ":memory:":
            Path(db_raw).expanduser().parent.mkdir(parents=True, exist_ok=True)
    if artifact_location.startswith("file:///"):
        art_raw = artifact_location[len("file:///") :]
        if art_raw:
            Path(art_raw).expanduser().mkdir(parents=True, exist_ok=True)
    elif "://" not in artifact_location and artifact_location:
        Path(artifact_location).expanduser().mkdir(parents=True, exist_ok=True)


def _to_json_safe(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and Paths into JSON-serializable values."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _write_pareto_csv(path: Path, pareto_points: Any) -> bool:
    """Write pareto_points sequence of dicts or pairs to CSV when non-empty."""
    if not isinstance(pareto_points, (list, tuple)) or len(pareto_points) == 0:
        return False
    if isinstance(pareto_points[0], dict):
        fieldnames = list(pareto_points[0].keys())
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in pareto_points:
                writer.writerow(_to_json_safe(row))
        return True
    if isinstance(pareto_points[0], (list, tuple)) and len(pareto_points[0]) == 2:
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["earliness", "accuracy"])
            for row in pareto_points:
                writer.writerow([float(row[0]), float(row[1])])
        return True
    return False


class MLflowObserver:
    """TrainingObserver logging params, metrics, tags, and artifacts to MLflow."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg = cfg
        self.run_id: str | None = None
        self._client: Any = None

    def on_fit_start(self, circuit: ExtractedCircuit, plan: ExecutionPlan) -> None:
        """Lazily initialize MLflow SQLite experiment/run and log config parameters."""
        os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        import mlflow
        from mlflow.entities import Param
        from mlflow.tracking import MlflowClient

        t_cfg = self.cfg.tracking_config
        _ensure_uri_parent_dirs(t_cfg.mlflow_tracking_uri, t_cfg.mlflow_artifact_location)
        mlflow.set_tracking_uri(t_cfg.mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=t_cfg.mlflow_tracking_uri)

        exp = client.get_experiment_by_name(t_cfg.experiment_name)
        if exp is None:
            exp_id = client.create_experiment(
                t_cfg.experiment_name,
                artifact_location=t_cfg.mlflow_artifact_location,
            )
        else:
            exp_id = exp.experiment_id

        run_name = t_cfg.run_name or (
            f"{self.cfg.strategy.name}_{self.cfg.backend}_s{self.cfg.seed}"
        )
        tags = {
            "backend": self.cfg.backend,
            "strategy": self.cfg.strategy.name,
            "selection": circuit.selection_query,
            "config_sha256": self.cfg.sha256(),
            "manifest_hash": circuit.manifest_hash,
            "circuit_cache_key": circuit.cache_key,
            "resolved_device": plan.device,
        }
        run = client.create_run(experiment_id=exp_id, run_name=run_name, tags=tags)
        self._client = client
        self.run_id = run.info.run_id

        params = {
            "backend": self.cfg.backend,
            "seed": self.cfg.seed,
            "selection": circuit.selection_query,
            "membership": self.cfg.selection.membership,
            "weight_norm": self.cfg.connectome.weight_norm,
            "theta_syn": self.cfg.connectome.theta_syn,
            "rho_target": self.cfg.reservoir.rho_target,
            "alpha": self.cfg.reservoir.alpha,
            "activation": self.cfg.reservoir.activation,
            "sigma_noise": self.cfg.reservoir.sigma_noise,
            "input_mode": self.cfg.input.mode,
            "gamma_in": self.cfg.input.gamma_in,
            "pooling": plan.pooling_mode,
            "lambda0": self.cfg.readout.lambda0,
            "d_proj": self.cfg.readout.d_proj,
            "k_proj": self.cfg.readout.k_proj,
            "batch_size": plan.batch_size,
            "k_sub": plan.k_sub,
            "host_feature_dtype": plan.host_feature_dtype,
        }
        param_entities = [Param(k, str(v)) for k, v in params.items()]
        client.log_batch(self.run_id, params=param_entities)

    def on_fallback_triggered(self, reason: str, plan: ExecutionPlan) -> None:
        """Record hardware fallback event as an MLflow tag."""
        if self._client is None or self.run_id is None:
            return
        self._client.set_tag(
            self.run_id,
            "hardware_fallback",
            f"{reason} -> device={plan.device}, B={plan.batch_size}",
        )

    def _log_numeric_dict(
        self,
        prefix: str,
        metrics: dict[str, float],
        step: int,
    ) -> None:
        if self._client is None or self.run_id is None:
            return
        step_i = int(step)
        for key, val in metrics.items():
            if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
                fval = float(val)
                if math.isfinite(fval):
                    self._client.log_metric(self.run_id, f"{prefix}{key}", fval, step=step_i)

    def on_step_end(
        self,
        step: int,
        metrics: dict[str, float],
        cow_synapses: Any = None,
    ) -> None:
        """Log finite numeric step metrics to MLflow."""
        self._log_numeric_dict("step/", metrics, step)

    def on_rollout_end(self, rollout: int, metrics: dict[str, float]) -> None:
        """Log finite numeric RL rollout metrics to MLflow."""
        self._log_numeric_dict("rollout/", metrics, rollout)

    def log_artifact_file(
        self,
        path: str | Path,
        artifact_path: str | None = None,
    ) -> None:
        """Upload an external file (e.g., .biocrrl checkpoint archive) to MLflow."""
        if self._client is None or self.run_id is None:
            return
        self._client.log_artifact(self.run_id, str(path), artifact_path=artifact_path)

    def on_fit_error(self, exc: BaseException) -> None:
        """Close the run as FAILED (error) or KILLED (interrupted) instead of leaving it RUNNING."""
        if self._client is None or self.run_id is None:
            return
        try:
            self._client.set_tag(self.run_id, "fit_error", f"{type(exc).__name__}: {exc}"[:5000])
        finally:
            self._client.set_terminated(self.run_id, status="FAILED" if isinstance(exc, Exception) else "KILLED")
            self._client = None

    def on_fit_end(self, diagnostics: dict[str, Any]) -> None:
        """Log summary metrics, diagnostics.json (+ optional pareto_points), and finish run."""
        if self._client is None or self.run_id is None:
            return
        tmp_dir = _TMP_ROOT / f"mlflow_diag_{uuid.uuid4().hex[:10]}"
        try:
            self._log_numeric_dict("", diagnostics, step=0)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            diag_path = tmp_dir / "diagnostics.json"
            diag_payload = _to_json_safe(diagnostics)
            diag_path.write_text(json.dumps(diag_payload, indent=2), encoding="utf-8")
            self._client.log_artifact(self.run_id, str(diag_path))

            if "pareto_points" in diagnostics:
                pareto_csv = tmp_dir / "pareto_points.csv"
                if _write_pareto_csv(pareto_csv, diagnostics["pareto_points"]):
                    self._client.log_artifact(self.run_id, str(pareto_csv))
            self._client.set_terminated(self.run_id, status="FINISHED")
        except Exception:
            self._client.set_terminated(self.run_id, status="FAILED")
            raise
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
