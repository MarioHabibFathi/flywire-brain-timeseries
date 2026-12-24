"""Lock-free atomic shard sweep runner with full provenance metadata (v14.3 §9.5)."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExtractedCircuit
from biocrrl.eval.metrics import (
    compute_classification_metrics,
    compute_nrmse,
    compute_smape,
)
from biocrrl.experiments.scoring import accepted_params, estimator_class


@dataclass(frozen=True)
class ShardSpec:
    """Immutable specification of a single benchmark experiment shard."""

    selection_query: str
    dataset_name: str
    strategy: str
    backend: str
    seed: int
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def shard_id(self) -> str:
        """Return deterministic SHA-256 hex digest identifying this shard."""
        payload = {
            "selection_query": self.selection_query,
            "dataset_name": self.dataset_name,
            "strategy": self.strategy,
            "backend": self.backend,
            "seed": int(self.seed),
            "params": self.params,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


def _synthetic_payload(task_type: str, seed: int, horizon: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    if task_type == "classification":
        t = np.linspace(0.0, 2.0 * np.pi, 32, dtype=np.float32)

        def _split(n: int) -> tuple[np.ndarray, np.ndarray]:
            y = np.arange(n, dtype=np.int64) % 2
            x = np.zeros((n, 1, 32), dtype=np.float32)
            for i, lbl in enumerate(y):
                x[i, 0] = np.sin((1.0 if lbl == 0 else 2.5) * t) + 0.1 * rng.standard_normal(32).astype(np.float32)
            return x, y

        x_tr, y_tr = _split(24)
        x_te, y_te = _split(12)
        return {"X_train": x_tr, "y_train": y_tr, "X_test": x_te, "y_test": y_te}

    t = np.linspace(0.0, 8.0 * np.pi, 120 + horizon, dtype=np.float32)
    series = np.sin(t) + 0.25 * np.cos(2.3 * t) + 0.02 * rng.standard_normal(t.size).astype(np.float32)
    return {"y_train": series[:-horizon], "y_test": series[-horizon:], "X_train": None, "X_test": None}


def _normalize_dataset_payload(raw: Any, task_type: str, seed: int, horizon: int) -> dict[str, Any]:
    if raw is None:
        return _synthetic_payload(task_type, seed, horizon)
    if isinstance(raw, dict):
        return raw
    if hasattr(raw, "X_train") and hasattr(raw, "y_train"):
        return {
            "X_train": raw.X_train,
            "y_train": raw.y_train,
            "X_test": getattr(raw, "X_test", None),
            "y_test": getattr(raw, "y_test", None),
            "manifest": getattr(raw, "manifest", {}),
        }
    if isinstance(raw, tuple) and len(raw) == 4:
        return {"X_train": raw[0], "y_train": raw[1], "X_test": raw[2], "y_test": raw[3]}
    raise ValueError(f"Unsupported dataset payload type: {type(raw).__name__}")


def _compute_data_manifest_hash(payload: dict[str, Any], dataset_name: str) -> str:
    manifest = payload.get("manifest")
    if isinstance(manifest, dict) and manifest:
        return hashlib.sha256(json.dumps(manifest, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    h = hashlib.sha256(dataset_name.encode("utf-8"))
    for key in ("X_train", "y_train", "X_test", "y_test"):
        val = payload.get(key)
        if isinstance(val, np.ndarray):
            h.update(np.ascontiguousarray(val).tobytes())
    return h.hexdigest()


def _sanitize_diagnostics(diag: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in diag.items():
        if isinstance(v, (str, bool, int, float)) or v is None:
            out[k] = v
        elif isinstance(v, np.generic):
            out[k] = v.item()
    return out


class AtomicShardRunner:
    """Resumable multi-process shard executor using O_CREAT | O_EXCL claims."""

    def __init__(self, output_dir: str | Path, *, schema_version: str = "14.4.0") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.schema_version = schema_version

    def _result_path(self, shard_id: str) -> Path:
        return self.output_dir / f"{shard_id}.json"

    def _claim_path(self, shard_id: str) -> Path:
        return self.output_dir / f"{shard_id}.claim"

    def _try_claim(self, shard_id: str) -> bool:
        if self._result_path(shard_id).is_file():
            return False
        claim = self._claim_path(shard_id)
        try:
            fd = os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        try:
            os.write(fd, f"pid={os.getpid()}\n".encode())
        finally:
            os.close(fd)
        return True

    def _write_result_atomic(self, shard_id: str, record: dict[str, Any]) -> Path:
        target = self._result_path(shard_id)
        tmp = self.output_dir / f"{shard_id}.{uuid.uuid4().hex[:8]}.tmp"
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2, sort_keys=True, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        return target

    def run_shard(
        self,
        spec: ShardSpec,
        *,
        dataset_loader: Callable[[str], Any] | None = None,
        circuit: ExtractedCircuit | None = None,
    ) -> Path | None:
        """Claim and execute one shard if unclaimed/incomplete; return JSON path or None."""
        sid = spec.shard_id
        if not self._try_claim(sid):
            return None
        claim = self._claim_path(sid)
        try:
            cfg = BioCRRLConfig.from_flat_params(
                selection=spec.selection_query,
                strategy=spec.strategy,
                backend=spec.backend,
                seed=spec.seed,
                **spec.params,
            )
            raw_ds = dataset_loader(spec.dataset_name) if dataset_loader else None
            ds = _normalize_dataset_payload(raw_ds, cfg.task.type, spec.seed, cfg.task.horizon)
            data_hash = str(ds.get("data_manifest_hash") or _compute_data_manifest_hash(ds, spec.dataset_name))
            # task_type and settings of the other task configure cfg only; the estimator would reject them.
            accepted = accepted_params(cfg.task.type)
            ignored = sorted(set(spec.params) - accepted)
            est_params = {
                "selection": spec.selection_query, "strategy": spec.strategy, "backend": spec.backend,
                "seed": spec.seed, **{k: v for k, v in spec.params.items() if k in accepted},
            }
            est = estimator_class(cfg.task.type)(**est_params)
            t0 = time.perf_counter()
            if cfg.task.type == "classification":
                est.fit(ds["X_train"], ds["y_train"], circuit=circuit)
                eval_x = ds["X_test"] if ds.get("X_test") is not None else ds["X_train"]
                eval_y = np.asarray(ds["y_test"] if ds.get("y_test") is not None else ds["y_train"])
                metrics = compute_classification_metrics(eval_y, np.asarray(est.predict(eval_x)))
            else:
                est.fit(ds["y_train"], X=ds.get("X_train"), circuit=circuit)
                y_eval = np.atleast_2d(np.asarray(ds["y_test"] if ds.get("y_test") is not None else ds["y_train"], dtype=np.float64))
                horizon = min(int(cfg.task.horizon), y_eval.shape[-1])
                preds = np.asarray(est.predict(fh=list(range(1, horizon + 1))), dtype=np.float64)
                sigma_tr = float(np.std(np.asarray(ds["y_train"], dtype=np.float64)))
                target = y_eval[:, :horizon].reshape(preds.shape)  # The first steps after the forecast origin.
                metrics = {
                    "nrmse": compute_nrmse(target, preds, sigma_tr),
                    "smape": compute_smape(target, preds),
                }
            wall_time = time.perf_counter() - t0
            diag = _sanitize_diagnostics(getattr(est, "diagnostics_", {}))
            conn_hash = str(diag.get("manifest_hash") or (circuit.manifest_hash if circuit else ""))
            record = {
                "schema_version": self.schema_version,
                "shard_id": sid,
                "selection_query": spec.selection_query,
                "dataset_name": spec.dataset_name,
                "strategy": spec.strategy,
                "backend": spec.backend,
                "seed": int(spec.seed),
                "params": spec.params,
                "ignored_params": ignored,
                "connectome_manifest_hash": conn_hash,
                "data_manifest_hash": data_hash,
                "config_sha256": cfg.sha256(),
                "metrics": metrics,
                "wall_time_s": float(wall_time),
                "diagnostics": diag,
            }
            return self._write_result_atomic(sid, record)
        finally:
            if claim.exists():
                claim.unlink(missing_ok=True)

    def run_shards(
        self,
        specs: Sequence[ShardSpec],
        *,
        dataset_loader: Callable[[str], Any] | None = None,
        circuit: ExtractedCircuit | None = None,
    ) -> list[Path]:
        """Run all unclaimed shards in sequence and return newly completed JSON paths."""
        completed: list[Path] = []
        for spec in specs:
            out_path = self.run_shard(spec, dataset_loader=dataset_loader, circuit=circuit)
            if out_path is not None:
                completed.append(out_path)
        return completed
