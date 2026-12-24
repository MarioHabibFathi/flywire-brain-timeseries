"""Tier 3A BaseBioCRRL sklearn>=1.4 estimator and zero-pickle .biocrrl I/O."""

from __future__ import annotations

import json
import math
import os
import uuid
import warnings
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load as st_load
from safetensors.numpy import save as st_save
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from biocrrl.connectome.cache import ConnectomeCache, _resolve_repo_path, get_default_cache
from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit
from biocrrl.core.exceptions import DataCorruptionError
from biocrrl.core.hardware import HardwareFallbackChain, _resolve_device
from biocrrl.core.protocols import TrainingObserver
from biocrrl.estimators.checkpoint_compat import (
    CHECKPOINT_FORMAT,
    check_circuit_identity,
    check_input_normalisation,
    check_projection,
)
from biocrrl.estimators.strategy_state import (
    _collect_inference_extras,
    _pack,
    _restore_strategy_state,
)
from biocrrl.strategies.factory import ClassificationStrategyFactory, ForecastingStrategyFactory
from biocrrl.tracking import TrackingObserverFactory

_ALLOWED_ARCHIVE_FILES: frozenset[str] = frozenset({"metadata.json", "weights.safetensors"})


def _json_safe(obj: Any) -> Any:
    """Plain JSON values; NaN and infinities become null, which RFC 8259 JSON can represent."""
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return [_json_safe(v) for v in obj] if isinstance(obj, (list, tuple)) else obj


class BaseBioCRRL(BaseEstimator):
    """Shared sklearn>=1.4 base estimator, flyweight resolution, and safe .biocrrl I/O."""

    _TASK_TYPE: str = ""

    def _store_init_params(self, frame_locals: dict[str, Any]) -> None:
        for k, v in frame_locals.items():
            if k not in ("self", "__class__"):
                setattr(self, k, v)

    def _build_config(self, task_type: str) -> BioCRRLConfig:
        return BioCRRLConfig.from_flat_params(task_type=task_type, **self.get_params(deep=False))

    def _resolve_circuit(self, cfg: BioCRRLConfig, circuit: ExtractedCircuit | None = None) -> ExtractedCircuit:
        if circuit is not None:
            return circuit
        cache = get_default_cache()
        if _resolve_repo_path(cfg.connectome.cache_dir) != cache.cache_dir:
            cache = ConnectomeCache(cache_dir=cfg.connectome.cache_dir)
        return cache.get_circuit(cfg)

    def _build_observers(self, cfg: BioCRRLConfig, extra_observers: Sequence[TrainingObserver] = ()) -> tuple[TrainingObserver, ...]:
        return TrackingObserverFactory.create(cfg) + tuple(extra_observers)

    @staticmethod
    @contextmanager
    def _closing_observers_on_error(observers: Sequence[TrainingObserver]) -> Iterator[None]:
        """Let observers close files and runs when a fit fails or is interrupted, then re-raise."""
        try:
            yield
        except BaseException as exc:
            for obs in observers:
                if (handler := getattr(obs, "on_fit_error", None)) is not None:
                    try:
                        handler(exc)
                    except Exception as cleanup_exc:  # noqa: BLE001 - must not hide the original error
                        warnings.warn(f"{type(obs).__name__} could not be closed: {cleanup_exc}", stacklevel=2)
            raise

    @staticmethod
    def _with_provenance(diagnostics: dict[str, Any], circuit: ExtractedCircuit) -> dict[str, Any]:
        """Add the circuit's identity and size to the strategy diagnostics."""
        return {
            **diagnostics, "n_neurons": int(circuit.n_neurons), "n_edges": int(circuit.n_edges),
            "manifest_hash": circuit.manifest_hash, "selection_query": circuit.selection_query,
        }

    def _resolve_plan(
        self, cfg: BioCRRLConfig, circuit: ExtractedCircuit, *, n_samples: int,
        median_length: float, total_eff_steps: int, n_classes: int, observers: Sequence[TrainingObserver],
    ) -> ExecutionPlan:
        return HardwareFallbackChain().resolve(
            cfg, circuit=circuit, n_samples=n_samples, median_length=median_length,
            total_eff_steps=total_eff_steps, n_classes=n_classes, observers=observers,
        )

    def save(self, path: str | Path) -> Path:
        """Persist fitted estimator atomically as zero-pickle .zip (metadata.json + weights.safetensors)."""
        check_is_fitted(self, ("is_fitted_", "strategy_", "config_", "plan_", "circuit_"))
        raw_state = self.strategy_.export_state()
        tensors, bool_keys, scalars, classes_payload = {}, [], {}, None
        for key, val in raw_state.items():
            if key == "classes":
                cls_arr = np.asarray(val)
                classes_payload = {"values": [v.item() if hasattr(v, "item") else v for v in cls_arr], "dtype": str(cls_arr.dtype)}
            elif isinstance(val, np.ndarray):
                _pack(tensors, bool_keys, key, val)
            else:
                scalars[key] = _json_safe(val)

        infer_meta = _collect_inference_extras(self.strategy_, tensors, bool_keys)
        raw_params, plan, cfg, circuit = self.get_params(deep=False), self.plan_, self.config_, self.circuit_
        metadata = {
            "format_version": CHECKPOINT_FORMAT, "estimator_class": type(self).__name__, "task_type": cfg.task.type,
            "init_params": _json_safe(raw_params), "tuple_param_keys": [k for k, v in raw_params.items() if isinstance(v, tuple)],
            "config": cfg.model_dump(mode="json"), "config_sha256": cfg.sha256(), "backend": cfg.backend,
            "connectome_manifest_hash": circuit.manifest_hash, "selection_cache_key": circuit.cache_key,
            "plan": _json_safe(asdict(plan)), "fallbacks_triggered": list(plan.fallbacks_triggered),
            "diagnostics_summary": _json_safe(getattr(self, "diagnostics_", {})),
            "bool_tensor_keys": bool_keys, "classes": classes_payload, "strategy_scalars": scalars, "inference_meta": infer_meta,
        }
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f"{out_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("metadata.json", json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False))
                zf.writestr("weights.safetensors", st_save(tensors))
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return out_path

    @classmethod
    def load(
        cls, path: str | Path, *, backend: str | None = None, circuit: ExtractedCircuit | None = None,
    ) -> BaseBioCRRL:
        """Load zero-pickle .biocrrl checkpoint, optionally overriding backend for cross-backend inference."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {in_path}")
        with zipfile.ZipFile(in_path, "r") as zf:
            names = set(zf.namelist())
            if not names.issubset(_ALLOWED_ARCHIVE_FILES) or names != _ALLOWED_ARCHIVE_FILES:
                raise DataCorruptionError(f"Invalid .biocrrl archive entries {sorted(names)}; expected {sorted(_ALLOWED_ARCHIVE_FILES)}.")
            metadata = json.loads(zf.read("metadata.json").decode("utf-8"))
            tensors = st_load(zf.read("weights.safetensors"))

        for bk in metadata.get("bool_tensor_keys", ()):
            if bk in tensors:
                tensors[bk] = tensors[bk].astype(bool)
        task_type = str(metadata["task_type"])
        target_cls: type[BaseBioCRRL] = cls
        if cls is BaseBioCRRL:
            if task_type == "classification":
                from biocrrl.estimators.classifier import BioCRRLClassifier

                target_cls = BioCRRLClassifier
            elif task_type == "forecasting":
                from biocrrl.estimators.forecaster import BioCRRLForecaster

                target_cls = BioCRRLForecaster
            else:
                raise DataCorruptionError(f"Unsupported task_type {task_type!r} in checkpoint.")
        elif cls._TASK_TYPE and cls._TASK_TYPE != task_type:
            raise DataCorruptionError(f"Checkpoint task_type {task_type!r} does not match {cls.__name__}.")

        init_params = dict(metadata["init_params"])
        for tk in metadata.get("tuple_param_keys", ()):
            if isinstance(init_params.get(tk), list):
                init_params[tk] = tuple(init_params[tk])
        est = target_cls(**init_params)
        if backend is not None:
            est.backend = backend

        cfg = est._build_config(task_type)
        check_input_normalisation(metadata, cfg)
        resolved_circuit = est._resolve_circuit(cfg, circuit)
        if circuit is None:
            check_circuit_identity(metadata, resolved_circuit)
        pd = dict(metadata["plan"])
        plan = ExecutionPlan(
            backend=cfg.backend, device=_resolve_device(cfg.backend, cfg.hardware.device if backend is not None else str(pd["device"])),
            batch_size=int(pd["batch_size"]), k_sub=int(pd["k_sub"]), host_feature_dtype=pd["host_feature_dtype"],
            pooling_mode=pd["pooling_mode"], gram_chunk_cols=int(pd.get("gram_chunk_cols", cfg.readout.gram_chunk_cols)),
            estimated_vram_mb=float(pd.get("estimated_vram_mb", 0.0)), estimated_ram_mb=float(pd.get("estimated_ram_mb", 0.0)),
            fallbacks_triggered=tuple(pd.get("fallbacks_triggered", ())),
        )
        raw_state: dict[str, Any] = {k: v for k, v in tensors.items() if not k.startswith("__infer_")}
        raw_state.update(metadata.get("strategy_scalars", {}))
        if (cm := metadata.get("classes")) is not None:
            dt_str = str(cm["dtype"])
            raw_state["classes"] = np.asarray(cm["values"], dtype=(object if dt_str == "object" else np.dtype(dt_str)))

        strategy = ClassificationStrategyFactory.create(cfg) if task_type == "classification" else ForecastingStrategyFactory.create(cfg)
        _restore_strategy_state(strategy, cfg, resolved_circuit, plan, raw_state, tensors, metadata)
        check_projection(metadata, cfg, plan.pooling_mode, getattr(strategy, "projector_", None))
        est.config_, est.circuit_, est.plan_, est.strategy_ = cfg, resolved_circuit, plan, strategy
        est.diagnostics_, est.is_fitted_ = dict(metadata.get("diagnostics_summary", {})), True
        if "classes" in raw_state:
            est.classes_ = raw_state["classes"]
        return est
