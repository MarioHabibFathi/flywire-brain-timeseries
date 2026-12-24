"""Hardware resolution, memory estimation, and ordered fallback chain."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Sequence
from typing import Any

import torch

from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit, ResourceEstimate
from biocrrl.core.exceptions import ResourceBudgetError
from biocrrl.core.protocols import TrainingObserver

_MIB = float(1024**2)


def resolve_k_sub(k_sub_cfg: int | str, median_length: float) -> int:
    """Resolve micro-stepping factor k_sub from 'auto' or explicit integer."""
    if isinstance(k_sub_cfg, str) and k_sub_cfg.lower() == "auto":
        return 3 if median_length < 50 else 1
    return int(k_sub_cfg)


def _feature_dim(pooling_mode: str, n_neurons: int, d_proj: int) -> int:
    """Compute readout feature dimensionality for a pooling mode."""
    dims = {
        "multiscale": 4 * n_neurons,
        "mean": n_neurons,
        "terminal": n_neurons,
        "projected_multiscale": 4 * d_proj,
        "projected_mean": d_proj,
        "projected_terminal": d_proj,
    }
    if pooling_mode not in dims:
        raise ValueError(f"Unknown pooling_mode: {pooling_mode!r}")
    return dims[pooling_mode]


def _resolve_device(backend: str, requested_device: str) -> str:
    """Resolve execution device lazily without importing TensorFlow on CPU/PyTorch."""
    req = requested_device.lower()
    if req == "cpu":
        return "cpu"
    if backend == "pytorch":
        if req in ("auto", "cuda") and torch.cuda.is_available():
            return "cuda"
        if req.startswith("cuda:") and torch.cuda.is_available():
            return requested_device
        return "cpu"
    if backend == "tensorflow":
        if req in ("auto", "cuda", "gpu") or req.startswith(("cuda:", "gpu:")):
            try:
                import tensorflow as tf  # lazy import

                if tf.config.list_physical_devices("GPU"):
                    return "cuda"
            except (ImportError, RuntimeError, OSError):
                return "cpu"
        return "cpu"
    return "cpu"


def _detect_vram_gb(device: str) -> float | None:
    """Detect available GPU VRAM in GB when running on CUDA."""
    if device == "cpu" or not torch.cuda.is_available():
        return None
    try:
        props = torch.cuda.get_device_properties(0)
        return float(props.total_memory) / float(1024**3)
    except (RuntimeError, AssertionError, ValueError):
        return None


def _detect_ram_gb() -> float:
    """Best-effort detection of total host RAM in GB without external deps."""
    if os.name == "nt":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullTotalPhys) / float(1024**3)
        except (AttributeError, OSError):
            return 16.0
    elif hasattr(os, "sysconf"):
        try:
            return float(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) / float(1024**3)
        except (OSError, ValueError):
            return 16.0
    return 16.0


class MemoryEstimator:
    """Analytical VRAM and host RAM footprint estimator (v14.3 §10.1)."""

    @staticmethod
    def estimate(
        *,
        n_neurons: int,
        n_edges: int,
        n_plastic_edges: int = 0,
        batch_size: int = 64,
        d_proj: int = 512,
        k_proj: int = 4,
        n_samples: int = 1,
        total_eff_steps: int = 100,
        n_regions: int = 11,
        n_classes: int = 2,
        strategy: str = "static_ridge",
        pooling_mode: str = "multiscale",
        host_feature_dtype: str = "float32",
        gram_chunk_cols: int = 2048,
        device: str = "cuda",
    ) -> ResourceEstimate:
        """Estimate device VRAM and host RAM breakdown in MB."""
        w_conn_mb = (8 * n_edges + 4 * (n_neurons + 1)) / _MIB
        phi_mb = (8 * (k_proj * n_neurons) + 4 * (d_proj + 1)) / _MIB
        states_mb = (16 * batch_size * n_neurons) / _MIB
        is_plastic = strategy in {"s2_plasticity", "s3_hybrid"}
        traces_mb = (4 * batch_size * n_plastic_edges) / _MIB if is_plastic else 0.0

        d_feat = _feature_dim(pooling_mode, n_neurons, d_proj)
        elem_bytes = 2 if host_feature_dtype == "float16" else 4
        chunk_buf_mb = (8 * n_samples * gram_chunk_cols) / _MIB
        host_features_mb = (elem_bytes * n_samples * d_feat) / _MIB + chunk_buf_mb

        gram_mb = (2 * 8 * (min(n_samples, d_feat) ** 2)) / _MIB
        traj_cache_mb = (4 * total_eff_steps * d_proj) / _MIB if strategy in {"s1_active_rl", "s5_routing"} else 0.0
        oof_cache_mb = (4 * total_eff_steps * n_regions * n_classes) / _MIB if strategy == "s5_routing" else 0.0
        rls_mb = (2 * 8 * ((d_proj + 1) ** 2)) / _MIB if is_plastic else 0.0

        device_mb = w_conn_mb + phi_mb + states_mb + traces_mb + rls_mb
        host_mb = host_features_mb + gram_mb + traj_cache_mb + oof_cache_mb
        vram_mb = 0.0 if device == "cpu" else device_mb
        ram_mb = host_mb + device_mb if device == "cpu" else host_mb

        breakdown = {
            "w_conn_mb": w_conn_mb,
            "phi_mb": phi_mb,
            "states_mb": states_mb,
            "traces_mb": traces_mb,
            "host_features_mb": host_features_mb,
            "gram_mb": gram_mb,
            "traj_cache_mb": traj_cache_mb,
            "oof_cache_mb": oof_cache_mb,
            "rls_mb": rls_mb,
        }
        return ResourceEstimate(vram_mb=vram_mb, ram_mb=ram_mb, breakdown=breakdown)


class HardwareFallbackChain:
    """Resolve ExecutionPlan under VRAM/RAM budgets with 5 ordered fallbacks."""

    def resolve(
        self,
        cfg: BioCRRLConfig,
        *,
        circuit: ExtractedCircuit | None = None,
        n_neurons: int | None = None,
        n_edges: int | None = None,
        n_plastic_edges: int | None = None,
        n_samples: int = 1,
        median_length: float = 100.0,
        total_eff_steps: int = 100,
        n_regions: int = 11,
        n_classes: int | None = None,
        vram_gb: float | None = None,
        ram_gb: float | None = None,
        enable_fallbacks: bool | None = None,
        observers: Sequence[TrainingObserver] = (),
    ) -> ExecutionPlan:
        """Resolve hardware execution plan, applying ordered fallbacks on overflow."""
        if circuit is not None:
            resolved_n = circuit.n_neurons if n_neurons is None else n_neurons
            resolved_e = circuit.n_edges if n_edges is None else n_edges
            resolved_ep = int(circuit.kc_mbon_map.csr_val_idx.numel()) if n_plastic_edges is None else n_plastic_edges
        elif n_neurons is not None and n_edges is not None:
            resolved_n, resolved_e = n_neurons, n_edges
            resolved_ep = 0 if n_plastic_edges is None else n_plastic_edges
        else:
            raise ValueError("Provide either circuit or both n_neurons and n_edges.")

        resolved_classes = n_classes if n_classes is not None else (cfg.task.n_classes or 2)
        device = _resolve_device(cfg.backend, cfg.hardware.device)
        batch_size = int(cfg.hardware.batch_size)
        k_sub = resolve_k_sub(cfg.reservoir.k_sub, median_length)
        host_dtype: Any = cfg.hardware.host_feature_dtype
        pooling_mode: Any = cfg.readout.pooling
        gram_chunk_cols = int(cfg.readout.gram_chunk_cols)

        eff_vram_gb = vram_gb if vram_gb is not None else getattr(cfg.hardware, "vram_gb", _detect_vram_gb(device))
        eff_ram_gb = ram_gb if ram_gb is not None else getattr(cfg.hardware, "ram_gb", _detect_ram_gb())
        allow_fallbacks = (
            enable_fallbacks
            if enable_fallbacks is not None
            else bool(getattr(cfg.hardware, "enable_fallbacks", True))
        )
        vram_limit_mb = float("inf") if eff_vram_gb is None else float(eff_vram_gb) * 1024.0 * 0.90
        ram_limit_mb = float(eff_ram_gb) * 1024.0 * 0.85

        def _calc() -> ResourceEstimate:
            return MemoryEstimator.estimate(
                n_neurons=resolved_n,
                n_edges=resolved_e,
                n_plastic_edges=resolved_ep,
                batch_size=batch_size,
                d_proj=cfg.readout.d_proj,
                k_proj=cfg.readout.k_proj,
                n_samples=n_samples,
                total_eff_steps=total_eff_steps,
                n_regions=n_regions,
                n_classes=resolved_classes,
                strategy=cfg.strategy.name,
                pooling_mode=pooling_mode,
                host_feature_dtype=host_dtype,
                gram_chunk_cols=gram_chunk_cols,
                device=device,
            )

        est = _calc()
        triggered: list[str] = []

        def _exceeded(e: ResourceEstimate) -> tuple[bool, bool]:
            return (device != "cpu" and e.vram_mb > vram_limit_mb, e.ram_mb > ram_limit_mb)

        def _record(reason: str) -> tuple[ResourceEstimate, bool, bool]:
            triggered.append(reason)
            new_est = _calc()
            return (new_est, *_exceeded(new_est))

        v_over, r_over = _exceeded(est)
        if (v_over or r_over) and not allow_fallbacks:
            raise ResourceBudgetError(
                f"Budget exceeded (vram={est.vram_mb:.1f}/{vram_limit_mb:.1f} MB, "
                f"ram={est.ram_mb:.1f}/{ram_limit_mb:.1f} MB) with fallbacks disabled."
            )

        while (v_over or (device == "cpu" and r_over)) and batch_size > 4:
            batch_size = max(4, batch_size // 2)
            est, v_over, r_over = _record("halve_batch_size")
        if r_over and host_dtype == "float32":
            host_dtype = "float16"
            est, v_over, r_over = _record("fp16_host_features")
        if r_over and pooling_mode == "multiscale":
            pooling_mode = "mean"
            est, v_over, r_over = _record("multiscale_to_mean_pooling")
        if r_over and pooling_mode in ("mean", "terminal"):
            pooling_mode = "projected_terminal" if pooling_mode == "terminal" else "projected_mean"
            est, v_over, r_over = _record("projected_pooling")
        if v_over and device != "cpu":
            device = "cpu"
            est, v_over, r_over = _record("cpu_sparse_fallback")

        plan = ExecutionPlan(
            backend=cfg.backend,
            device=device,
            batch_size=batch_size,
            k_sub=k_sub,
            host_feature_dtype=host_dtype,
            pooling_mode=pooling_mode,
            gram_chunk_cols=gram_chunk_cols,
            estimated_vram_mb=est.vram_mb,
            estimated_ram_mb=est.ram_mb,
            fallbacks_triggered=tuple(triggered),
        )
        for reason in triggered:
            for obs in observers:
                hook = getattr(obs, "on_fallback_triggered", None)
                if callable(hook):
                    hook(reason, plan)
        return plan
