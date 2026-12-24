"""TensorBoard observer with strict lazy import of SummaryWriter (v14.4 §5, §6.1)."""

from __future__ import annotations

import json
import math
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit


def _sanitize_run_tag(tag: str) -> str:
    """Replace path-unsafe characters ('+', '-', ':', '/', '\\', spaces) with '_'."""
    return re.sub(r"[+\-:/\\\s]+", "_", tag).strip("_") or "run"


class TensorBoardObserver:
    """TrainingObserver logging scalars, text, histograms, and HParams to TensorBoard."""

    def __init__(self, cfg: BioCRRLConfig) -> None:
        self.cfg = cfg
        self._writer: Any = None
        self.log_dir: Path | None = None

    def on_fit_start(self, circuit: ExtractedCircuit, plan: ExecutionPlan) -> None:
        """Lazily open SummaryWriter on D:\\ and log circuit/plan/config metadata."""
        from torch.utils.tensorboard import SummaryWriter

        raw_tag = self.cfg.tracking_config.run_name or (
            f"{self.cfg.strategy.name}_{self.cfg.backend}_"
            f"{circuit.selection_query}_s{self.cfg.seed}_{uuid.uuid4().hex[:6]}"
        )
        run_tag = _sanitize_run_tag(raw_tag)
        self.log_dir = Path(self.cfg.tracking_config.tensorboard_dir) / run_tag
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(log_dir=str(self.log_dir))

        self._writer.add_scalar("circuit/n_neurons", int(circuit.n_neurons), 0)
        self._writer.add_scalar("circuit/n_edges", int(circuit.n_edges), 0)
        self._writer.add_scalar("plan/batch_size", int(plan.batch_size), 0)
        self._writer.add_text(
            "config/json",
            json.dumps(self.cfg.model_dump(mode="json"), indent=2),
            0,
        )

    def on_fallback_triggered(self, reason: str, plan: ExecutionPlan) -> None:
        """Log hardware fallback transition as TensorBoard text event."""
        if self._writer is None:
            return
        self._writer.add_text(
            "hardware/fallback",
            f"{reason} -> device={plan.device}, B={plan.batch_size}",
            0,
        )

    def on_step_end(
        self,
        step: int,
        metrics: dict[str, float],
        cow_synapses: Any = None,
    ) -> None:
        """Log finite numeric step metrics and optional CoW synapse norm."""
        if self._writer is None:
            return
        step_i = int(step)
        for key, val in metrics.items():
            if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
                fval = float(val)
                if math.isfinite(fval):
                    self._writer.add_scalar(f"step/{key}", fval, step_i)
        if (
            isinstance(cow_synapses, np.ndarray)
            and cow_synapses.size > 0
            and np.isfinite(cow_synapses).all()
        ):
            self._writer.add_scalar(
                "step/cow_synapse_l2",
                float(np.linalg.norm(cow_synapses)),
                step_i,
            )

    def on_rollout_end(self, rollout: int, metrics: dict[str, float]) -> None:
        """Log finite numeric RL rollout metrics."""
        if self._writer is None:
            return
        rollout_i = int(rollout)
        for key, val in metrics.items():
            if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
                fval = float(val)
                if math.isfinite(fval):
                    self._writer.add_scalar(f"rollout/{key}", fval, rollout_i)

    def on_fit_error(self, exc: BaseException) -> None:
        """Record why the fit stopped and close the event file."""
        if self._writer is None:
            return
        try:
            self._writer.add_text("fit/error", f"{type(exc).__name__}: {exc}", 0)
        finally:
            self._writer.close()
            self._writer = None

    def on_fit_end(self, diagnostics: dict[str, Any]) -> None:
        """Log summary scalars, weight histogram, HParams, and flush/close writer."""
        if self._writer is None:
            return
        try:
            metric_dict: dict[str, float] = {}
            for key, val in diagnostics.items():
                if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
                    fval = float(val)
                    if math.isfinite(fval):
                        self._writer.add_scalar(f"summary/{key}", fval, 0)
                        metric_dict[f"hparam/{key}"] = fval

            weight_arr: np.ndarray | None = None
            for w_key in ("readout_weights", "plastic_values", "weight_sample"):
                candidate = diagnostics.get(w_key)
                if candidate is not None:
                    weight_arr = np.asarray(candidate, dtype=np.float32).ravel()
                    break
            if weight_arr is not None and weight_arr.size > 0 and np.isfinite(weight_arr).all():
                self._writer.add_histogram("weights/readout", weight_arr, 0)

            hparam_dict: dict[str, Any] = {
                "backend": self.cfg.backend,
                "strategy": self.cfg.strategy.name,
                "selection": self.cfg.selection.query,
                "weight_norm": self.cfg.connectome.weight_norm,
                "gamma_in": float(self.cfg.input.gamma_in),
                "lambda0": float(self.cfg.readout.lambda0),
                "seed": int(self.cfg.seed),
            }
            if not metric_dict:
                metric_dict = {"hparam/completed": 1.0}
            self._writer.add_hparams(
                hparam_dict=hparam_dict,
                metric_dict=metric_dict,
                run_name=".",
            )
            self._writer.flush()
        finally:
            self._writer.close()
            self._writer = None
