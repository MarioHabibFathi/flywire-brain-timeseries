"""Cross-fitted regional OSNAP experts for Strategy 5 routing (v14.3 §7.6)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from biocrrl.core.contracts import ExtractedCircuit
from biocrrl.readouts import ColumnChunkedDualRidge, StandardOSNAP
from biocrrl.readouts.projection import ProjectionOperator
from biocrrl.reservoir import ReservoirStepper
from biocrrl.rl import region_harvest as rh
from biocrrl.rl.trajectory_cache import JaggedTrajectoryCache


def _load_super_regions(taxonomy_path: str) -> dict[str, list[str]]:
    path = Path(taxonomy_path)
    if not path.is_absolute() and not path.exists():
        cand = Path(__file__).resolve().parents[2] / path
        if cand.exists():
            path = cand
    if not path.exists():
        return {}
    raw = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader) or {}
    sr = raw.get("super_regions", {}) if isinstance(raw, dict) else {}
    return sr if isinstance(sr, dict) else {}


def region_neuropils(name: str, super_regions: dict[str, list[str]]) -> set[str]:
    """Return the neuropils of a super-region, or the name itself when it is not one."""
    return set(super_regions.get(name, [name]))


def resolve_region_partition(
    circuit: ExtractedCircuit, candidates: Sequence[str], taxonomy_path: str = "configs/taxonomy/default.yaml"
) -> list[tuple[str, np.ndarray]]:
    """Resolve disjoint/named neuron index slices per candidate super-region."""
    if int(circuit.n_neurons) < 2:
        raise ValueError(f"S5 routing requires >= 2 neurons, got {circuit.n_neurons}.")
    super_regions, primary_np, cand_list = _load_super_regions(taxonomy_path), np.asarray(circuit.primary_neuropils).astype(str), list(candidates)
    partition: list[tuple[str, np.ndarray]] = []
    for cand in cand_list:
        nps = region_neuropils(cand, super_regions) | {cand}
        idx = np.flatnonzero(np.isin(primary_np, list(nps))).astype(np.int32)
        if idx.size > 0:
            partition.append((str(cand), idx))
    if len(partition) >= 2:
        return partition
    k_blocks = min(min(max(2, len(cand_list)), max(2, int(circuit.n_neurons) // 4)), int(circuit.n_neurons))
    slices = np.array_split(np.arange(circuit.n_neurons, dtype=np.int32), k_blocks)
    return [(str(cand_list[k]) if k < len(cand_list) else f"region_{k}", sl.astype(np.int32, copy=False)) for k, sl in enumerate(slices) if sl.size > 0]


@dataclass
class FittedRegionExpert:
    """Calibrated regional OSNAP + dual-ridge expert."""

    name: str
    neuron_indices: np.ndarray
    size_fraction: float
    projector: ProjectionOperator
    solver: ColumnChunkedDualRidge
    temperature: float
    oof_seq_accuracy: float


class RegionExpertBank:
    """Bank of K cross-fitted, temperature-calibrated regional OSNAP experts."""

    def __init__(
        self, circuit: ExtractedCircuit, candidates: Sequence[str], *,
        taxonomy_path: str = "configs/taxonomy/default.yaml", d_expert: int = 256, k_proj: int = 4, seed: int = 42,
    ) -> None:
        self.n_neurons, self.d_expert, self.k_proj, self.seed = int(circuit.n_neurons), int(d_expert), int(k_proj), int(seed)
        self.partition = resolve_region_partition(circuit, candidates, taxonomy_path=taxonomy_path)
        self.experts: list[FittedRegionExpert] = []

    @property
    def n_experts(self) -> int:
        return len(self.experts) if self.experts else len(self.partition)

    @property
    def expert_size_fracs(self) -> np.ndarray:
        if self.experts:
            return np.asarray([e.size_fraction for e in self.experts], dtype=np.float32)
        return np.asarray([float(idx.size) / float(self.n_neurons) for _, idx in self.partition], dtype=np.float32)

    @property
    def expert_oof_accs(self) -> np.ndarray:
        return np.asarray([e.oof_seq_accuracy for e in self.experts], dtype=np.float64)

    def make_projector(self, k: int, n_neurons: int) -> StandardOSNAP:
        """Build the seeded OSNAP projector of expert slot k over n_neurons inputs."""
        return StandardOSNAP(n_neurons, d_proj=min(self.d_expert, n_neurons), k_proj=self.k_proj, seed=self.seed + 101 * k)

    def fit_and_harvest_oof(
        self, stepper: ReservoirStepper, global_projector: ProjectionOperator,
        batches_fn: rh.BatchesFn, n_sequences: int,
        y_enc: np.ndarray, n_classes: int, folds: Sequence[tuple[np.ndarray, np.ndarray]], *,
        lambda0: float = 1e-4, chunk_cols: int = 2048, omega: np.ndarray | None = None,
        default_beta: float = 10.0, k_sub: int = 1,
    ) -> JaggedTrajectoryCache:
        """Cross-fit K experts on streamed means, then stream their out-of-fold step log-probs."""
        m_seq, c_count = int(n_sequences), int(n_classes)
        y_arr = np.asarray(y_enc, dtype=np.int64).reshape(-1)
        if y_arr.shape != (m_seq,):
            raise ValueError(f"y_enc shape {y_arr.shape} != ({m_seq},).")
        y_onehot, all_rows = np.eye(c_count, dtype=np.float64)[y_arr], np.arange(m_seq)
        projectors = [self.make_projector(k, int(idx.size)) for k, (_, idx) in enumerate(self.partition)]
        layout, fold_of_seq = rh.SequenceLayout.scan(batches_fn, m_seq), rh.assign_heldout_folds(folds, m_seq)
        sweep = rh.RegionSweep(stepper, batches_fn, [idx for _, idx in self.partition], projectors, k_sub)

        def _fit(z_mean: np.ndarray, rows: np.ndarray) -> ColumnChunkedDualRidge:
            solver = ColumnChunkedDualRidge(lambda0=lambda0, chunk_cols=chunk_cols).fit(
                z_mean[rows], y_onehot[rows], sample_weights=(None if omega is None else omega[rows]))
            solver.gram_matrix_ = None  # Never read again; an (M, M) Gram per fold and expert adds up.
            return solver

        full_solvers: list[ColumnChunkedDualRidge] = []
        step_solvers: list[list[ColumnChunkedDualRidge]] = []
        accs: list[float] = []
        for z_mean_k in rh.accumulate_region_means(sweep, layout):
            full_solvers.append(_fit(z_mean_k, all_rows))
            step_solvers.append([_fit(z_mean_k, tr) for tr, _ in folds] or [full_solvers[-1]])
            seq_logits = np.empty((m_seq, c_count), dtype=np.float64)
            for f, solver in enumerate(step_solvers[-1]):
                seq_logits[fold_of_seq == f] = solver.predict_raw(z_mean_k[fold_of_seq == f])
            accs.append(float(np.mean(np.argmax(seq_logits, axis=1) == y_arr)))

        z_flat, logits = rh.stream_step_logits(sweep, layout, global_projector, step_solvers, fold_of_seq, c_count)
        betas = rh.calibrate_step_temperatures(logits, y_arr, layout, default_beta) if len(folds) > 0 else np.full(len(accs), float(default_beta))
        self.experts = []
        for k, (name_k, idx_k) in enumerate(self.partition):
            beta_k = float(betas[k])
            full_solvers[k].set_temperature(beta_k)
            self.experts.append(FittedRegionExpert(name_k, idx_k, float(idx_k.size) / float(self.n_neurons), projectors[k], full_solvers[k], beta_k, accs[k]))
        return layout.build_cache(z_flat, rh.log_softmax_inplace(logits, betas))

    def harvest_inference_cache(
        self, stepper: ReservoirStepper, global_projector: ProjectionOperator,
        batches_fn: rh.BatchesFn, n_sequences: int, *, k_sub: int = 1,
    ) -> JaggedTrajectoryCache:
        """Harvest test trajectories and calibrated regional expert log-probs in 1 pass."""
        if not self.experts:
            raise RuntimeError("RegionExpertBank must be fitted or loaded before inference harvest.")
        layout = rh.SequenceLayout.scan(batches_fn, n_sequences)
        sweep = rh.RegionSweep(stepper, batches_fn, [e.neuron_indices for e in self.experts], [e.projector for e in self.experts], k_sub)
        z_flat, logits = rh.stream_step_logits(
            sweep, layout, global_projector, [[e.solver] for e in self.experts],
            np.zeros(layout.n_sequences, dtype=np.int64), int(self.experts[0].solver.bias.shape[0]),
        )
        return layout.build_cache(z_flat, rh.log_softmax_inplace(logits, np.asarray([e.temperature for e in self.experts])))

    def export_arrays(self) -> dict[str, np.ndarray]:
        """Export numeric regional expert arrays for safetensors serialization."""
        out: dict[str, np.ndarray] = {
            "n_experts": np.array([len(self.experts)], dtype=np.int64),
            "expert_temperatures": np.array([e.temperature for e in self.experts], dtype=np.float64),
            "expert_oof_accs": np.array([e.oof_seq_accuracy for e in self.experts], dtype=np.float64),
            "expert_size_fracs": np.array([e.size_fraction for e in self.experts], dtype=np.float64),
        }
        for k, exp in enumerate(self.experts):
            out[f"exp_{k}_indices"], out[f"exp_{k}_weights"], out[f"exp_{k}_bias"] = (
                np.asarray(exp.neuron_indices, dtype=np.int32), np.asarray(exp.solver.weights, dtype=np.float64), np.asarray(exp.solver.bias, dtype=np.float64),
            )
        return out

    def load_arrays(self, arrays: dict[str, np.ndarray], meta: dict[str, Any], circuit: ExtractedCircuit) -> None:
        """Restore calibrated regional experts from safetensors arrays and metadata."""
        self.n_neurons, k_exp = int(circuit.n_neurons), int(arrays["n_experts"][0])
        names = list(meta.get("expert_names", [n for n, _ in self.partition]))
        temps, accs, fracs = np.asarray(arrays["expert_temperatures"], dtype=np.float64), np.asarray(arrays["expert_oof_accs"], dtype=np.float64), np.asarray(arrays["expert_size_fracs"], dtype=np.float64)
        self.experts, new_part = [], []
        for k in range(k_exp):
            idx_k, w_k, b_k = np.asarray(arrays[f"exp_{k}_indices"], dtype=np.int32), np.asarray(arrays[f"exp_{k}_weights"], dtype=np.float64), np.asarray(arrays[f"exp_{k}_bias"], dtype=np.float64)
            name_k = str(names[k]) if k < len(names) else f"region_{k}"
            proj_k = StandardOSNAP(int(idx_k.size), d_proj=int(w_k.shape[1]), k_proj=self.k_proj, seed=self.seed + 101 * k)
            solver_k = ColumnChunkedDualRidge(temperature=float(temps[k]))
            solver_k._weights, solver_k._bias = w_k.copy(), b_k.copy()
            self.experts.append(FittedRegionExpert(name_k, idx_k, float(fracs[k]), proj_k, solver_k, float(temps[k]), float(accs[k])))
            new_part.append((name_k, idx_k))
        self.partition = new_part
