"""S5 control #2: the best expert's region re-run as an isolated reservoir (v14.3 §7.6)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

import biocrrl.preprocessing as prep
from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExecutionPlan, ExtractedCircuit
from biocrrl.core.exceptions import (
    DataCorruptionError,
    ManifestMismatchError,
    SelectionValidationError,
    TaxonomyValidationError,
)
from biocrrl.rl import RegionExpertBank
from biocrrl.rl import region_harvest as rh
from biocrrl.rl.routing_experts import _load_super_regions, region_neuropils
from biocrrl.strategies import _shared as sh

RegionResolver = Callable[[str], ExtractedCircuit]
_EXTRACTION_ERRORS = (SelectionValidationError, TaxonomyValidationError, DataCorruptionError, ManifestMismatchError, OSError)


@dataclass(frozen=True)
class IsolatedRegionResult:
    """Out-of-fold accuracy of the isolated region, or the reason there is none."""

    region: str
    matched_expert_accuracy: float
    accuracy: float | None = None
    reason: str = ""
    n_neurons: int = 0
    n_readout_neurons: int = 0

    def diagnostics(self) -> dict[str, Any]:
        """Return flat diagnostics that survive the JSON, shard, and numeric-metric consumers."""
        return {
            "isolated_region_evaluated": self.accuracy is not None, "isolated_region_reason": self.reason,
            "isolated_region_name": self.region, "isolated_region_matched_expert_oof_acc": self.matched_expert_accuracy,
            "isolated_region_n_neurons": self.n_neurons, "isolated_region_n_readout_neurons": self.n_readout_neurons,
        }


def _is_out_of_memory(exc: Exception) -> bool:
    """Recognise host, CUDA, and TensorFlow allocation failures without importing TensorFlow."""
    return (
        isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError))
        or type(exc).__name__ == "ResourceExhaustedError"
        or (isinstance(exc, RuntimeError) and "not enough memory" in str(exc))
    )


def _ineligible_reason(
    cfg: BioCRRLConfig, circuit: ExtractedCircuit, region: str, neuropils: set[str], expert_idx: np.ndarray,
    has_resolver: bool, has_folds: bool,
) -> str:
    """Return why the region is not a separately extractable part of the active circuit ('' if it is)."""
    if not has_resolver:
        return "No connectome extraction is available: the circuit was passed explicitly."
    if cfg.selection.null_model == "snowball":
        return "A snowball null samples neurons across the whole brain, so it has no anatomical sub-regions."
    query = circuit.selection_query
    if int(circuit.canonical_layer) < 4:
        return f"Selection {query!r} is layer {circuit.canonical_layer}, not a union of whole super-regions (layer >= 4)."
    if not neuropils <= set(circuit.neuropils):
        return f"Region {region!r} is not part of selection {query!r}; only neurons based there reach into the selection."
    if not set(np.asarray(circuit.primary_neuropils)[expert_idx].astype(str)) <= neuropils:
        return f"Expert {region!r} is an arbitrary neuron block, not an anatomical region."
    if not has_folds:
        return "Cross-fitting is disabled for these labels, so no out-of-fold accuracy exists."
    return ""


def evaluate_isolated_region(
    cfg: BioCRRLConfig, circuit: ExtractedCircuit, bank: RegionExpertBank, resolver: RegionResolver | None,
    items: list[np.ndarray], y_fit: np.ndarray, n_classes: int, folds: Sequence[tuple[np.ndarray, np.ndarray]],
    omega: np.ndarray | None, plan: ExecutionPlan,
) -> IsolatedRegionResult:
    """Score the top out-of-fold expert's region as its own reservoir.

    The readout copies expert k*: neurons whose primary neuropil lies in the region, the same OSNAP seed and
    width, post-washout mean pooling, folds, ridge settings, and class weights. Only the reservoir differs.
    """
    k_star = int(np.argmax(bank.expert_oof_accs))
    expert = bank.experts[k_star]
    neuropils = region_neuropils(expert.name, _load_super_regions(cfg.connectome.taxonomy_path))

    def _skipped(reason: str) -> IsolatedRegionResult:
        return IsolatedRegionResult(expert.name, expert.oof_seq_accuracy, reason=reason)

    if reason := _ineligible_reason(cfg, circuit, expert.name, neuropils, expert.neuron_indices, resolver is not None, len(folds) > 0):
        return _skipped(reason)
    assert resolver is not None
    try:
        try:
            sub = resolver(expert.name)
        except _EXTRACTION_ERRORS as exc:
            return _skipped(f"Extraction of {expert.name!r} failed: {type(exc).__name__}: {exc}")
        readout_idx = np.flatnonzero(np.isin(np.asarray(sub.primary_neuropils).astype(str), sorted(neuropils))).astype(np.int32)
        if readout_idx.size == 0:
            return _skipped(f"The isolated circuit {expert.name!r} has no neuron based in the region.")
        _, _, _, stepper, _ = sh._build_base_pipeline(cfg, sub, int(items[0].shape[0]), plan)

        def _batches() -> Any:
            return prep.iter_padded_batches(items, batch_size=plan.batch_size, shuffle=False, device="cpu")

        sweep = rh.RegionSweep(stepper, _batches, [readout_idx], [bank.make_projector(k_star, int(readout_idx.size))], plan.k_sub)
        (features,) = rh.accumulate_region_means(sweep, rh.SequenceLayout.scan(_batches, len(items)))
        oof = sh._run_oof_cv_logits(features, np.eye(n_classes, dtype=np.float64)[y_fit], tuple(folds), omega, cfg.readout.lambda0, plan.gram_chunk_cols)
    except Exception as exc:
        if not _is_out_of_memory(exc):
            raise
        return _skipped(f"Not enough memory to evaluate {expert.name!r} in isolation: {type(exc).__name__}: {exc}")
    accuracy = float(np.mean(np.argmax(oof, axis=1) == y_fit))
    return IsolatedRegionResult(expert.name, expert.oof_seq_accuracy, accuracy, "", int(sub.n_neurons), int(readout_idx.size))
