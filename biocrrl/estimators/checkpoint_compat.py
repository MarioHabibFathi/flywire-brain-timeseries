"""Guards that refuse checkpoints whose predictions would be silently wrong."""

from __future__ import annotations

from typing import Any

from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.contracts import ExtractedCircuit
from biocrrl.core.exceptions import ManifestMismatchError

CHECKPOINT_FORMAT = "14.4.2"
_CAUSAL_SINCE = (14, 4, 1)
_HALF_PLASTIC_ROWS_SINCE = (14, 4, 2)
_EARLY_STOPPING = frozenset({"s1_active_rl", "s3_hybrid"})


def _version(metadata: dict[str, Any]) -> tuple[int, ...]:
    return tuple(int(part) for part in str(metadata["format_version"]).split("."))


def check_projection(metadata: dict[str, Any], cfg: BioCRRLConfig, pooling_mode: str, projector: Any) -> None:
    """Refuse weights fitted on the old projection, which read at most d_proj // 4 plastic neurons directly."""
    pooled = cfg.task.type == "classification" and cfg.strategy.name in ("static_ridge", "s2_plasticity")
    if _version(metadata) >= _HALF_PLASTIC_ROWS_SINCE or (pooled and not pooling_mode.startswith("projected_")):
        return
    if int(getattr(projector, "d_plastic", 0)) > int(cfg.readout.d_proj) // 4:
        raise ManifestMismatchError(
            f"This checkpoint (format {metadata['format_version']}) was trained with another projection of the "
            "plastic neurons. Retrain it."
        )


def check_input_normalisation(metadata: dict[str, Any], cfg: BioCRRLConfig) -> None:
    """Refuse S1/S3 classifiers trained on full-length statistics; their inputs are now normalised causally."""
    if cfg.task.type == "classification" and cfg.strategy.name in _EARLY_STOPPING and _version(metadata) < _CAUSAL_SINCE:
        raise ManifestMismatchError(
            f"This {cfg.strategy.name} checkpoint (format {metadata['format_version']}) was trained on inputs "
            "normalised over the full series, which leaked future values. Retrain it."
        )


def check_circuit_identity(metadata: dict[str, Any], circuit: ExtractedCircuit) -> None:
    """Refuse to put trained weights on a circuit other than the one they were trained on."""
    saved = metadata["selection_cache_key"]
    if saved != circuit.cache_key:
        raise ManifestMismatchError(
            f"The checkpoint was trained on circuit {saved[:12]}, but its settings now give {circuit.cache_key[:12]}. "
            "Retrain it, or pass the original circuit to load()."
        )
