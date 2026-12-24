"""Tier 2A reservoir input encoding, leaky stepping, plasticity, and feedback."""

from biocrrl.reservoir.diagnostics import (
    check_echo_state_property,
    compute_perturbation_and_snr_diagnostics,
)
from biocrrl.reservoir.feedback import (
    build_class_feedback_matrix,
    compute_calibrated_evidence,
    harvest_closed_loop_classification_batch,
    polyak_blend_weights,
    roll_closed_loop_forecast_series,
)
from biocrrl.reservoir.input_encoder import EncodedInputSpec, InputEncoder
from biocrrl.reservoir.plasticity import (
    CopyOnWriteSynapses,
    ThreeFactorPlasticityEngine,
    resolve_plastic_edge_map,
)
from biocrrl.reservoir.stepper import ReservoirStepper

__all__ = [
    "CopyOnWriteSynapses",
    "EncodedInputSpec",
    "InputEncoder",
    "ReservoirStepper",
    "ThreeFactorPlasticityEngine",
    "build_class_feedback_matrix",
    "check_echo_state_property",
    "compute_calibrated_evidence",
    "compute_perturbation_and_snr_diagnostics",
    "harvest_closed_loop_classification_batch",
    "polyak_blend_weights",
    "resolve_plastic_edge_map",
    "roll_closed_loop_forecast_series",
]
