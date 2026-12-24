"""Domain-specific exception hierarchy for Bio-CR-RL."""

from __future__ import annotations


class BioCRRLError(Exception):
    """Base exception for all Bio-CR-RL domain errors."""


class SelectionValidationError(BioCRRLError):
    """Raised when a connectome selection query or extracted subgraph is invalid."""


class TaxonomyValidationError(BioCRRLError):
    """Raised when neuropil taxonomy partitioning or validation fails."""


class ManifestMismatchError(BioCRRLError):
    """Raised when a cached circuit or checkpoint manifest hash does not match."""


class DataCorruptionError(BioCRRLError):
    """Raised when input connectome or dataset files fail integrity checks."""


class RLIntegrityError(BioCRRLError):
    """Raised when RL oracle sealing, masking, or rollout invariants are violated."""


class SerializationSecurityError(BioCRRLError):
    """Raised when unsafe or disallowed serialization formats are encountered."""


class BackendParityError(BioCRRLError):
    """Raised when PyTorch and TensorFlow backends diverge beyond tolerance."""


class ResourceBudgetError(BioCRRLError):
    """Raised when execution exceeds configured VRAM or RAM resource budgets."""
