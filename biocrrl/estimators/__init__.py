"""Tier 3A drop-in scikit-learn>=1.4 estimators and platform adapters."""

from biocrrl.estimators.base import BaseBioCRRL
from biocrrl.estimators.classifier import BioCRRLClassifier
from biocrrl.estimators.forecaster import BioCRRLForecaster
from biocrrl.estimators.platform_adapter import (
    CLASSIFIER_CAPABILITIES,
    FORECASTER_CAPABILITIES,
    UIProgressObserver,
    get_classifier_search_space,
    get_forecaster_search_space,
)

__all__ = [
    "CLASSIFIER_CAPABILITIES",
    "FORECASTER_CAPABILITIES",
    "BaseBioCRRL",
    "BioCRRLClassifier",
    "BioCRRLForecaster",
    "UIProgressObserver",
    "get_classifier_search_space",
    "get_forecaster_search_space",
]
