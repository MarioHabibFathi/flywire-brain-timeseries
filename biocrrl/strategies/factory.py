"""Polymorphic registry factories for classification and forecasting strategies (Law 2)."""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

from biocrrl.core.config import BioCRRLConfig
from biocrrl.core.protocols import ClassificationStrategy, ForecastingStrategy
from biocrrl.strategies.s1_active_rl import (
    S1SMDPForecastingStrategy,
    S1StoppingClassificationStrategy,
)
from biocrrl.strategies.s2_plasticity import (
    S2PlasticClassificationStrategy,
    S2PlasticForecastingStrategy,
)
from biocrrl.strategies.s3_hybrid import (
    S3HybridClassificationStrategy,
    S3HybridForecastingStrategy,
)
from biocrrl.strategies.s4_feedback import (
    S4AForecastingStrategy,
    S4BClassificationStrategy,
)
from biocrrl.strategies.s5_routing import (
    S5RoutingClassificationStrategy,
    S5RoutingForecastingStrategy,
)
from biocrrl.strategies.static_ridge import (
    StaticClassificationStrategy,
    StaticForecastingStrategy,
)

ClassificationStrategyBuilder = Callable[[BioCRRLConfig], ClassificationStrategy]
ForecastingStrategyBuilder = Callable[[BioCRRLConfig], ForecastingStrategy]


class ClassificationStrategyFactory:
    """Dictionary-backed polymorphic factory for ClassificationStrategy implementations."""

    _REGISTRY: ClassVar[dict[str, ClassificationStrategyBuilder]] = {
        "static_ridge": StaticClassificationStrategy,
        "s1_active_rl": S1StoppingClassificationStrategy,
        "s2_plasticity": S2PlasticClassificationStrategy,
        "s3_hybrid": S3HybridClassificationStrategy,
        "s4_feedback": S4BClassificationStrategy,
        "s5_routing": S5RoutingClassificationStrategy,
    }

    @classmethod
    def register(
        cls,
        name: str,
        builder: ClassificationStrategyBuilder,
        *,
        overwrite: bool = True,
    ) -> None:
        """Register a classification strategy builder under its canonical strategy name."""
        if not overwrite and name in cls._REGISTRY:
            raise ValueError(f"Classification strategy {name!r} is already registered.")
        cls._REGISTRY[name] = builder

    @classmethod
    def available(cls) -> tuple[str, ...]:
        """Return registered classification strategy names."""
        return tuple(sorted(cls._REGISTRY))

    @classmethod
    def create(cls, cfg: BioCRRLConfig) -> ClassificationStrategy:
        """Instantiate the configured ClassificationStrategy."""
        key = cfg.strategy.name
        builder = cls._REGISTRY.get(key)
        if builder is None:
            raise ValueError(
                f"Unknown classification strategy {key!r}; registered: {cls.available()}."
            )
        return builder(cfg)


class ForecastingStrategyFactory:
    """Dictionary-backed polymorphic factory for ForecastingStrategy implementations."""

    _REGISTRY: ClassVar[dict[str, ForecastingStrategyBuilder]] = {
        "static_ridge": StaticForecastingStrategy,
        "s1_active_rl": S1SMDPForecastingStrategy,
        "s2_plasticity": S2PlasticForecastingStrategy,
        "s3_hybrid": S3HybridForecastingStrategy,
        "s4_feedback": S4AForecastingStrategy,
        "s5_routing": S5RoutingForecastingStrategy,
    }

    @classmethod
    def register(
        cls,
        name: str,
        builder: ForecastingStrategyBuilder,
        *,
        overwrite: bool = True,
    ) -> None:
        """Register a forecasting strategy builder under its canonical strategy name."""
        if not overwrite and name in cls._REGISTRY:
            raise ValueError(f"Forecasting strategy {name!r} is already registered.")
        cls._REGISTRY[name] = builder

    @classmethod
    def available(cls) -> tuple[str, ...]:
        """Return registered forecasting strategy names."""
        return tuple(sorted(cls._REGISTRY))

    @classmethod
    def create(cls, cfg: BioCRRLConfig) -> ForecastingStrategy:
        """Instantiate the configured ForecastingStrategy."""
        key = cfg.strategy.name
        builder = cls._REGISTRY.get(key)
        if builder is None:
            raise ValueError(
                f"Unknown forecasting strategy {key!r}; registered: {cls.available()}."
            )
        return builder(cfg)
