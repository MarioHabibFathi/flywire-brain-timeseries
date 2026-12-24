"""Tier 2C polymorphic strategy implementations and registry factories."""

from biocrrl.strategies.factory import (
    ClassificationStrategyFactory,
    ForecastingStrategyFactory,
)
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

__all__ = [
    "ClassificationStrategyFactory",
    "ForecastingStrategyFactory",
    "S1SMDPForecastingStrategy",
    "S1StoppingClassificationStrategy",
    "S2PlasticClassificationStrategy",
    "S2PlasticForecastingStrategy",
    "S3HybridClassificationStrategy",
    "S3HybridForecastingStrategy",
    "S4AForecastingStrategy",
    "S4BClassificationStrategy",
    "S5RoutingClassificationStrategy",
    "S5RoutingForecastingStrategy",
    "StaticClassificationStrategy",
    "StaticForecastingStrategy",
]
