"""Tier 2B sealed reward oracles, cached environments, actor-critic, and masked PPO."""

from biocrrl.rl.cached_env import (
    CachedRoutingBatchEnv,
    CachedStoppingBatchEnv,
    evaluate_stopping_policy_greedy,
)
from biocrrl.rl.gym_wrapper import SingleStreamStoppingGymEnv
from biocrrl.rl.live_env import LiveStoppingBatchEnv, run_s3_hybrid_coadaptation
from biocrrl.rl.network import (
    CompressedActorCritic,
    DualBackendActorCritic,
    PyTorchActorCritic,
    apply_action_mask_np,
)
from biocrrl.rl.oracle import CleanRewardOracle, compute_prior_balanced_class_weights
from biocrrl.rl.permutation_controls import (
    LabelPermutedDecorator,
    RewardPermutedDecorator,
    build_classification_oracle,
    build_reward_oracle,
    permute_labels,
)
from biocrrl.rl.ppo import ActionMaskedPPO, SMDPForecastBatchEnv, compute_smdp_gae
from biocrrl.rl.routing_controls import (
    compute_arnf,
    compute_trcf,
    evaluate_routing_controls,
    evaluate_routing_policy_greedy,
)
from biocrrl.rl.routing_experts import (
    FittedRegionExpert,
    RegionExpertBank,
    resolve_region_partition,
)
from biocrrl.rl.trajectory_cache import JaggedTrajectoryCache

__all__ = [
    "ActionMaskedPPO",
    "CachedRoutingBatchEnv",
    "CachedStoppingBatchEnv",
    "CleanRewardOracle",
    "CompressedActorCritic",
    "DualBackendActorCritic",
    "FittedRegionExpert",
    "JaggedTrajectoryCache",
    "LabelPermutedDecorator",
    "LiveStoppingBatchEnv",
    "PyTorchActorCritic",
    "RegionExpertBank",
    "RewardPermutedDecorator",
    "SMDPForecastBatchEnv",
    "SingleStreamStoppingGymEnv",
    "apply_action_mask_np",
    "build_classification_oracle",
    "build_reward_oracle",
    "compute_arnf",
    "compute_prior_balanced_class_weights",
    "compute_smdp_gae",
    "compute_trcf",
    "evaluate_routing_controls",
    "evaluate_routing_policy_greedy",
    "evaluate_stopping_policy_greedy",
    "permute_labels",
    "resolve_region_partition",
    "run_s3_hybrid_coadaptation",
]
