"""Building blocks for neural models: networks, normalizers and action-bound helpers."""

from .map_encoder import MapAttentionEncoder, build_obs_encoder
from .memory import Memory
from .mlp import MLP
from .normalization import EmpiricalDiscountedVariationNormalization, EmpiricalNormalization
from .reward_normalization import RewardNormalization
from .simba import HyperDense, HyperEmbedder, HyperLERPBlock, HyperMLP, HyperPredictor, Scaler, SimbaV2, l2normalize

__all__ = [
    "MLP",
    "EmpiricalDiscountedVariationNormalization",
    "EmpiricalNormalization",
    "HyperDense",
    "HyperEmbedder",
    "HyperLERPBlock",
    "HyperMLP",
    "HyperPredictor",
    "MapAttentionEncoder",
    "Memory",
    "RewardNormalization",
    "Scaler",
    "SimbaV2",
    "build_obs_encoder",
    "l2normalize",
]


def __getattr__(name: str):
    # Before the rsl_rl-style split, ``safe_rl.modules`` held the actor-critics (now ``safe_rl.models``)
    # and RND (now ``safe_rl.extensions``). Keep ``from safe_rl.modules import ActorCritic`` working.
    from safe_rl._compat import legacy_modules_attr

    return legacy_modules_attr(name)
