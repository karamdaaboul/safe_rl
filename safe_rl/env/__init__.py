"""Environment interface (``VecEnv``), the env-id registry and the simulator adapters.

Adapters are imported lazily because each one needs its own optional simulator
(Safety-Gymnasium, CRAX, Brax, mjlab, ManiSkill, MuJoCo Playground).
"""

from __future__ import annotations

import importlib

from .registry import make_env
from .vec_env import VecEnv

_LAZY = {
    "BraxVecEnv": ".brax_vec_env",
    "CraxVecEnv": ".crax_vec_env",
    "ManiSkillVecEnv": ".maniskill_vec_env",
    "MjlabVecEnv": ".mjlab_vec_env",
    "MujocoPlaygroundVecEnv": ".mujoco_playground_vec_env",
    "SafetyGymnasiumVecEnv": ".safety_gymnasium_vec_env",
    # wrappers, re-exported for convenience
    "CLFRewardWrapper": ".wrappers.clf_reward_wrapper",
    "SimplexRTAWrapper": ".wrappers.simplex_rta_wrapper",
    "VisionFeatureWrapper": ".wrappers.vision_feature_wrapper",
}

__all__ = ["VecEnv", "make_env", *sorted(_LAZY)]


def __getattr__(name: str):
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_LAZY[name], __name__), name)
    globals()[name] = value
    return value
