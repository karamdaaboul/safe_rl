"""Composable environment wrappers. Each is imported lazily: several need optional simulators."""

from __future__ import annotations

import importlib

_WRAPPERS = {
    "BudgetPlaygroundVecEnv": ".budget_playground_vec_env",
    "CLFRewardWrapper": ".clf_reward_wrapper",
    "GeometricMarginWrapper": ".geom_margin_wrapper",
    "HorizonAugmentedVecEnv": ".horizon_augmented_vec_env",
    "ROAObsWrapper": ".roa_obs_wrapper",
    "SGCBFStateWrapper": ".sg_state_wrapper",
    "SimplexRTAWrapper": ".simplex_rta_wrapper",
    "VisionFeatureWrapper": ".vision_feature_wrapper",
}

__all__ = sorted(_WRAPPERS)


def __getattr__(name: str):
    if name not in _WRAPPERS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_WRAPPERS[name], __name__), name)
    globals()[name] = value
    return value
