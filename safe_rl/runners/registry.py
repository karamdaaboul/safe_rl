"""Shared algorithm routing and configuration class lookup."""

from __future__ import annotations

import importlib

from safe_rl import algorithms

# SafeSAC inherits SAC; FastSAC and FastTD3 are standalone.
OFF_POLICY_ALGORITHMS = frozenset(
    name
    for name in algorithms.__all__
    if issubclass(getattr(algorithms, name), (algorithms.SAC, algorithms.FastSAC, algorithms.FastTD3))
)

ON_POLICY_TRAINING_TYPES = {
    "PPO": "rl",
    "REPPO": "rl",
    "P3O": "saferl",
    "PPOL_PID": "saferl",
    "CUP": "saferl",
    "PCRPO": "saferl",
    "CPO": "saferl",
    "FPPO": "saferl",
    "FOCOPS": "saferl",
    "SafeREPPO": "saferl",
    "SafeREPPOBudget": "saferl",
    "Distillation": "distillation",
}

# Off-policy algorithms that train cost critics against ``cost_limits``.
SAFE_OFF_POLICY_ALGORITHMS = frozenset({"SafeSAC"})

# Every algorithm that enforces a cost constraint, on- or off-policy.
SAFE_ALGORITHMS = frozenset(
    {name for name, kind in ON_POLICY_TRAINING_TYPES.items() if kind == "saferl"} | SAFE_OFF_POLICY_ALGORITHMS
)


def resolve_auto_gamma(alg_cfg: dict, max_episode_length: int) -> float | None:
    """Replace ``gamma: auto`` in ``alg_cfg`` by the rule ``gamma = 1 - 10 / T`` of the REPPO reference.

    ``T`` is the env's ``max_episode_length`` (1000 steps -> 0.99, 200 -> 0.95). Returns the derived value,
    or ``None`` when ``gamma`` is not ``auto``.
    """
    if alg_cfg.get("gamma") != "auto":
        return None
    horizon = int(max_episode_length)
    if horizon <= 10:
        raise ValueError(f"gamma: auto needs an episode length above 10 steps, got {horizon}")
    alg_cfg["gamma"] = 1.0 - 10.0 / horizon
    return alg_cfg["gamma"]


def resolve_class(module_name: str, class_name: str, kind: str) -> type:
    """Resolve a configured class name without evaluating Python expressions."""
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name, None)
    if isinstance(cls, type):
        return cls
    available = ", ".join(sorted(name for name in module.__all__ if isinstance(getattr(module, name), type)))
    raise ValueError(f"Unknown {kind} class_name {class_name!r}. {module_name} exports: {available}")
