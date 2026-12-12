"""Shared algorithm routing and configuration class lookup."""

from __future__ import annotations

import importlib

from safe_rl import algorithms

# All MPO/CVPO variants inherit SAC; FastSAC and FastTD3 are standalone.
OFF_POLICY_ALGORITHMS = frozenset(
    name
    for name in algorithms.__all__
    if issubclass(getattr(algorithms, name), (algorithms.SAC, algorithms.FastSAC, algorithms.FastTD3))
)

ON_POLICY_TRAINING_TYPES = {
    "PPO": "rl",
    "REPPO": "rl",
    "REPPODIME": "rl",
    "P3O": "saferl",
    "PPOL_PID": "saferl",
    "RCPPO": "saferl",
    "CUP": "saferl",
    "PCRPO": "saferl",
    "CPO": "saferl",
    "PCPO": "saferl",
    "FPPO": "saferl",
    "FOCOPS": "saferl",
    "Distillation": "distillation",
}

# Off-policy algorithms that train cost critics against ``cost_limits``.
SAFE_OFF_POLICY_ALGORITHMS = frozenset(
    {"SafeSAC", "CVPO", "CVPOPerState", "FHDCMPO", "FHDCMPODIME", "FHDCMPOPerState"}
)

# Every algorithm that enforces a cost constraint, on- or off-policy.
SAFE_ALGORITHMS = frozenset(
    {name for name, kind in ON_POLICY_TRAINING_TYPES.items() if kind == "saferl"} | SAFE_OFF_POLICY_ALGORITHMS
)


def resolve_class(module_name: str, class_name: str, kind: str) -> type:
    """Resolve a configured class name without evaluating Python expressions."""
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name, None)
    if isinstance(cls, type):
        return cls
    available = ", ".join(sorted(name for name in module.__all__ if isinstance(getattr(module, name), type)))
    raise ValueError(f"Unknown {kind} class_name {class_name!r}. {module_name} exports: {available}")
