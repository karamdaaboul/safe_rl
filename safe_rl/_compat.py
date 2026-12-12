"""Backward-compatible import paths from before the rsl_rl-style package layout.

The package was reorganised to mirror rsl_rl:

=============================  ===========================================
old import path                new import path
=============================  ===========================================
``safe_rl.modules`` (models)   ``safe_rl.models``
``safe_rl.networks``           ``safe_rl.modules``
``safe_rl.envs``               ``safe_rl.env`` (wrappers in ``safe_rl.env.wrappers``)
``safe_rl.common``             ``safe_rl.extensions`` (``tail_eval`` in ``safe_rl.utils``)
``safe_rl.cbf``                ``safe_rl.extensions`` / ``safe_rl.env.wrappers``
``safe_rl.filters``            ``safe_rl.extensions``
``safe_rl.analysis``           ``safe_rl.utils``
=============================  ===========================================

Code outside this repository (and old notebooks) still uses the old paths, so a meta-path finder
aliases every old module name to its new module object. New code should use the new paths; this
file can be deleted once nothing imports the old ones.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

_MODELS = (
    "actor",
    "critic",
    "actor_critic",
    "actor_critic_cost",
    "actor_critic_reach_q",
    "actor_critic_recurrent",
    "dime_actor_critic",
    "lambda_head",
    "mpo_dime_actor_critic",
    "reppo_actor_critic",
    "sac_actor_critic",
    "safe_actor_critic",
    "safe_mpo_dime_actor_critic",
    "safe_sac_actor_critic",
    "stochastic_actor_critic_base",
    "student_teacher",
    "student_teacher_recurrent",
    "td3_actor_critic",
)
_ENV_WRAPPERS = (
    "clf_reward_wrapper",
    "geom_margin_wrapper",
    "horizon_augmented_vec_env",
    "simplex_rta_wrapper",
    "vision_feature_wrapper",
)

# Exact old module name -> new module name. Longer names win over their prefixes.
ALIASES: dict[str, str] = {
    **{f"safe_rl.modules.{m}": f"safe_rl.models.{m}" for m in _MODELS},
    "safe_rl.modules.normalizer": "safe_rl.modules.normalization",
    "safe_rl.modules.rnd": "safe_rl.extensions.rnd",
    "safe_rl.networks": "safe_rl.modules",
    **{f"safe_rl.envs.{w}": f"safe_rl.env.wrappers.{w}" for w in _ENV_WRAPPERS},
    "safe_rl.envs": "safe_rl.env",
    "safe_rl.common.tail_eval": "safe_rl.utils.tail_eval",
    "safe_rl.common": "safe_rl.extensions",
    "safe_rl.cbf.sg_state_wrapper": "safe_rl.env.wrappers.sg_state_wrapper",
    "safe_rl.cbf": "safe_rl.extensions",
    "safe_rl.filters": "safe_rl.extensions",
    "safe_rl.analysis": "safe_rl.utils",
}

# Names that ``from safe_rl.modules import X`` resolved to before the split.
_LEGACY_MODULES_NAMES = {"RandomNetworkDistillation": "safe_rl.extensions"}


def resolve_alias(fullname: str) -> str | None:
    """New module name for an old one, or ``None`` if ``fullname`` is not a legacy path."""
    parts = fullname.split(".")
    for i in range(len(parts), 1, -1):
        prefix = ".".join(parts[:i])
        if prefix in ALIASES:
            return ".".join([ALIASES[prefix], *parts[i:]])
    return None


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str) -> None:
        self.target = target

    def create_module(self, spec):
        return importlib.import_module(self.target)

    def exec_module(self, module) -> None:  # the target module is already initialised
        pass


class _LegacyPathFinder(importlib.abc.MetaPathFinder):
    """Serve old module names with the already-imported new module objects."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("safe_rl."):
            return None
        new = resolve_alias(fullname)
        if new is None or new == fullname:
            return None
        warnings.warn(f"{fullname} moved to {new}; the old path is deprecated", DeprecationWarning, stacklevel=2)
        return importlib.util.spec_from_loader(fullname, _AliasLoader(new))


def install() -> None:
    # First in line: every aliased name is one that no longer exists in this package, so the finder
    # can never shadow a real module, and it must win over finders that would serve a stale copy
    # (e.g. another checkout's editable install).
    if not any(isinstance(f, _LegacyPathFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _LegacyPathFinder())


def legacy_modules_attr(name: str):
    """``safe_rl.modules.<Name>`` for names that lived there before the split."""
    target = _LEGACY_MODULES_NAMES.get(name, "safe_rl.models")
    module = importlib.import_module(target)
    if name.startswith("__") or not hasattr(module, name):
        raise AttributeError(f"module 'safe_rl.modules' has no attribute {name!r}")
    warnings.warn(f"safe_rl.modules.{name} moved to {target}.{name}", DeprecationWarning, stacklevel=3)
    return getattr(module, name)
