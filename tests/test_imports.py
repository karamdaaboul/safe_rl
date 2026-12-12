from __future__ import annotations

import importlib
import warnings

import pytest

from tests.conftest import has_module

pytest.importorskip("torch")


@pytest.mark.parametrize(
    "module_name",
    [
        "safe_rl",
        "safe_rl.algorithms",
        "safe_rl.env",
        "safe_rl.env.wrappers",
        "safe_rl.extensions",
        "safe_rl.models",
        "safe_rl.modules",
        "safe_rl.runners",
        "safe_rl.storage",
        "safe_rl.utils",
    ],
)
def test_core_package_imports(module_name: str) -> None:
    assert importlib.import_module(module_name) is not None


def test_package_layout_mirrors_rsl_rl() -> None:
    """Models (actor-critics) and modules (building blocks) are separate packages, as in rsl_rl."""
    models = importlib.import_module("safe_rl.models")
    modules = importlib.import_module("safe_rl.modules")
    extensions = importlib.import_module("safe_rl.extensions")
    assert {"ActorCritic", "ActorCriticCost", "SACActorCritic", "SafeSACActorCritic"} <= set(models.__all__)
    assert {"MLP", "EmpiricalNormalization", "RewardNormalization", "SimbaV2"} <= set(modules.__all__)
    assert {"RandomNetworkDistillation", "ReachabilitySafetyFilter", "SafetyGymnasiumCBFFilter"} <= set(
        extensions.__all__
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("safe_rl.envs", "safe_rl.env"),
        ("safe_rl.envs.vec_env", "safe_rl.env.vec_env"),
        ("safe_rl.envs.registry", "safe_rl.env.registry"),
        ("safe_rl.envs.clf_reward_wrapper", "safe_rl.env.wrappers.clf_reward_wrapper"),
        ("safe_rl.networks", "safe_rl.modules"),
        ("safe_rl.networks.mlp", "safe_rl.modules.mlp"),
        ("safe_rl.modules.actor_critic", "safe_rl.models.actor_critic"),
        ("safe_rl.modules.critic", "safe_rl.models.critic"),
        ("safe_rl.modules.normalizer", "safe_rl.modules.normalization"),
        ("safe_rl.modules.rnd", "safe_rl.extensions.rnd"),
        ("safe_rl.common.lambda_controller", "safe_rl.extensions.lambda_controller"),
        ("safe_rl.common.tail_eval", "safe_rl.utils.tail_eval"),
        ("safe_rl.cbf", "safe_rl.extensions"),
        ("safe_rl.filters", "safe_rl.extensions"),
        ("safe_rl.analysis.paper_bench", "safe_rl.utils.paper_bench"),
    ],
)
def test_legacy_module_paths_alias_new_modules(old: str, new: str) -> None:
    """Pre-restructure import paths keep working (other projects still use them)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert importlib.import_module(old) is importlib.import_module(new)


def test_legacy_modules_names_resolve_to_models() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from safe_rl.modules import ActorCritic, EmpiricalNormalization, RandomNetworkDistillation
    from safe_rl.extensions import RandomNetworkDistillation as RND
    from safe_rl.models import ActorCritic as AC
    from safe_rl.modules.normalization import EmpiricalNormalization as EN

    assert ActorCritic is AC and EmpiricalNormalization is EN and RandomNetworkDistillation is RND


def test_unknown_modules_attribute_still_raises() -> None:
    import safe_rl.modules

    with pytest.raises(AttributeError):
        safe_rl.modules.DoesNotExist  # noqa: B018


@pytest.mark.skipif(not has_module("mjlab"), reason="mjlab is optional")
def test_mjlab_wrapper_imports_when_mjlab_is_available() -> None:
    from safe_rl.env import MjlabVecEnv

    assert MjlabVecEnv is not None


@pytest.mark.skipif(not has_module("safety_gymnasium"), reason="safety-gymnasium is optional")
def test_safety_gymnasium_wrapper_imports_when_available() -> None:
    from safe_rl.env import SafetyGymnasiumVecEnv

    assert SafetyGymnasiumVecEnv is not None
