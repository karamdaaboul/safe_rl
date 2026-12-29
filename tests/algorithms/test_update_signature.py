"""Every safe on-policy algorithm accepts what ``OnPolicyRunner`` passes to ``update``.

The runner calls ``alg.update(current_costs=..., iteration=...)`` for every "saferl" algorithm;
FOCOPS and PCRPO once lacked ``iteration`` and crashed on the first update.
"""

from __future__ import annotations

import inspect

import pytest

from safe_rl import algorithms
from safe_rl.runners.registry import ON_POLICY_TRAINING_TYPES

SAFE_ON_POLICY = sorted(name for name, kind in ON_POLICY_TRAINING_TYPES.items() if kind == "saferl")


@pytest.mark.parametrize("name", SAFE_ON_POLICY)
def test_update_accepts_runner_keywords(name):
    signature = inspect.signature(getattr(algorithms, name).update)
    signature.bind(object(), current_costs=[1.0], iteration=0)


def _small_safe_policy_and_kwargs(name):
    """Every saferl algorithm takes ActorCriticCost, except the Safe-REPPO family (action-value cost critics)."""
    if name in ("SafeREPPO", "SafeREPPOBudget"):
        from safe_rl.models import SafeREPPOActorCritic

        critic = {"num_atoms": 11, "v_min": -1.0, "v_max": 1.0, "hidden_dim": 8}
        policy = SafeREPPOActorCritic(
            4, 4, 2, num_costs=1, squash="tanh", actor_kwargs={"hidden_dims": [8]}, critic_kwargs=critic
        )
        kwargs = {"max_episode_length": 100}
        if name == "SafeREPPOBudget":
            kwargs["constraint_mode"] = "lagrangian"  # the class prices the budget with the multiplier: required
        return policy, kwargs
    from safe_rl.models import ActorCriticCost

    small = {"hidden_dims": [8]}
    policy = ActorCriticCost(4, 4, 2, num_costs=1, actor_kwargs=small, critic_kwargs=small, cost_critic_kwargs=small)
    return policy, {}


@pytest.mark.parametrize("name", SAFE_ON_POLICY)
def test_algorithm_exposes_what_the_runner_checkpoints(name):
    """``OnPolicyRunner.save`` reads ``alg.optimizer.state_dict()`` (PCRPO once had none)."""
    policy, kwargs = _small_safe_policy_and_kwargs(name)
    alg = getattr(algorithms, name)(policy, cost_limits=[25.0], **kwargs)
    assert isinstance(alg.optimizer.state_dict(), dict)


def test_fppo_without_curriculum_projects_onto_the_real_budget():
    """With the curriculum off nothing tightens the relaxed 2x start, so FPPO must begin at ``cost_limits``."""
    from safe_rl.models import ActorCriticCost

    small = {"hidden_dims": [8]}
    policy = ActorCriticCost(4, 4, 2, num_costs=1, actor_kwargs=small, critic_kwargs=small, cost_critic_kwargs=small)
    assert algorithms.FPPO(policy, cost_limits=[25.0], adaptive_constraint_curriculum=False)._effective_limits == [25.0]
    assert algorithms.FPPO(policy, cost_limits=[25.0])._effective_limits == [50.0]
    # The corrector's line-search KL defaults to the predictor's hard limit and can be set on its own.
    assert algorithms.FPPO(policy, cost_limits=[25.0]).corrector_kl_limit == 0.05
    assert algorithms.FPPO(policy, cost_limits=[25.0], corrector_kl_limit=0.02).corrector_kl_limit == 0.02
