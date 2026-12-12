"""FPPO corrector: limits, KL cap, and the episodic-budget rescale."""

from __future__ import annotations

import torch

import pytest

from safe_rl.algorithms import FPPO
from safe_rl.models import ActorCriticCost

NUM_ENVS, STEPS, NUM_OBS, NUM_ACT = 8, 16, 4, 2


def _make_fppo(**kwargs) -> FPPO:
    torch.manual_seed(0)
    small = {"hidden_dims": [16]}
    policy = ActorCriticCost(
        NUM_OBS, NUM_OBS, NUM_ACT, num_costs=1, actor_kwargs=small, critic_kwargs=small, cost_critic_kwargs=small
    )
    alg = FPPO(policy, num_learning_epochs=2, num_mini_batches=2, cost_limits=[25.0], **kwargs)
    alg.init_storage("saferl", NUM_ENVS, STEPS, [NUM_OBS], [NUM_OBS], [NUM_ACT])
    for _ in range(STEPS):
        obs = torch.randn(NUM_ENVS, NUM_OBS)
        alg.act(obs, obs)
        alg.process_env_step(torch.randn(NUM_ENVS), torch.rand(NUM_ENVS), torch.zeros(NUM_ENVS), {})
    last = torch.randn(NUM_ENVS, NUM_OBS)
    alg.compute_returns(last)
    alg.compute_cost_returns(last)
    return alg


@pytest.mark.parametrize("horizon, expected", [(None, 5.0), (1000, 0.005)])
def test_corrector_slack_is_per_step_when_a_horizon_is_set(horizon, expected):
    """The QP compares g^T dtheta (per-step surrogate) with the slack: (d - J_c) / T once T is given."""
    alg = _make_fppo(corrector_budget_horizon=horizon, adaptive_constraint_curriculum=False)
    torch.testing.assert_close(alg._corrector_slack([20.0]), torch.tensor([expected]))


def test_cost_advantages_keep_their_raw_scale():
    """The slack rescale assumes mean-centred, not std-normalised, cost advantages."""
    alg = _make_fppo()
    raw = alg.storage.cost_returns - alg.storage.cost_values
    torch.testing.assert_close(alg.storage.cost_advantages, raw - raw.mean())


@pytest.mark.parametrize("horizon", [None, 1000])
def test_update_runs_with_and_without_budget_rescale(horizon):
    alg = _make_fppo(corrector_budget_horizon=horizon, adaptive_constraint_curriculum=False)
    # Over budget, so the corrector is asked to act.
    out = alg.update(current_costs=[40.0], iteration=0)
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in out.values() if isinstance(v, (int, float)))
