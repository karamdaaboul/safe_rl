"""Time-left and budget-left observation columns of the Safe MuJoCo Playground adapter.

``budget_features`` is pure torch and always tested. The stepping tests compile one MJX env and run where
mujoco_playground is installed, like ``test_safe_playground_env.py``.
"""

from __future__ import annotations

import torch

import pytest

from safe_rl.env.wrappers.budget_playground_vec_env import BudgetPlaygroundVecEnv, budget_features
from tests.conftest import has_module

needs_playground = pytest.mark.skipif(not has_module("mujoco_playground"), reason="mujoco_playground not installed")

EPISODE = 5
D = 25.0


def test_budget_features_by_hand():
    steps = torch.tensor([0, 2, 5, 9])
    cost = torch.tensor([0.0, 12.5, 25.0, 80.0])
    feats = budget_features(steps, cost, horizon=10, budget=D)
    torch.testing.assert_close(feats[:, 0], torch.tensor([1.0, 0.8, 0.5, 0.1]))
    # Spent budget is exactly 0 left; more than twice the budget clips at -1.
    torch.testing.assert_close(feats[:, 1], torch.tensor([1.0, 0.5, 0.0, -1.0]))
    assert budget_features(torch.tensor([12]), torch.tensor([0.0]), 10, D)[0, 0] == 0.0  # past the limit: 0


@pytest.mark.parametrize(("horizon", "budget"), [(0, D), (10, 0.0)])
def test_budget_features_reject_non_positive_scales(horizon, budget):
    with pytest.raises(ValueError):
        budget_features(torch.zeros(1), torch.zeros(1), horizon, budget)


def test_augment_appends_to_actor_and_critic_observations():
    feats = torch.tensor([[1.0, 0.5], [0.2, -0.1]])
    obs, observations = BudgetPlaygroundVecEnv._augment(torch.zeros(2, 3), {"critic": torch.ones(2, 4)}, feats)
    assert obs.shape == (2, 5) and observations["critic"].shape == (2, 6)
    torch.testing.assert_close(obs[:, -2:], feats)
    torch.testing.assert_close(observations["critic"][:, -2:], feats)
    obs, observations = BudgetPlaygroundVecEnv._augment(torch.zeros(2, 3), {}, feats)
    assert observations == {}


def _device():
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _make(budget: bool, **kwargs):
    from safe_rl.env import make_env

    extra = {"horizon_feature": True, "budget_feature": True} if budget else {}
    return make_env(
        "SafeMjx-CartpoleSwingup",
        num_envs=4,
        device=_device(),
        seed=3,
        cost_limits=[D],
        cost_rescale_to=D,
        episode_length=EPISODE,
        **extra,
        **kwargs,
    )


@needs_playground
def test_registry_builds_the_budget_env_only_when_asked():
    from safe_rl.env.safe_playground_vec_env import SafePlaygroundVecEnv

    plain, budget = _make(False), _make(True)
    assert type(plain) is SafePlaygroundVecEnv and isinstance(budget, BudgetPlaygroundVecEnv)
    assert budget.num_obs == plain.num_obs + 2 and budget.budget_limit == D
    with pytest.raises(ValueError):
        _make(False, budget_feature=True, horizon_feature=False)


@needs_playground
@pytest.mark.slow
def test_columns_follow_the_clock_and_the_cost_and_leave_the_physics_alone():
    device = _device()
    plain, env = _make(False), _make(True)
    p_obs, _ = plain.reset()
    obs, extras = env.reset()
    torch.testing.assert_close(obs[:, :-2], p_obs)
    torch.testing.assert_close(obs[:, -2:], torch.ones(4, 2, device=device))
    spent = torch.zeros(4, device=device)
    push = torch.ones(4, env.num_actions, device=device)  # the cart leaves +-0.25: cost within the episode
    for t in range(1, EPISODE + 1):
        p_obs, p_rew, p_done, p_extras = plain.step(push)
        obs, rew, done, extras = env.step(push)
        torch.testing.assert_close(obs[:, :-2], p_obs)
        torch.testing.assert_close(rew, p_rew)
        torch.testing.assert_close(extras["costs"], p_extras["costs"])
        assert torch.equal(done, p_done)
        spent += extras["costs"]
        final = extras["final_observation"]
        torch.testing.assert_close(final[:, :-2], p_extras["final_observation"])
        torch.testing.assert_close(final[:, -2], torch.full((4,), (EPISODE - t) / EPISODE, device=device))
        torch.testing.assert_close(final[:, -1], ((D - spent) / D).clamp(-1.0, 1.0))
        if t < EPISODE:
            torch.testing.assert_close(obs[:, -2:], final[:, -2:])  # no reset: next state = this step's end
    assert done.all() and extras["time_outs"].all()
    # Time-out: the final observation has no time left and the episode's budget; the next one starts fresh.
    torch.testing.assert_close(final[:, -2], torch.zeros(4, device=device))
    torch.testing.assert_close(obs[:, -2:], torch.ones(4, 2, device=device))
    torch.testing.assert_close(env.get_observations()[0], obs)
    torch.testing.assert_close(extras["log"]["cost"], spent)


@needs_playground
@pytest.mark.slow
def test_random_episode_start_shows_in_the_time_left():
    env = _make(True)
    env.reset()
    env.episode_length_buf = torch.tensor([0, 1, 2, 3])
    obs, _ = env.get_observations()
    torch.testing.assert_close(obs[:, -2].cpu(), torch.tensor([1.0, 0.8, 0.6, 0.4]))
    torch.testing.assert_close(obs[:, -1].cpu(), torch.ones(4))
