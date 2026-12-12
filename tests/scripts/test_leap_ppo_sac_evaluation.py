"""Regression checks for PPO/SAC evaluation in the LEAP seed campaign."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


spec = importlib.util.spec_from_file_location(
    "leap_ppo_sac_additional_seeds",
    Path(__file__).resolve().parents[2] / "scripts/queue/leap_ppo_sac_additional_seeds.py",
)
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


class PPOPolicy:
    def act(self, observations):
        self._entropy = torch.full((observations.shape[0],), 2.0)
        return torch.ones(observations.shape[0], 1)

    def act_inference(self, observations):
        return torch.zeros(observations.shape[0], 1)

    @property
    def entropy(self):
        return self._entropy


class SACPolicy:
    def sample_with_log_prob(self, observations):
        actions = torch.ones(observations.shape[0], 1)
        log_probability = torch.full((observations.shape[0], 1), -3.0)
        return actions, log_probability

    def act(self, observations):
        return self.sample_with_log_prob(observations)[0]

    def act_inference(self, observations):
        return torch.zeros(observations.shape[0], 1)


class Runner:
    def __init__(self, policy):
        self.alg = SimpleNamespace(policy=policy)

    def eval_mode(self):
        pass

    def get_inference_policy(self):
        return self.alg.policy.act_inference


class OneStepEnvironment:
    num_envs = 2
    max_episode_length = 1
    device = torch.device("cpu")

    def __init__(self):
        metrics = {"reward/angvel": torch.ones(self.num_envs)}
        self._inner = SimpleNamespace(env_state=SimpleNamespace(metrics=metrics))

    def reset(self):
        return torch.zeros(self.num_envs, 3), {}

    def step(self, actions):
        assert actions.shape == (self.num_envs, 1)
        observations = torch.zeros(self.num_envs, 3)
        rewards = torch.ones(self.num_envs)
        dones = torch.ones(self.num_envs, dtype=torch.bool)
        return observations, rewards, dones, {"time_outs": dones.clone()}


@pytest.mark.parametrize(
    ("algorithm", "policy", "expected_entropy"),
    [("ppo", PPOPolicy(), 2.0), ("sac_corrected", SACPolicy(), 3.0)],
)
@pytest.mark.parametrize("mode", ["deterministic", "stochastic"])
def test_evaluate_supports_on_and_off_policy_actors(algorithm, policy, expected_entropy, mode):
    result = campaign.evaluate(Runner(policy), OneStepEnvironment(), mode, algorithm)

    assert result["episodes_collected"] == 2
    assert result["mean_reward"] == pytest.approx(1.0)
    assert result["mean_length"] == pytest.approx(1.0)
    assert result["drop_rate"] == pytest.approx(0.0)
    assert result["mean_rotation_radians"] == pytest.approx(0.05)
    assert result["mean_action_entropy"] == pytest.approx(expected_entropy)
