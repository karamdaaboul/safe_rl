"""OnPolicyRunner.save / load carry the reward normaliser of the REPPO family."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from safe_rl.runners import OnPolicyRunner  # noqa: E402

NUM_ENVS, NUM_OBS = 3, 4


class _Env:
    num_envs, num_actions, device, cost_limits, max_episode_length = NUM_ENVS, 2, "cpu", None, 50

    def get_observations(self):
        return torch.zeros(NUM_ENVS, NUM_OBS), {"observations": {}}

    def step(self, actions):
        obs = torch.randn(NUM_ENVS, NUM_OBS)
        rewards = 5.0 + torch.randn(NUM_ENVS)
        return obs, rewards, torch.zeros(NUM_ENVS), {"observations": {}, "time_outs": torch.zeros(NUM_ENVS)}


def _runner(algorithm: str, log_dir=None) -> OnPolicyRunner:
    policy = {
        "REPPO": {
            "class_name": "REPPOActorCritic",
            "actor_kwargs": {"hidden_dims": [8]},
            "critic_type": "standard",
            "critic_kwargs": {"hidden_dims": [8]},
        },
    }[algorithm]
    cfg = {
        "algorithm": {
            "class_name": algorithm,
            "num_learning_epochs": 1,
            "num_mini_batches": 1,
            "reward_normalization": True,
        },
        "policy": policy,
        "num_steps_per_env": 20,
        "save_interval": 1000,
        "empirical_normalization": False,
    }
    return OnPolicyRunner(_Env(), cfg, log_dir=None if log_dir is None else str(log_dir))


@pytest.mark.parametrize("algorithm", ["REPPO"])
def test_saved_checkpoint_restores_the_reward_scale(tmp_path, algorithm):
    torch.manual_seed(0)
    runner = _runner(algorithm, tmp_path)
    runner.learn(2)
    runner.save(str(tmp_path / "model.pt"))
    trained = runner.alg.reward_normalizer

    fresh = _runner(algorithm)
    assert fresh.alg.reward_normalizer.denominator() != trained.denominator()
    fresh.load(str(tmp_path / "model.pt"))
    for name, value in trained.state_dict().items():
        assert torch.equal(value, fresh.alg.reward_normalizer.state_dict()[name]), name
