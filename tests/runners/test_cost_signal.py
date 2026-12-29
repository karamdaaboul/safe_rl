"""The on-policy runner's `cost_signal`: which episodic-cost estimate the constraint update sees."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from safe_rl.runners import OnPolicyRunner  # noqa: E402

NUM_ENVS, NUM_OBS, T = 2, 3, 100


class _CostEnv:
    """Env 0 pays cost 1 every step, env 1 never: per-step rate 0.5, episodic cost 0.5 * T."""

    num_envs, num_actions, device, cost_limits, max_episode_length = NUM_ENVS, 1, "cpu", [25.0], T

    def get_observations(self):
        return torch.zeros(NUM_ENVS, NUM_OBS), {"observations": {}}

    def step(self, actions):
        costs = torch.tensor([1.0, 0.0])
        return (
            torch.zeros(NUM_ENVS, NUM_OBS),
            torch.zeros(NUM_ENVS),
            torch.zeros(NUM_ENVS),
            {
                "observations": {},
                "costs": costs,
            },
        )


def _runner(log_dir=None, **runner_cfg) -> OnPolicyRunner:
    small = {"hidden_dims": [8]}
    cfg = {
        "algorithm": {"class_name": "PPOL_PID", "num_learning_epochs": 1, "num_mini_batches": 1},
        "policy": {
            "class_name": "ActorCriticCost",
            "actor_kwargs": small,
            "critic_kwargs": small,
            "cost_critic_kwargs": small,
        },
        "num_steps_per_env": 4,
        "save_interval": 1000,
        "empirical_normalization": False,
        **runner_cfg,
    }
    return OnPolicyRunner(_CostEnv(), cfg, log_dir=None if log_dir is None else str(log_dir))


def _costs_seen_by_update(runner: OnPolicyRunner) -> list:
    seen = []
    runner.alg.update = lambda current_costs=None, iteration=None: seen.append(current_costs) or {}
    runner.learn(1)
    return seen


def test_rollout_rate_is_the_rollout_cost_rate_times_the_episode_length(tmp_path):
    assert _costs_seen_by_update(_runner(tmp_path, cost_signal="rollout_rate")) == [pytest.approx([0.5 * T])]


def test_default_waits_for_finished_episodes(tmp_path):
    # No episode finishes in one 4-step rollout, so the default signal has nothing to report yet.
    assert _costs_seen_by_update(_runner(tmp_path)) == [None]


def test_unknown_cost_signal_is_rejected():
    with pytest.raises(ValueError, match="cost_signal"):
        _runner(cost_signal="critic")


def test_train_script_passes_cost_signal_through_its_runner_whitelist(tmp_path):
    import yaml

    from scripts.train.train_safety_gymnasium import load_train_cfg

    cfg = {"algorithm": {"class_name": "PPOL_PID"}, "policy": {"class_name": "ActorCriticCost"}}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump({**cfg, "runner": {"cost_signal": "rollout_rate"}}))
    assert load_train_cfg(str(path))[0]["cost_signal"] == "rollout_rate"
    path.write_text(yaml.safe_dump(cfg))
    assert load_train_cfg(str(path))[0]["cost_signal"] == "episodes"


class _LumpEnv:
    """Episodes of 3 steps; every other env pays 50 at its last step, so each episode costs 0 or 50."""

    num_envs, num_actions, device, cost_limits, max_episode_length = 4, 2, "cpu", [25.0], 10

    def __init__(self):
        self.t = 0

    def get_observations(self):
        return torch.zeros(4, 3), {"observations": {}}

    def step(self, actions):
        self.t += 1
        done = torch.full((4,), self.t % 3 == 0)
        costs = torch.tensor([50.0, 0.0, 50.0, 0.0]) * done.float()
        return (
            torch.zeros(4, 3),
            torch.zeros(4),
            done,
            {"observations": {}, "costs": costs, "time_outs": torch.zeros(4)},
        )


@pytest.mark.parametrize("signal, expected", [("rollout_episodes", 25.0), ("rollout_rate", 10 * 200 / 24)])
def test_rollout_episodes_cost_signal_averages_this_rollouts_episodes(signal, expected, monkeypatch, tmp_path):
    from safe_rl.runners import OnPolicyRunner

    cfg = {
        "algorithm": {"class_name": "PPOL_PID", "cost_limits": [25.0], "num_learning_epochs": 1, "num_mini_batches": 1},
        "policy": {"class_name": "ActorCriticCost", "actor_hidden_dims": [8], "critic_hidden_dims": [8]},
        "num_steps_per_env": 6, "save_interval": 1000, "empirical_normalization": False, "cost_signal": signal,
    }  # fmt: skip
    runner = OnPolicyRunner(_LumpEnv(), cfg, log_dir=str(tmp_path), device="cpu")
    seen = []
    original = runner.alg.update
    monkeypatch.setattr(runner.alg, "update", lambda **kw: (seen.append(kw["current_costs"]), original(**kw))[1])
    runner.learn(1)
    assert seen[0] == [pytest.approx(expected)]


class _PlainCostEnv(_CostEnv):
    """As _CostEnv, but env 0's cost carries a shaping charge: without it the per-step rate is 0.25."""

    def step(self, actions):
        obs, rew, done, extras = super().step(actions)
        extras["plain_costs"] = torch.tensor([0.5, 0.0])
        return obs, rew, done, extras


def test_rollout_rate_uses_the_plain_costs_when_the_env_publishes_them(tmp_path):
    small = {"hidden_dims": [8]}
    cfg = {
        "algorithm": {"class_name": "PPOL_PID", "num_learning_epochs": 1, "num_mini_batches": 1},
        "policy": {"class_name": "ActorCriticCost", "actor_kwargs": small, "critic_kwargs": small,
                   "cost_critic_kwargs": small},
        "num_steps_per_env": 4, "save_interval": 1000, "empirical_normalization": False, "cost_signal": "rollout_rate",
    }  # fmt: skip
    runner = OnPolicyRunner(_PlainCostEnv(), cfg, log_dir=str(tmp_path))
    stored = []
    original = runner.alg.update

    def update(current_costs=None, iteration=None):
        stored.append(runner.alg.storage.costs.clone())
        return original(current_costs=current_costs, iteration=iteration)

    seen = []
    runner.alg.update = lambda current_costs=None, iteration=None: seen.append(current_costs) or update(current_costs)
    runner.learn(1)
    assert seen == [pytest.approx([0.25 * T])]
    assert float(stored[0][:, 0].sum()) == pytest.approx(4.0)  # the critic still learns the charged costs
