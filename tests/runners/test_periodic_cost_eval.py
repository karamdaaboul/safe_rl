"""Safe-RL periodic evaluation: dedicated env only, first full episodes, no effect on training."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from safe_rl.runners import OnPolicyRunner  # noqa: E402

NUM_OBS, LIMIT = 3, 2.5


class _Env:
    """Env 0 ends after 2 steps, the others after ``T``; every step costs 1 and pays reward 2."""

    num_actions, device, cost_limits = 1, "cpu", [LIMIT]

    def __init__(self, num_envs: int, T: int = 5, twin: bool = True) -> None:
        self.num_envs, self.max_episode_length = num_envs, T
        self.eval_env = _Env(4, T, twin=False) if twin else None
        self.t = torch.zeros(num_envs)
        self.steps = self.resets = 0

    def reset(self):
        self.t.zero_()
        self.resets += 1
        return self.get_observations()

    def get_observations(self):
        return torch.zeros(self.num_envs, NUM_OBS), {"observations": {}}

    def step(self, actions):
        self.steps += 1
        self.t += 1
        horizon = torch.full((self.num_envs,), float(self.max_episode_length))
        horizon[0] = 2.0
        dones = self.t >= horizon
        self.t[dones] = 0.0
        infos = {"observations": {}, "costs": torch.ones(self.num_envs), "time_outs": torch.zeros(self.num_envs)}
        return torch.zeros(self.num_envs, NUM_OBS), torch.full((self.num_envs,), 2.0), dones.float(), infos


class _Writer:
    def __init__(self) -> None:
        self.scalars = {}

    def add_scalar(self, tag, value, step):
        self.scalars[tag] = float(value)


def _runner(env) -> OnPolicyRunner:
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
        "empirical_normalization": True,
        "eval_interval": 1,
    }
    runner = OnPolicyRunner(env, cfg, log_dir=None)
    runner.writer = _Writer()
    return runner


def test_evaluates_first_episodes_on_the_eval_env_and_leaves_training_alone():
    env = _Env(2)
    runner = _runner(env)
    stats_before = {k: v.clone() for k, v in runner.obs_normalizer.state_dict().items()}
    torch.manual_seed(3)
    expected_next = torch.rand(3)
    torch.manual_seed(3)
    assert runner._periodic_eval(7) is None  # the runner keeps its own observation
    torch.testing.assert_close(torch.rand(3), expected_next, rtol=0, atol=0)

    assert env.steps == env.resets == 0
    assert env.eval_env.resets == 2 and env.eval_env.steps == 10  # deterministic and stochastic pass
    for k, v in runner.obs_normalizer.state_dict().items():
        torch.testing.assert_close(v, stats_before[k], rtol=0, atol=0)

    s = runner.writer.scalars
    for suffix in ("", "_ode_100"):
        # One episode per env: costs 2, 5, 5, 5. Counting env 0's later short episodes would lower this.
        assert s[f"eval/cost_mean_0{suffix}"] == pytest.approx(17 / 4)
        assert s[f"eval/episode_return{suffix}"] == pytest.approx(34 / 4)
        assert s[f"eval/episode_length{suffix}"] == pytest.approx(17 / 4)
        assert s[f"eval/budget_exceedance_rate_0{suffix}"] == pytest.approx(0.75)
    assert s["eval/cost_gap_deterministic_minus_stochastic_0"] == pytest.approx(0.0)


def test_without_an_eval_env_nothing_runs(capsys):
    env = _Env(2, twin=False)
    runner = _runner(env)
    runner._periodic_eval(0)
    runner._periodic_eval(1)
    assert env.steps == env.resets == 0 and runner.writer.scalars == {}
    assert capsys.readouterr().out.count("[eval] skipped") == 1
