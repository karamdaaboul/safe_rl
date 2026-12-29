"""SafeBudgetVecEnv: cost rescaling, the early-end charge, the time/budget columns (pre-reset values on final
observations) and the per-episode logs, on a hand-driven env with known costs and episode ends."""

from __future__ import annotations

import pytest
import torch

from safe_rl.env.wrappers.safe_budget_vec_env import SafeBudgetVecEnv


class ToyEnv:
    """3 envs, 4-step episodes; per-step cost 1 in env 0, 0 in env 1, 3 in env 2; env 2 falls once, at its 2nd step."""

    num_envs, num_actions, num_obs, num_privileged_obs, max_episode_length = 3, 1, 2, 3, 4
    device = "cpu"
    step_dt = 0.02

    def __init__(self):
        self.episode_length_buf = torch.zeros(3, dtype=torch.long)
        self.fell = torch.zeros(3, dtype=torch.bool)

    def _obs(self):
        return torch.zeros(3, 2), {"observations": {"critic": torch.ones(3, 3)}}

    def reset(self):
        self.episode_length_buf.zero_()
        return self._obs()

    def get_observations(self):
        return self._obs()

    def step(self, actions):
        self.episode_length_buf += 1
        steps = self.episode_length_buf.clone()
        costs = torch.tensor([1.0, 0.0, 3.0])
        time_outs = (steps >= 4).float()
        fall = torch.tensor([False, False, True]) & (steps == 2) & ~self.fell  # only in its first episode
        self.fell |= fall
        dones = (time_outs > 0) | fall
        terms = torch.stack([costs > 0, torch.zeros(3, dtype=torch.bool)], dim=1).float()
        obs, extras = self._obs()
        extras.update(
            costs=costs.view(3, 1)[:, 0],
            time_outs=time_outs * (~fall).float(),
            cost_terms=terms,
            final_observation=torch.full((3, 2), 7.0),
            final_critic_observation=torch.full((3, 3), 7.0),
            log={"Metrics/x": torch.tensor(0.5)},
        )
        self.episode_length_buf[dones] = 0
        return obs, torch.zeros(3), dones.float(), extras


def test_rescale_charge_features_and_logs():
    env = SafeBudgetVecEnv(
        ToyEnv(),
        budget=4.0,
        cost_rescale_to=2.0,
        horizon_feature=True,
        budget_feature=True,
        early_end_cost=True,
        cost_term_names=("speed", "other"),
    )
    assert env.cost_limits == [2.0] and env.cost_scale == 0.5
    assert env.num_obs == 4 and env.num_privileged_obs == 5
    obs, extras = env.reset()
    assert obs[:, -2:].tolist() == [[1.0, 1.0]] * 3 and extras["observations"]["critic"].shape == (3, 5)
    a = torch.zeros(3, 1)
    obs, _, dones, ex = env.step(a)  # step 1: env 0 spent 1 of 4 native (0.5 of 2), env 2 spent 3 of 4
    assert ex["costs"].tolist() == [0.5, 0.0, 1.5] and not bool(dones.any())
    assert obs[:, -2].tolist() == [0.75] * 3  # time left 3/4
    assert obs[:, -1].tolist() == pytest.approx([0.75, 1.0, 0.25])  # budget left
    obs, _, dones, ex = env.step(a)  # step 2: env 2 falls -> charged up to the whole budget (2.0)
    assert dones.tolist() == [0.0, 0.0, 1.0]
    assert ex["plain_costs"].tolist() == [0.5, 0.0, 1.5] and ex["costs"].tolist() == [0.5, 0.0, 2.0]
    assert ex["log"]["ended_early"].tolist() == [1.0]
    assert ex["log"]["cost_native"].tolist() == [7.0]  # (1.5 + 2.0) / 0.5: the charged episode cost
    assert ex["log"]["cost_plain_native"].tolist() == [6.0]  # 3 + 3 native unsafe steps
    assert ex["log"]["cost_term_speed"].tolist() == [2.0] and "Metrics/x" in ex["log"]
    assert ex["final_observation"][2, -2:].tolist() == pytest.approx([0.5, -0.75])  # pre-reset: 2/4 left, 2-3.5
    assert ex["final_critic_observation"].shape == (3, 5)
    assert obs[2, -2:].tolist() == [1.0, 1.0]  # env 2 restarted
    env.step(a)
    obs, _, dones, ex = env.step(a)  # step 4: envs 0 and 1 time out (not charged)
    assert dones.tolist() == [1.0, 1.0, 0.0]
    assert ex["log"]["ended_early"].tolist() == [0.0, 0.0]
    assert ex["log"]["cost_native"].tolist() == [4.0, 0.0]  # 4 unsafe steps = the budget, not above it
    assert ex["final_observation"][0, -2:].tolist() == pytest.approx([0.0, 0.0])  # no time and no budget left


def test_without_features_or_charge_it_only_rescales():
    env = SafeBudgetVecEnv(ToyEnv(), budget=4.0)
    assert env.num_obs == 2 and env.cost_scale == 1.0
    env.reset()
    env.step(torch.zeros(3, 1))
    obs, _, _, ex = env.step(torch.zeros(3, 1))
    assert obs.shape == (3, 2) and ex["costs"].tolist() == [1.0, 0.0, 3.0] and "plain_costs" not in ex
    assert ex["final_observation"].shape == (3, 2)


def test_episode_length_writes_reach_the_inner_env_and_the_features():
    inner = ToyEnv()
    env = SafeBudgetVecEnv(inner, budget=4.0, horizon_feature=True, budget_feature=True)
    env.reset()
    env.episode_length_buf = torch.tensor([0, 1, 3])  # the runner's random episode start
    assert inner.episode_length_buf.tolist() == [0, 1, 3]
    obs, _ = env.get_observations()
    assert obs[:, -2].tolist() == [1.0, 0.75, 0.25]
    with pytest.raises(ValueError):
        SafeBudgetVecEnv(ToyEnv(), budget=4.0, horizon_feature=True, budget_feature=False)


def test_an_env_without_num_obs_gets_it_from_its_observations():
    class NoNumObs(ToyEnv):  # MjlabVecEnv exposes no num_obs / num_privileged_obs
        num_obs = None
        num_privileged_obs = None

    env = SafeBudgetVecEnv(NoNumObs(), budget=6.0, cost_rescale_to=25.0)
    assert env.num_obs == 2 and env.num_privileged_obs == 0 and env.cost_limits == [25.0]
    env.reset()
    _, _, _, ex = env.step(torch.zeros(3, 1))
    assert ex["costs"].tolist() == pytest.approx([25.0 / 6.0, 0.0, 12.5])


def test_the_fall_charge_reaches_the_costs_but_not_the_plain_costs_the_pid_reads():
    class NoNumObs(ToyEnv):
        num_obs = None
        num_privileged_obs = None

    env = SafeBudgetVecEnv(NoNumObs(), budget=6.0, cost_rescale_to=25.0, early_end_cost=True)
    env.reset()
    env.step(torch.zeros(3, 1))
    _, _, dones, ex = env.step(torch.zeros(3, 1))  # env 2 falls: its step cost is raised to the whole budget
    assert dones.tolist() == [0.0, 0.0, 1.0]
    assert ex["costs"].tolist() == pytest.approx([25.0 / 6.0, 0.0, 25.0])
    assert ex["plain_costs"].tolist() == pytest.approx([25.0 / 6.0, 0.0, 12.5])


def test_falls_get_their_own_cost_channel_with_a_zero_target():
    env = SafeBudgetVecEnv(ToyEnv(), budget=6.0, cost_rescale_to=25.0, fall_cost=25.0)
    assert env.cost_limits == [25.0, 0.0] and env.cost_scale_refs == [25.0, 250.0]
    env.reset()
    _, _, _, ex = env.step(torch.zeros(3, 1))
    assert ex["costs"].shape == (3, 2) and ex["costs"][:, 1].tolist() == [0.0, 0.0, 0.0]
    _, _, dones, ex = env.step(torch.zeros(3, 1))  # env 2 falls
    assert dones.tolist() == [0.0, 0.0, 1.0]
    assert ex["costs"][:, 0].tolist() == pytest.approx([25.0 / 6.0, 0.0, 12.5])  # step cost unchanged (no charge)
    assert ex["costs"][:, 1].tolist() == [0.0, 0.0, 25.0] and "plain_costs" not in ex
    env.step(torch.zeros(3, 1))
    _, _, dones, ex = env.step(torch.zeros(3, 1))  # envs 0 and 1 time out: not falls
    assert dones[:2].tolist() == [1.0, 1.0] and ex["costs"][:2, 1].tolist() == [0.0, 0.0]


def test_the_fall_channel_replaces_the_early_end_charge():
    with pytest.raises(ValueError, match="replaces early_end_cost"):
        SafeBudgetVecEnv(ToyEnv(), budget=6.0, fall_cost=25.0, early_end_cost=True)
    with pytest.raises(ValueError, match="must be positive"):
        SafeBudgetVecEnv(ToyEnv(), budget=6.0, fall_cost=0.0)
