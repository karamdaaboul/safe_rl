"""CRAX adapter: id parsing everywhere; stepping only where ``crax`` is installed.

The stepping tests compile one MJX env (about a minute on a GPU), so they share a module fixture.
"""

from __future__ import annotations

import torch

import pytest

from safe_rl.env.crax_vec_env import parse_crax_env_id
from tests.conftest import has_module


@pytest.mark.parametrize(
    ("env_id", "expected"),
    [
        ("Crax-safe_goal_point-L1", ("safe_goal_point", 1)),
        ("Crax-safe_velocity_ant-L3", ("safe_velocity_ant", 3)),
        ("Crax-safe_reacher", ("safe_reacher", None)),
    ],
)
def test_parse_crax_env_id(env_id, expected):
    assert parse_crax_env_id(env_id) == expected


@pytest.mark.parametrize("env_id", ["safe_goal_point", "Crax-Safe_Goal", "Crax-safe_goal_point-L4"])
def test_parse_crax_env_id_rejects_malformed(env_id):
    with pytest.raises(ValueError):
        parse_crax_env_id(env_id)


needs_crax = pytest.mark.skipif(not has_module("crax"), reason="crax (crax-bench) not installed")
EPISODE = 6


@pytest.fixture(scope="module")
def env():
    from safe_rl.env import make_env

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return make_env(
        "Crax-safe_goal_point-L1",
        num_envs=4,
        device=device,
        cost_limits=[25.0],
        episode_length=EPISODE,
        horizon_feature=True,
        render_mode=None,
        geom_margin=False,
        geom_margin_d_safe=0.2,
    )


@needs_crax
@pytest.mark.slow
def test_crax_step_contract(env):
    obs, extras = env.reset()
    assert obs.shape == (4, env.num_obs)
    assert torch.allclose(obs[:, -1], torch.ones(4, device=obs.device)), "u = 1 at episode start"

    zero = torch.zeros(4, env.num_actions, device=obs.device)
    for t in range(1, EPISODE + 1):
        obs, rewards, dones, extras = env.step(zero)
        assert rewards.shape == (4,) and extras["costs"].shape == (4,)
        assert extras["final_observation"].shape == obs.shape
        if t < EPISODE:
            assert not dones.any()
            assert torch.equal(extras["final_observation"], obs), "no reset: final obs is the returned obs"
            assert torch.allclose(obs[:, -1], torch.full((4,), 1.0 - t / EPISODE, device=obs.device))

    # Episode end: every env timed out, was auto-reset, and logged its totals.
    assert dones.all() and extras["time_outs"].all()
    assert torch.allclose(extras["final_observation"][:, -1], torch.zeros(4, device=obs.device)), "u = 0 at T"
    assert torch.allclose(obs[:, -1], torch.ones(4, device=obs.device)), "u = 1 after reset"
    assert not torch.equal(extras["final_observation"][:, :-1], obs[:, :-1]), "final obs is the pre-reset state"
    assert torch.equal(extras["log"]["length"], torch.full((4,), float(EPISODE), device=obs.device))


@needs_crax
@pytest.mark.slow
def test_crax_random_episode_start_moves_the_time_limit(env):
    env.reset()
    env.episode_length_buf = torch.tensor([0, 2, 4, 5])
    zero = torch.zeros(4, env.num_actions, device=env.device)
    first_done = {}
    for t in range(1, EPISODE + 1):
        _, _, dones, _ = env.step(zero)
        for i in dones.nonzero().flatten().tolist():
            first_done.setdefault(i, t)
    assert first_done == {0: 6, 1: 4, 2: 2, 3: 1}


@needs_crax
@pytest.mark.slow
def test_crax_action_repeat_counts_agent_steps():
    """CRAX's step counter advances by action_repeat; the adapter's clock must count agent steps."""
    from safe_rl.env import make_env

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = make_env(
        "Crax-safe_goal_point-L1",
        num_envs=2,
        device=device,
        cost_limits=[25.0],
        episode_length=EPISODE,
        horizon_feature=True,
        render_mode=None,
        geom_margin=False,
        action_repeat=2,
    )
    assert env.max_episode_length == EPISODE // 2
    env.reset()
    env.episode_length_buf = torch.tensor([0, 2])  # agent steps; env 1 has one decision left
    zero = torch.zeros(2, env.num_actions, device=env.device)
    first_done = {}
    for t in range(1, EPISODE // 2 + 1):
        _, _, dones, _ = env.step(zero)
        for i in dones.nonzero().flatten().tolist():
            first_done.setdefault(i, t)
    assert first_done == {0: 3, 1: 1}


@needs_crax
@pytest.mark.slow
def test_crax_eval_env_is_separate_and_differently_seeded(env):
    obs, _ = env.reset()
    state_before = env._state
    twin = env.eval_env
    assert twin is env.eval_env and twin is not env and twin.eval_env is None
    assert twin.num_envs == 128 and twin.num_obs == env.num_obs and twin.horizon_feature
    assert twin.max_episode_length == env.max_episode_length
    twin_obs, _ = twin.reset()
    twin.step(torch.zeros(twin.num_envs, twin.num_actions, device=twin.device))
    assert env._state is state_before and torch.equal(env.get_observations()[0], obs)
    assert not torch.allclose(twin_obs[: env.num_envs, :-1], obs[:, :-1])


@needs_crax
@pytest.mark.slow
def test_layout_refresh_swaps_the_whole_layout_at_the_next_reset():
    """Without a refresh every reset restores the first layout, with one the layout drawn last.

    Reacher computes its cost from ``info["hazard_positions"]``: those must always be the hazards of
    the simulator state, or a refreshed env is charged for hazards that are no longer there.
    """
    from safe_rl.env import make_env

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = make_env(
        "Crax-safe_reacher-L1", num_envs=4, device=device, episode_length=EPISODE, layout_refresh_steps=4
    )
    hazard_ids = list(env._inner_env.unwrapped._hazard_mocap_ids)

    def layout():
        in_info = env._to_torch(env._state.info["hazard_positions"]).clone()
        in_simulator = env._to_torch(env._state.pipeline_state.mocap_pos).clone()[:, hazard_ids]
        torch.testing.assert_close(in_info, in_simulator)
        return in_info

    env.reset()
    start, actions = layout(), torch.zeros(4, env.num_actions, device=env.device)
    for step in range(1, EPISODE):
        _, _, dones, _ = env.step(actions)
        assert not dones.any()
        torch.testing.assert_close(layout(), start)  # the refresh at step 4 leaves running episodes alone
    obs, _, dones, _ = env.step(actions)
    assert dones.all()
    second = layout()
    assert not torch.isclose(second, start).all(dim=-1).any()
    torch.testing.assert_close(obs, env._to_torch(env._state.info["first_obs"]))
    compiled = env._step_fn._cache_size()
    for _ in range(EPISODE):
        env.step(actions)
    assert not torch.isclose(layout(), second).all(dim=-1).any()
    assert env._step_fn._cache_size() == compiled  # a refresh must not recompile the physics step
