"""Safe MuJoCo Playground tasks: id parsing everywhere; costs and stepping where playground is installed.

The cost checks call each wrapper's ``cost`` on hand-made joint states, so they need no physics
compile. The stepping test compiles one MJX env (under a minute on a GPU) and is marked slow.
"""

from __future__ import annotations

import torch
from types import SimpleNamespace

import pytest

from safe_rl.env.safe_playground_vec_env import parse_safe_playground_env_id
from tests.conftest import has_module

needs_playground = pytest.mark.skipif(not has_module("mujoco_playground"), reason="mujoco_playground not installed")


def test_parse_safe_playground_env_id():
    assert parse_safe_playground_env_id("SafeMjx-WalkerRun") == "WalkerRun"


@pytest.mark.parametrize("env_id", ["WalkerRun", "Mjx-WalkerRun", "SafeMjx-"])
def test_parse_safe_playground_env_id_rejects_malformed(env_id):
    with pytest.raises(ValueError):
        parse_safe_playground_env_id(env_id)


def _data(env, **overrides):
    import jax.numpy as jnp

    model = env.mj_model
    fields = {"qpos": jnp.asarray(model.qpos0), "qvel": jnp.zeros(model.nv)}
    fields.update(overrides)
    return SimpleNamespace(**fields)


@needs_playground
def test_unknown_task_is_rejected():
    from safe_rl.env.safe_playground_tasks import make_safe_task

    with pytest.raises(ValueError):
        make_safe_task("CheetahRun")


@needs_playground
@pytest.mark.parametrize(("x", "expected"), [(0.0, 0.0), (0.24, 0.0), (0.25, 1.0), (-0.3, 1.0)])
def test_cartpole_cost_marks_the_cart_at_or_past_the_bound(x, expected):
    from safe_rl.env.safe_playground_tasks import make_safe_task

    env, _ = make_safe_task("CartpoleSwingup")
    qpos = _data(env).qpos.at[env._slider_qposadr].set(x)
    assert float(env.cost(_data(env, qpos=qpos))) == expected


@needs_playground
def test_walker_cost_marks_fast_joints_not_slow_ones():
    """ss2r's comparison is inverted (cost on the slow steps); ours marks a joint above the limit."""
    from safe_rl.env.safe_playground_tasks import WALKER_JOINT_VELOCITY_LIMIT, make_safe_task

    env, _ = make_safe_task("WalkerWalk")
    still = _data(env)
    assert float(env.cost(still)) == 0.0
    fast_joint = still.qvel.at[3].set(WALKER_JOINT_VELOCITY_LIMIT + 1.0)
    assert float(env.cost(_data(env, qvel=fast_joint))) == 1.0
    # The planar root (x, z, pitch) is not a joint of the constraint.
    fast_root = still.qvel.at[0].set(10 * WALKER_JOINT_VELOCITY_LIMIT)
    assert float(env.cost(_data(env, qvel=fast_root))) == 0.0


@needs_playground
def test_humanoid_cost_marks_a_joint_outside_its_range():
    import mujoco

    from safe_rl.env.safe_playground_tasks import make_safe_task

    env, _ = make_safe_task("HumanoidWalk")
    model = env.mj_model
    assert float(env.cost(_data(env))) == 0.0
    knee = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_knee")
    lower, upper = model.jnt_range[knee]
    qpos = _data(env).qpos
    inside = qpos.at[model.jnt_qposadr[knee]].set(0.5 * (lower + upper))
    outside = qpos.at[model.jnt_qposadr[knee]].set(lower - 0.05)
    assert float(env.cost(_data(env, qpos=inside))) == 0.0
    assert float(env.cost(_data(env, qpos=outside))) == 1.0


@needs_playground
def test_go1_joint_limit_penalty_moves_from_reward_to_cost():
    import jax.numpy as jnp

    from safe_rl.env.safe_playground_tasks import make_safe_task

    env, _ = make_safe_task("Go1JoystickFlatTerrain")
    assert env._config.reward_config.scales["dof_pos_limits"] == 0.0
    assert env._config.soft_joint_pos_limit_factor == 0.75  # ss2r's safe Go1 setting, not Playground's 0.95
    home = jnp.concatenate([jnp.zeros(7), jnp.asarray(env._default_pose)])
    assert float(env.cost(_data(env, qpos=home))) == 0.0
    bent = home.at[7].set(home[7] + 3.0)  # far past the first hip joint's soft limit
    assert float(env.cost(_data(env, qpos=bent))) > 0.0


EPISODE = 6


@needs_playground
@pytest.mark.slow
def test_safe_playground_step_contract():
    from safe_rl.env import make_env

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = make_env(
        "SafeMjx-CartpoleSwingup",
        num_envs=4,
        device=device,
        cost_limits=[100.0],
        episode_length=EPISODE,
        render_mode=None,
        geom_margin=False,
        geom_margin_d_safe=0.2,
    )
    obs, extras = env.reset()
    assert obs.shape == (4, env.num_obs) and extras["observations"] == {}
    reset_obs = obs.clone()
    for t in range(1, EPISODE + 1):
        obs, rewards, dones, extras = env.step(torch.ones(4, env.num_actions, device=device))
        assert rewards.shape == extras["costs"].shape == dones.shape == (4,)
        assert extras["final_observation"].shape == obs.shape
        if t < EPISODE:
            assert not dones.any() and "log" not in extras
    assert dones.all() and extras["time_outs"].all()
    # Every env restarts from its first state; the final observation is the pre-reset one.
    torch.testing.assert_close(obs, reset_obs)
    assert not torch.allclose(extras["final_observation"], reset_obs)
    assert extras["log"]["length"].tolist() == [float(EPISODE)] * 4
    assert env.episode_length_buf.tolist() == [0] * 4

    # A random episode start reaches the simulator's truncation clock.
    env.episode_length_buf = torch.full((4,), EPISODE - 1, dtype=torch.long)
    _, _, dones, extras = env.step(torch.zeros(4, env.num_actions, device=device))
    assert dones.all() and extras["time_outs"].all()


@needs_playground
@pytest.mark.slow
def test_cost_rescale_maps_the_task_budget_and_keeps_the_native_cost():
    from safe_rl.env import make_env

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    steps = 40

    def run(**kwargs):
        env = make_env("SafeMjx-CartpoleSwingup", num_envs=2, device=device, seed=3, episode_length=steps, **kwargs)
        env.reset()
        costs, log = [], None
        for _ in range(steps):  # full push to one side: the cart leaves +-0.25 within the episode
            _, _, _, extras = env.step(torch.ones(2, env.num_actions, device=device))
            costs.append(extras["costs"].cpu())
            log = extras.get("log", log)
        return env, torch.stack(costs), log

    raw_env, raw, raw_log = run()
    env, scaled, log = run(cost_rescale_to=25.0)
    assert raw_env.cost_scale == 1.0 and env.cost_scale == pytest.approx(0.25)
    assert raw.sum() > 0
    torch.testing.assert_close(scaled, 0.25 * raw)
    assert "cost_native" not in raw_log
    torch.testing.assert_close(log["cost_native"].cpu(), raw_log["cost"].cpu())


@needs_playground
def test_squash_actions_applies_tanh_instead_of_clipping():
    from safe_rl.env import make_env

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    u = torch.tensor([[-3.0], [0.5], [2.0]], device=device)
    for squash, expected in ((False, u.clamp(-1.0, 1.0)), (True, torch.tanh(u))):
        env = make_env("SafeMjx-CartpoleSwingup", num_envs=3, device=device, seed=0, squash_actions=squash)
        torch.testing.assert_close(env._to_torch(env._actions_to_jax(u)), expected)


@needs_playground
@pytest.mark.slow
def test_non_finite_physics_state_ends_the_episode():
    """MJX sometimes returns NaN states; they must stay out of every tensor the learner sees."""
    from safe_rl.env import make_env

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = make_env(env_id="SafeMjx-CartpoleSwingup", num_envs=3, device=device, seed=0)
    env.reset()
    actions = torch.zeros(3, env.num_actions, device=device)
    env.step(actions)
    data = env._state.data
    env._state = env._state.replace(data=data.replace(qvel=data.qvel.at[1].set(float("nan"))))
    obs, rewards, dones, extras = env.step(actions)

    assert dones.tolist() == [False, True, False]
    assert extras["time_outs"].tolist() == [False, False, False]  # a termination: nothing to bootstrap from
    assert rewards[1] == 0.0 and extras["costs"][1] == 0.0
    assert env.num_invalid_states == 1
    obs_next, rewards_next, dones_next, _ = env.step(actions)
    for x in (obs, rewards, extras["costs"], extras["final_observation"], obs_next, rewards_next):
        assert torch.isfinite(x).all()
    assert not dones_next.any()
    assert env.num_invalid_states == 1
