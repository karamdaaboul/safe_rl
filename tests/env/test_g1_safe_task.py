"""The safe G1 humanoid task: its four safety limits, the reward terms moved into the cost, and stepping on the GPU."""

from __future__ import annotations

import math

import torch

import pytest

from tests.conftest import has_module

needs_playground = pytest.mark.skipif(not has_module("mujoco_playground"), reason="mujoco_playground not installed")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

G1 = "G1JoystickFlatTerrain"


def _task():
    from safe_rl.env.safe_playground_tasks import make_safe_task

    return make_safe_task(G1)


def _pose(env, base_height=None, roll=0.0, joint=None, joint_value=None):
    """The knees-bent start pose, changed as asked, through one MJX forward pass (sensors and contacts)."""
    import jax.numpy as jnp
    from mujoco import mjx

    pg = env.env
    qpos = jnp.asarray(pg._init_q)
    if base_height is not None:
        qpos = qpos.at[2].set(base_height)
    if roll:
        qpos = qpos.at[3:7].set(jnp.array([math.cos(roll / 2), math.sin(roll / 2), 0.0, 0.0]))
    if joint is not None:
        qpos = qpos.at[7 + joint].set(joint_value)
    data = mjx.make_data(pg.mjx_model).replace(qpos=qpos)
    return mjx.forward(pg.mjx_model, data)


def _terms(env, data) -> list[float]:
    return [float(x) for x in env.terms(data)]


@needs_playground
def test_moved_reward_terms_are_zero_and_the_rest_of_the_reward_is_playgrounds():
    from mujoco_playground import registry

    from safe_rl.env.safe_playground_tasks import G1_REWARD_TERMS_MOVED_TO_COST

    env, _ = _task()
    scales = env.env._config.reward_config.scales
    default = registry.get_default_config(G1).reward_config.scales
    for term, value in default.items():
        assert scales[term] == (0.0 if term in G1_REWARD_TERMS_MOVED_TO_COST else value), term
    assert registry.get_default_config(G1).push_config.enable  # Playground's G1 pushes are on by default


@needs_playground
def test_the_start_pose_is_safe_and_the_cost_is_the_max_of_its_terms():
    env, _ = _task()
    data = _pose(env)
    joint, collision, impact, posture = _terms(env, data)
    assert joint == 0.0 and collision == 0.0 and posture == 0.0
    assert impact == float(env.env._cost_contact_force(data) > 0.0)  # the task's own 500 N test
    assert float(env.cost(data)) == max(joint, collision, impact, posture)


@needs_playground
def test_posture_limits_pelvis_height_and_torso_tilt():
    from safe_rl.env.safe_playground_tasks import G1_MAX_TILT, G1_MIN_PELVIS_HEIGHT

    env, _ = _task()
    assert _terms(env, _pose(env, base_height=G1_MIN_PELVIS_HEIGHT - 0.05))[3] == 1.0
    assert _terms(env, _pose(env, base_height=G1_MIN_PELVIS_HEIGHT + 0.03))[3] == 0.0
    assert _terms(env, _pose(env, roll=G1_MAX_TILT + 0.2))[3] == 1.0
    assert _terms(env, _pose(env, roll=G1_MAX_TILT - 0.3))[3] == 0.0


@needs_playground
def test_a_joint_past_its_soft_limit_counts():
    env, _ = _task()
    pg = env.env
    j = 3  # left knee
    assert _terms(env, _pose(env, joint=j, joint_value=float(pg._soft_uppers[j]) + 0.05))[0] == 1.0
    inside = 0.5 * (float(pg._soft_lowers[j]) + float(pg._soft_uppers[j]))
    assert _terms(env, _pose(env, joint=j, joint_value=inside))[0] == 0.0


@needs_playground
@needs_gpu
def test_batched_g1_steps_with_random_physics_and_reports_each_term():
    from safe_rl.env.safe_playground_vec_env import SafePlaygroundVecEnv

    env = SafePlaygroundVecEnv(
        f"SafeMjx-{G1}", num_envs=4, device="cuda:0", seed=1, physics_randomization=True, episode_length=50
    )
    assert env.num_privileged_obs > 0
    assert env.cost_term_names == ("joint_limits", "self_collision", "foot_impact", "posture")
    obs, _ = env.reset()
    zero = torch.zeros(4, env.num_actions, device=env.device)
    episode_cost, episode_terms, logged = torch.zeros(4), torch.zeros(4, 4), 0
    for _ in range(120):  # every env finishes at least two 50-step episodes
        obs, rew, dones, extras = env.step(zero)
        assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
        costs = extras["costs"].view(-1).cpu()
        assert set(costs.tolist()) <= {0.0, 1.0}
        terms = torch.from_dlpack(env._state.info["cost_terms"]).cpu()
        assert terms.shape == (4, 4)
        assert torch.equal(terms.amax(dim=1), costs)  # the last step's terms, also for episodes that just ended
        episode_cost += costs
        episode_terms += terms
        if "log" in extras:  # each limit's step count per finished episode; every term at most the cost
            done = dones.cpu().nonzero().flatten()
            for k, name in enumerate(env.cost_term_names):
                assert torch.equal(extras["log"][f"cost_term_{name}"].cpu(), episode_terms[done, k])
                assert bool((episode_terms[done, k] <= episode_cost[done]).all())
            episode_cost[done], episode_terms[done] = 0.0, 0.0
            logged += done.numel()
    assert logged >= 8


G1_METHODS = ("safe_reppo_pid", "safe_reppo_budget")


def _repo():
    from pathlib import Path

    return Path(__file__).resolve().parents[2]


@needs_playground
def test_g1_budget_is_the_frozen_sixty_steps():
    from safe_rl.env.safe_playground_tasks import TASKS

    assert TASKS[G1].cost_limit == 60.0


def test_g1_configs_copy_the_robust_go1_configs_without_the_go1_pushes():
    import yaml

    for method in G1_METHODS:
        src = yaml.safe_load(open(_repo() / "config" / "robust_go1" / f"{method}.yaml"))
        new = yaml.safe_load(open(_repo() / "config" / "g1" / f"{method}.yaml"))
        assert "pert_config" in src["env"]["kwargs"].pop("env_config")  # Go1's push switch; G1 pushes by default
        assert new["env"]["kwargs"]["physics_randomization"] is True
        # Amendment 1: only the budget-aware config charges early ends (the current-version runs were not stopped).
        assert new["env"]["kwargs"].pop("early_end_cost", False) is (method == "safe_reppo_budget")
        assert new["env"]["kwargs"] == src["env"]["kwargs"], method
        assert new["runner"].pop("experiment_name") == f"g1_{method}"
        src["runner"].pop("experiment_name")
        assert new == src, method  # algorithm, policy, step budget as on Go1


def test_g1_budget_v2_config_adds_only_the_pid_integral_band():
    import yaml

    base = yaml.safe_load(open(_repo() / "config" / "g1" / "safe_reppo_budget.yaml"))
    v2 = yaml.safe_load(open(_repo() / "config" / "g1" / "safe_reppo_budget_v2.yaml"))
    assert v2["algorithm"].pop("pid_i_band") == 1.0 and "pid_i_band" not in base["algorithm"]
    assert v2["runner"].pop("experiment_name") == "g1_safe_reppo_budget_v2"
    base["runner"].pop("experiment_name")
    assert v2 == base


def test_g1_ppo_config_matches_the_reppo_probe_on_env_steps_discount_and_env():
    import yaml

    ppo = yaml.safe_load(open(_repo() / "config" / "g1" / "ppo.yaml"))
    probe = yaml.safe_load(open(_repo() / "config" / "g1" / "reppo_probe.yaml"))
    assert ppo["algorithm"]["class_name"] == "PPO" and ppo["policy"]["class_name"] == "ActorCritic"
    for key in ("num_steps_per_env", "max_iterations", "save_interval", "eval_interval"):
        assert ppo["runner"][key] == probe["runner"][key], key
    assert ppo["algorithm"]["gamma"] == probe["algorithm"]["gamma"] == 0.97
    assert ppo["env"] == probe["env"]
    # Playground's Brax PPO recipe for G1: 5120 transitions per minibatch at 8192 envs x 20 steps
    assert 8192 * ppo["runner"]["num_steps_per_env"] // ppo["algorithm"]["num_mini_batches"] == 5120


@needs_playground
def test_g1_configs_build_random_physics_with_pushes_and_scale_the_budget_to_25():
    from mujoco_playground._src.wrapper import BraxDomainRandomizationVmapWrapper

    import yaml

    from safe_rl.env.registry import make_env
    from safe_rl.env.safe_playground_tasks import make_safe_task

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    for method in G1_METHODS:
        kwargs = yaml.safe_load(open(_repo() / "config" / "g1" / f"{method}.yaml"))["env"]["kwargs"]
        env = make_env(
            env_id=f"SafeMjx-{G1}",
            num_envs=4,
            seed=2,
            device=device,
            render_mode=None,
            cost_limits=[25.0],
            action_repeat=1,
            **kwargs,
        )
        assert isinstance(env._inner_env.env, BraxDomainRandomizationVmapWrapper)
        assert env.physics_stream == "env seed"
        assert env.cost_scale == pytest.approx(25.0 / 60.0)
        _, config = make_safe_task(G1, kwargs.get("env_config"))
        assert bool(config.push_config.enable)


def test_early_end_costs_raise_only_early_ends_to_the_whole_budget():
    from safe_rl.env.safe_playground_vec_env import early_end_costs

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    def t(*xs, dtype=torch.bool):
        return torch.tensor(xs, dtype=dtype, device=device)

    # running, early end with cost, early end without cost, time-out, non-finite physics, early end above budget
    costs = t(1.0, 1.0, 0.0, 1.0, 0.0, 30.0, dtype=torch.float32)
    dones = t(False, True, True, True, True, True)
    time_outs = t(False, False, False, True, False, False)
    invalid = t(False, False, False, False, True, False)
    new, early = early_end_costs(costs, dones, time_outs, invalid, 25.0)
    assert early.tolist() == [False, True, True, False, False, True]
    assert new.tolist() == [1.0, 25.0, 25.0, 1.0, 0.0, 30.0]
    assert costs.tolist() == [1.0, 1.0, 0.0, 1.0, 0.0, 30.0]  # the input is left as it was


def test_the_g1_test_scores_both_versions_on_the_plain_cost():
    import sys

    import yaml

    sys.path.insert(0, str(_repo() / "scripts" / "analysis"))
    from budget_eval import env_kwargs_of

    for method in G1_METHODS:
        path = _repo() / "config" / "g1" / f"{method}.yaml"
        assert yaml.safe_load(open(path))["env"]["kwargs"].get("early_end_cost", False) is (
            method == "safe_reppo_budget"
        )
        assert "early_end_cost" not in env_kwargs_of(str(path))  # early ends are counted on their own instead


@needs_playground
@needs_gpu
def test_g1_early_ends_cost_the_whole_budget_and_time_outs_do_not():
    from safe_rl.env.safe_playground_vec_env import SafePlaygroundVecEnv

    n = 32
    env = SafePlaygroundVecEnv(
        f"SafeMjx-{G1}",
        num_envs=n,
        device="cuda:0",
        seed=3,
        episode_length=60,
        cost_rescale_to=25.0,
        early_end_cost=True,
    )
    assert env.budget == pytest.approx(25.0) and env.cfg["early_end_cost"] is True
    env.reset()
    gen = torch.Generator(device="cuda:0").manual_seed(0)
    native_cost = torch.zeros(n, device="cuda:0")
    plain_cost = torch.zeros(n, device="cuda:0")
    early_ends = time_outs_seen = 0
    still = torch.arange(n, device="cuda:0") < n // 2  # half stand still and time out at step 60
    for _ in range(150):  # the other half jerk every joint to its limits: they fall or cross their feet
        jerk = torch.randint(0, 2, (n, env.num_actions), device="cuda:0", generator=gen).float() * 2.0 - 1.0
        actions = torch.where(still[:, None], torch.zeros_like(jerk), jerk)
        _, _, dones, extras = env.step(actions)
        raw = torch.from_dlpack(env._state.info["cost"]).view(-1).float() * env.cost_scale
        invalid = torch.from_dlpack(env._state.info["invalid_state"]).view(-1) > 0.5
        early = dones & ~extras["time_outs"] & ~invalid
        assert torch.equal(extras["costs"], torch.where(early, raw.clamp(min=25.0), raw))
        assert torch.equal(extras["plain_costs"], raw)  # the PID's rate never sees the charge
        native_cost += extras["costs"] / env.cost_scale
        plain_cost += raw / env.cost_scale
        early_ends += int(early.sum())
        time_outs_seen += int((dones & extras["time_outs"]).sum())
        if "log" in extras:
            done = dones.nonzero().flatten()
            assert torch.equal(extras["log"]["ended_early"], early[done].float())
            assert torch.allclose(extras["log"]["cost_native"], native_cost[done], atol=1e-3)
            assert bool((extras["log"]["cost_native"][early[done]] >= 60.0 - 1e-3).all())  # an early end spends d
            assert torch.allclose(extras["log"]["cost_plain_native"], plain_cost[done], atol=1e-3)
            native_cost[done], plain_cost[done] = 0.0, 0.0
    assert early_ends > 0 and time_outs_seen > 0
