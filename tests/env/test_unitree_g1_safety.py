"""G1 safety cost on Unitree's walking task: each limit on hand-made states, and Unitree's real env on the GPU
(needs mjlab and unitree_rl_mjlab on the path)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from safe_rl.env import unitree_g1_safety as gs
from tests.conftest import has_module

needs_mjlab = pytest.mark.skipif(not has_module("mjlab") or not has_module("src.envs"), reason="needs mjlab + fork")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _quat_tilt_x(angle: float) -> list[float]:  # wxyz, rotation about x
    return [math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]


def _fake_env(n=6, joints=4):
    """A stand-in with the fields the cost reads; every env safe."""
    lim = torch.tensor([-1.0, 1.0]).repeat(n, joints, 1)
    robot = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=torch.zeros(n, joints),
            soft_joint_pos_limits=lim,
            root_link_pos_w=torch.tensor([[0.0, 0.0, 0.8]]).repeat(n, 1),
            body_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 3, 1),
        ),
        find_bodies=lambda name: ([2], [name]),
    )
    self_col = SimpleNamespace(data=SimpleNamespace(force_history=torch.zeros(n, 1, 4, 3), force=None))
    feet = SimpleNamespace(data=SimpleNamespace(force=torch.zeros(n, 2, 3)))
    scene = {"robot": robot, gs.SELF_COLLISION_SENSOR: self_col, gs.FEET_SENSOR: feet}
    return SimpleNamespace(scene=scene, extras={})


def test_each_limit_trips_only_its_own_term_with_strict_thresholds():
    env = _fake_env()
    d = env.scene["robot"].data
    d.joint_pos[1, 3] = 1.01  # env 1: a joint past its soft limit
    env.scene[gs.SELF_COLLISION_SENSOR].data.force_history[2, 0, 3, 0] = 10.5  # env 2: one substep above 10 N
    env.scene[gs.FEET_SENSOR].data.force[3, 1, 2] = 500.5  # env 3: a foot above 500 N
    d.root_link_pos_w[4, 2] = 0.66  # env 4: pelvis too low
    d.body_link_quat_w[5, 2] = torch.tensor(_quat_tilt_x(0.81))  # env 5: torso tilted past 0.8 rad
    terms = gs.g1_unsafe_terms(env)
    expected = torch.zeros(6, 4)
    expected[1, 0] = expected[2, 1] = expected[3, 2] = expected[4, 3] = expected[5, 3] = 1.0
    assert torch.equal(terms, expected)


def test_values_at_or_inside_the_limits_are_safe():
    env = _fake_env()
    d = env.scene["robot"].data
    d.joint_pos[0] = 1.0  # exactly on the soft limit
    env.scene[gs.SELF_COLLISION_SENSOR].data.force_history[1, 0, :, 0] = 10.0
    env.scene[gs.FEET_SENSOR].data.force[2, :, 2] = 500.0
    d.root_link_pos_w[3, 2] = 0.67
    d.body_link_quat_w[4, 2] = torch.tensor(_quat_tilt_x(0.79))
    assert float(gs.g1_unsafe_terms(env).sum()) == 0.0


def test_the_step_cost_is_the_max_of_the_terms_and_the_terms_are_kept_and_logged():
    env = _fake_env()
    d = env.scene["robot"].data
    d.joint_pos[1, 0] = -2.0
    d.root_link_pos_w[1, 2] = 0.5  # env 1 breaks two limits: still one unsafe step
    env.scene[gs.FEET_SENSOR].data.force[2, 0, 2] = -900.0  # a vertical force counts by magnitude
    cost = gs.g1_unsafe_step(env)
    assert torch.equal(cost, torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]))
    assert env.extras["cost_terms"].shape == (6, 4)
    assert float(env.extras["log"]["Metrics/unsafe_posture"]) == pytest.approx(1 / 6)


def test_self_collision_without_history_uses_the_current_force():
    env = _fake_env()
    sc = env.scene[gs.SELF_COLLISION_SENSOR].data
    sc.force_history = None
    sc.force = torch.zeros(6, 1, 3)
    sc.force[0, 0, 1] = 11.0
    assert gs.g1_unsafe_terms(env)[:, 1].tolist() == [1.0, 0, 0, 0, 0, 0]


@needs_mjlab
@needs_gpu
def test_unitree_g1_flat_with_the_safety_cost_steps_on_the_gpu():
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.envs import build_env

    from safe_rl.env.registry import make_env

    cfg = load_env_cfg("Unitree-G1-Flat")
    cfg.scene.num_envs = 8
    cfg.seed = 3
    cfg = gs.make_safe_g1_cfg(cfg, cost_limit=60.0)
    env = build_env(cfg, "cuda:0")
    vec = make_env(env_id="Unitree-G1-Flat", env=env, clip_actions=None)
    assert vec.cost_limits == [60.0] and vec.max_episode_length == 1000 and vec.step_dt == pytest.approx(0.02)
    obs, extras = vec.get_observations()
    assert "critic" in extras["observations"]
    start = gs.g1_unsafe_terms(env.unwrapped)
    assert float(start[:, [0, 1, 3]].sum()) == 0.0  # Unitree's start pose: no joint, self-contact or posture limit
    total = torch.zeros(8, device="cuda:0")
    for _ in range(50):
        obs, rew, dones, extras = vec.step(torch.zeros(8, vec.num_actions, device="cuda:0"))
        assert extras["costs"].shape == (8,) and extras["cost_terms"].shape == (8, 4)  # one constraint: (num_envs,)
        step_cost = extras["costs"]
        assert torch.equal(step_cost, extras["cost_terms"].max(dim=1).values)  # native 0/1, no dt scaling
        total += step_cost
        assert bool(torch.isfinite(obs).all()) and bool(torch.isfinite(rew).all())
    assert bool((total >= 0).all()) and bool((total <= 50).all())
    vec.close()


def _g1_env(auto_reset: bool, episode_s: float = 0.2, num_envs: int = 4, seed: int = 7):
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from src.envs import build_env

    cfg = load_env_cfg("Unitree-G1-Flat")
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.episode_length_s = episode_s
    cfg.auto_reset = auto_reset
    return build_env(gs.make_safe_g1_cfg(cfg, cost_limit=60.0), "cuda:0")


@needs_mjlab
@needs_gpu
def test_final_observations_at_timeouts_match_the_terminal_state():
    """REPPO bootstraps a timeout from the episode's last state. The adapter's pre-reset snapshot must equal the
    observation of the same env run without auto-reset (the terminal observation), except that the command (and the
    gait phase read from it) has not had the terminal step's per-step update yet. The two envs run one after the
    other: each build re-seeds mjlab's global random streams, so both see the same starts and the same noise."""
    from safe_rl.env.registry import make_env

    plain = make_env(env_id="Unitree-G1-Flat", env=_g1_env(True), clip_actions=None)
    plain.enable_final_observations()  # the stateless-only rule: G1 has commands, pushes and noise
    assert plain._snapshot_groups == ()
    plain.close()

    auto = make_env(env_id="Unitree-G1-Flat", env=_g1_env(True), clip_actions=None)
    auto.enable_final_observations(stateful=True)
    assert auto._snapshot_groups == ("actor", "critic") and auto._snapshot_update_history
    steps, zero = auto.max_episode_length, torch.zeros(4, auto.num_actions, device="cuda:0")
    assert steps == 10
    auto.reset()
    critic_path = []
    for t in range(steps):
        obs, _, dones, extras = auto.step(zero)
        if t < steps - 1:
            assert not bool(dones.any()) and "final_critic_observation" not in extras
            critic_path.append(extras["observations"]["critic"].clone())
    assert bool(extras["time_outs"].all())
    final = extras["final_critic_observation"].clone()
    assert extras["final_observation"].shape == obs.shape and bool(torch.isfinite(extras["final_observation"]).all())
    assert not torch.allclose(final, extras["observations"]["critic"])  # the reset state is a different state
    auto.close()

    manual = _g1_env(False)
    manual.reset()
    for t in range(steps):
        m_obs, _, m_term, m_tout, _ = manual.step(zero)
        if t < steps - 1:
            assert torch.allclose(m_obs["critic"], critic_path[t], atol=1e-3)  # the same episode
    assert bool(m_tout.all()) and not bool(m_term.any())
    terminal = m_obs["critic"]
    manager = manual.observation_manager
    cols, start = {}, 0
    for name, dim in zip(manager.active_terms["critic"], manager.group_obs_term_dim["critic"]):
        width = int(torch.tensor(dim).prod())
        cols[name], start = slice(start, start + width), start + width
    assert start == final.shape[1]
    exact = torch.ones(start, dtype=torch.bool, device=final.device)
    for name in ("command", "phase"):
        exact[cols[name]] = False
        assert torch.allclose(final[:, cols[name]], terminal[:, cols[name]], atol=0.05)
    assert torch.allclose(final[:, exact], terminal[:, exact], atol=1e-3)
    manual.close()
