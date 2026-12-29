"""Random physics and pushes for the safe Playground Go1 task (the robustness test's env options, and the robust
training configs in config/robust_go1).

Config and physics-draw checks need no compile; the two stepping tests compile one Go1 env each on the GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import yaml

import pytest

from tests.conftest import has_module

ROOT = Path(__file__).resolve().parents[2]

needs_playground = pytest.mark.skipif(not has_module("mujoco_playground"), reason="mujoco_playground not installed")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

GO1 = "Go1JoystickFlatTerrain"


def _push_config() -> dict:
    from mujoco_playground import registry

    pert = registry.get_default_config(GO1).pert_config.to_dict()
    pert["enable"] = True
    return pert


def _env(num_envs: int, seed: int = 0, **kwargs):
    from safe_rl.env.safe_playground_vec_env import SafePlaygroundVecEnv

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return SafePlaygroundVecEnv(f"SafeMjx-{GO1}", num_envs=num_envs, device=device, seed=seed, **kwargs)


def _masses(env) -> torch.Tensor:
    return _torch(env._inner_env.env._mjx_model_v.body_mass)


def _plain(values: dict) -> dict:
    return {k: [float(x) for x in v] if isinstance(v, (list, tuple)) else v for k, v in values.items()}


ROBUST_METHODS = ("safe_reppo_pid", "safe_reppo_budget")


def _torch(x) -> torch.Tensor:
    return torch.from_dlpack(x).double().cpu()


@needs_playground
def test_pushes_switch_on_and_keep_playground_kick_settings_and_the_safe_limit():
    from safe_rl.env.safe_playground_tasks import make_safe_task

    _, config = make_safe_task(GO1, {"pert_config": _push_config()})
    assert bool(config.pert_config.enable)
    assert list(config.pert_config.velocity_kick) == [0.0, 3.0]
    assert list(config.pert_config.kick_durations) == [0.05, 0.2]
    assert list(config.pert_config.kick_wait_times) == [1.0, 3.0]
    assert config.soft_joint_pos_limit_factor == 0.75


@needs_playground
def test_pushes_are_off_by_default():
    from safe_rl.env.safe_playground_tasks import make_safe_task

    _, config = make_safe_task(GO1)
    assert not bool(config.pert_config.enable)


@needs_playground
def test_physics_randomization_is_off_by_default():
    from brax.envs.wrappers import training

    env = _env(2)
    assert env.physics_randomization_seed is None
    assert type(env._inner_env.env) is training.VmapWrapper


@needs_playground
def test_physics_draws_repeat_per_seed_differ_per_env_and_stay_in_playground_ranges():
    a, b, c = (
        _env(8, physics_randomization_seed=3),
        _env(8, physics_randomization_seed=3),
        _env(8, physics_randomization_seed=4),
    )
    mass = {k: _torch(e._inner_env.env._mjx_model_v.body_mass) for k, e in (("a", a), ("b", b), ("c", c))}
    friction = _torch(a._inner_env.env._mjx_model_v.geom_friction)[..., 0]
    nominal = torch.as_tensor(a._inner_env.env.mj_model.body_mass)
    assert mass["a"].shape == (8, nominal.numel())
    assert torch.equal(mass["a"], mass["b"])  # same seed, same physics
    assert not torch.equal(mass["a"], mass["c"])  # another seed, other physics
    assert not torch.allclose(mass["a"][0], mass["a"][1])  # every env its own draw
    moving = nominal > 0
    ratio = mass["a"][:, moving] / nominal[moving]
    # Links scale by U(0.9, 1.1); the torso also gains U(-1, 1) kg, so allow its row to leave the band.
    inside = ((ratio >= 0.9 - 1e-6) & (ratio <= 1.1 + 1e-6)).float().mean()
    assert inside > 0.9
    floor = friction.std(dim=0).argmax()  # the one geom whose friction varies across envs
    assert float(friction[:, floor].min()) >= 0.4 - 1e-6 and float(friction[:, floor].max()) <= 1.0 + 1e-6


@needs_playground
@needs_gpu
def test_random_physics_steps_finite_and_never_pushes():
    env = _env(4, physics_randomization_seed=5)
    obs, _ = env.reset()
    zero = torch.zeros(4, env.num_actions, device=env.device)
    for _ in range(100):
        obs, rew, _, extras = env.step(zero)
        assert torch.isfinite(obs).all() and torch.isfinite(rew).all() and torch.isfinite(extras["costs"]).all()
        assert float(_torch(env._state.data.xfrc_applied).abs().max()) == 0.0
    assert env.num_invalid_states == 0


@needs_playground
@needs_gpu
def test_pushes_reach_the_torso_within_five_seconds():
    env = _env(4, env_config={"pert_config": _push_config()})
    obs, _ = env.reset()
    zero = torch.zeros(4, env.num_actions, device=env.device)
    pushed = torch.zeros(4, dtype=torch.bool)
    for _ in range(250):  # 5 s at Go1's 0.02 s control step; the first push comes after 1 to 3 s
        obs, rew, _, extras = env.step(zero)
        assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
        pushed |= _torch(env._state.data.xfrc_applied).abs().amax(dim=(1, 2)) > 0
    assert bool(pushed.all())


@needs_playground
def test_explicit_physics_seed_keeps_the_robustness_test_stream():
    """``physics_randomization_seed=s`` must stay ``split(PRNGKey(s), n)``: the robustness test's evaluations."""
    import jax
    from mujoco_playground import registry

    env = _env(8, physics_randomization_seed=20261225)
    assert env.physics_stream == "explicit seed"
    randomizer = registry.get_domain_randomizer(GO1)
    model_v, _ = randomizer(env._inner_env.env.mjx_model, rng=jax.random.split(jax.random.PRNGKey(20261225), 8))
    assert torch.equal(_masses(env), _torch(model_v.body_mass))


@needs_playground
def test_training_physics_follow_the_env_seed_and_stay_apart_from_the_explicit_stream():
    a = _env(8, seed=1, physics_randomization=True)
    b = _env(8, seed=1, physics_randomization=True)
    c = _env(8, seed=2, physics_randomization=True)
    d = _env(8, seed=1, physics_randomization_seed=1)
    assert a.physics_stream == "env seed" and d.physics_stream == "explicit seed"
    assert a.physics_randomization_seed is None
    assert torch.equal(_masses(a), _masses(b))  # same training seed, same physics
    assert not torch.equal(_masses(a), _masses(c))  # each training seed its own physics
    assert not torch.equal(_masses(a), _masses(d))  # never the explicit (evaluation) stream of the same number
    assert a.cfg["physics_stream"] == "env seed"


@needs_playground
def test_robust_go1_configs_change_only_the_env_physics_and_pushes():
    for method in ROBUST_METHODS:
        src = yaml.safe_load(open(ROOT / "config" / "safe_mjx" / "go1" / f"{method}.yaml"))
        new = yaml.safe_load(open(ROOT / "config" / "robust_go1" / f"{method}.yaml"))
        extra = dict(new["env"]["kwargs"])
        assert extra.pop("physics_randomization") is True
        pert = extra.pop("env_config")["pert_config"]
        assert _plain(pert) == _plain(_push_config())  # Playground's own Go1 push settings, switched on
        assert extra == src["env"]["kwargs"]
        assert new["runner"].pop("experiment_name") == f"robust_go1_{method}"
        src["runner"].pop("experiment_name")
        new.pop("env")
        src.pop("env")
        assert new == src, method  # algorithm, policy, step budget and seeds as the source


@needs_playground
def test_robust_go1_configs_build_random_physics_and_pushes_but_evaluation_ignores_them():
    from mujoco_playground._src.wrapper import BraxDomainRandomizationVmapWrapper

    from safe_rl.env.registry import make_env
    from safe_rl.env.safe_playground_tasks import make_safe_task

    sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
    from budget_eval import env_kwargs_of

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    for method in ROBUST_METHODS:
        path = ROOT / "config" / "robust_go1" / f"{method}.yaml"
        kwargs = yaml.safe_load(open(path))["env"]["kwargs"]
        env = make_env(
            env_id=f"SafeMjx-{GO1}",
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
        _, config = make_safe_task(GO1, kwargs["env_config"])
        assert bool(config.pert_config.enable) and config.soft_joint_pos_limit_factor == 0.75
        # The robust evaluation sets physics and pushes per condition itself.
        evaluated = env_kwargs_of(str(path))
        assert "physics_randomization" not in evaluated and "env_config" not in evaluated


@needs_playground
def test_condition_pushes_switch_go1_on_only_and_g1_on_or_off():
    sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
    from robust_eval import push_env_config

    assert push_env_config(GO1, False) is None  # Go1 does not push by default: the old env, unchanged
    assert _plain(push_env_config(GO1, True)["pert_config"]) == _plain(_push_config())
    g1 = "G1JoystickFlatTerrain"
    off, on = push_env_config(g1, False), push_env_config(g1, True)
    assert set(off) == set(on) == {"push_config"}  # G1 pushes by default, so "no pushes" must switch them off
    assert off["push_config"]["enable"] is False and on["push_config"]["enable"] is True
    assert {k: v for k, v in off["push_config"].items() if k != "enable"} == {
        k: v for k, v in on["push_config"].items() if k != "enable"
    }


@needs_playground
@needs_gpu
def test_g1_episodes_count_each_limit_and_pushes_switch_off():
    sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
    from budget_eval import run_episodes
    from robust_eval import push_env_config

    from safe_rl.env.safe_playground_tasks import make_safe_task
    from safe_rl.env.safe_playground_vec_env import SafePlaygroundVecEnv

    g1 = "G1JoystickFlatTerrain"
    env_config = {"episode_length": 60, **push_env_config(g1, False)}
    assert not bool(make_safe_task(g1, env_config)[1].push_config.enable)
    env = SafePlaygroundVecEnv(f"SafeMjx-{g1}", num_envs=8, device="cuda:0", seed=3, env_config=env_config)
    zero = torch.zeros(8, env.num_actions, device="cuda:0")
    res, _ = run_episodes(env, lambda obs, mode: zero, "deterministic", 5)
    terms, cost = res["cost_terms"], res["cost"]
    assert terms.shape == (8, 4)
    # Each limit's steps are at most the unsafe steps, and every unsafe step breaks at least one limit.
    assert bool((terms <= cost[:, None] + 1e-6).all()) and bool((terms.sum(1) >= cost - 1e-6).all())
    assert bool((terms.amax(1) <= cost + 1e-6).all()) and float(cost.max()) <= 60
