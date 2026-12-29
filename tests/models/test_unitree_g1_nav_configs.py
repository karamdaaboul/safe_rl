"""The constrained pair on Unitree's G1 obstacle navigation task: config/unitree_g1_nav/safe_reppo_pid.yaml and
config/unitree_g1_nav/ppol_pid.yaml. Both must take the task's own costs, target its budgets [fall 0, collision 0.5,
velocity 2.0] with the same PID settings and input, and use the same number of decisions. Safe REPPO must differ
from the G1 walking Safe REPPO only in the changes its header lists."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import yaml

from safe_rl.algorithms import PPOL_PID, SafeREPPO
from safe_rl.models import ActorCriticCost, SafeREPPOActorCritic

from tests.conftest import MJLAB_TOO_OLD_REASON, mjlab_too_old

ROOT = Path(__file__).resolve().parents[2]
NAV_ACTIONS, OBS = 3, 11
TASK_BUDGETS = [0.0, 0.5, 2.0]
PID_KEYS = (
    "lagrangian_pid",
    "lambda_init",
    "lambda_max",
    "pid_delta_p_ema_alpha",
    "pid_delta_d_ema_alpha",
    "pid_d_delay",
)


def _cfg(name, group="unitree_g1_nav"):
    return yaml.safe_load((ROOT / "config" / group / name).read_text())


def _decisions(cfg, num_envs):
    return cfg["runner"]["max_iterations"] * cfg["runner"]["num_steps_per_env"] * num_envs


def test_both_use_the_task_costs_the_same_pid_and_the_same_number_of_decisions():
    safe, ppol = _cfg("safe_reppo_pid.yaml"), _cfg("ppol_pid.yaml")
    assert safe["env"] == ppol["env"] == {"task_costs": True}
    assert safe["algorithm"]["pid_cost_limits"] == ppol["algorithm"]["cost_limits"] == "task"
    assert safe["algorithm"]["cost_limits"] == [1.0, 0.5, 2.0]  # Safe REPPO's cost scale only
    for key in PID_KEYS:
        assert safe["algorithm"][key] == ppol["algorithm"][key], key
    assert safe["runner"]["cost_signal"] == ppol["runner"]["cost_signal"] == "rollout_rate"
    assert safe["algorithm"]["gamma"] == ppol["algorithm"]["gamma"] == 0.99
    assert _decisions(safe, 1024) == _decisions(ppol, 4096) == 65_536_000


def test_nav_safe_reppo_is_the_walking_safe_reppo_with_only_the_listed_changes():
    walk, nav = _cfg("safe_reppo_pid.yaml", "unitree_g1"), _cfg("safe_reppo_pid.yaml")
    a, b = walk["algorithm"], nav["algorithm"]
    for key in ("cost_limits", "pid_cost_limits", "lagrangian_pid", "lambda_init", "lambda_max", "gamma"):
        a.pop(key, None), b.pop(key)
    a.pop("pid_i_max")
    assert a == b
    assert walk["policy"].pop("action_bounds") != nav["policy"].pop("action_bounds") == 1.0
    assert (walk["policy"]["cost_critic_kwargs"].pop("v_max"), nav["policy"]["cost_critic_kwargs"].pop("v_max")) == (
        10.0,
        40.0,
    )
    assert walk["policy"] == nav["policy"]
    for key in ("max_iterations", "save_interval", "experiment_name"):
        walk["runner"].pop(key), nav["runner"].pop(key)
    assert walk["runner"] == nav["runner"]


def _launcher():
    pytest.importorskip("mjlab")
    if mjlab_too_old():
        pytest.skip(MJLAB_TOO_OLD_REASON)
    path = ROOT / "scripts" / "train" / "train_unitree_g1_safe.py"
    spec = importlib.util.spec_from_file_location("train_unitree_g1_safe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_launcher_fills_the_task_budgets_and_rejects_a_different_pid_target():
    fill = _launcher().fill_task_budgets
    safe = dict(_cfg("safe_reppo_pid.yaml")["algorithm"])
    fill(safe, TASK_BUDGETS)
    assert safe["pid_cost_limits"] == TASK_BUDGETS and safe["cost_limits"] == [1.0, 0.5, 2.0]
    ppol = dict(_cfg("ppol_pid.yaml")["algorithm"])
    fill(ppol, TASK_BUDGETS)
    assert ppol["cost_limits"] == TASK_BUDGETS
    with pytest.raises(SystemExit, match="not the task's budgets"):
        fill({"cost_limits": [1.0, 0.5, 2.0]}, TASK_BUDGETS)


def _build(name):
    cfg = _cfg(name)
    alg_cfg = dict(cfg["algorithm"])
    alg_cfg.pop("class_name")
    for key in ("cost_limits", "pid_cost_limits"):
        if alg_cfg.get(key) == "task":
            alg_cfg[key] = list(TASK_BUDGETS)
    pol = dict(cfg["policy"])
    pol.pop("class_name")
    if name == "safe_reppo_pid.yaml":
        torch.manual_seed(0)
        policy = SafeREPPOActorCritic(
            num_actor_obs=OBS, num_critic_obs=OBS, num_actions=NAV_ACTIONS, num_costs=3, **pol
        )
        alg = SafeREPPO(policy, max_episode_length=60, **alg_cfg)
    else:
        policy = ActorCriticCost(OBS, OBS, NAV_ACTIONS, num_costs=3, **pol)
        alg = PPOL_PID(policy, **alg_cfg)
    return alg


def test_both_build_and_their_three_multipliers_move_identically():
    safe, ppol = _build("safe_reppo_pid.yaml"), _build("ppol_pid.yaml")
    assert safe.pid.cost_limits == TASK_BUDGETS
    # A fall rate of 5 %, collisions 2.5 per episode, velocity within budget.
    measured = [0.05, 2.5, 1.0]
    for _ in range(3):
        safe.pid.step(measured)
        ppol.update_lagrangian_multipliers([torch.tensor(c) for c in measured])
    lam_safe, lam_ppol = safe.lambdas, [float(x) for x in ppol.lambdas]
    assert lam_safe == pytest.approx(lam_ppol, rel=1e-4, abs=1e-6)
    assert lam_safe[0] > 0.001 and lam_safe[1] > lam_safe[0] and lam_safe[2] <= 0.001 + 1e-9
    # Cost scale: one fall reads 1 / episode budget for the scale, collision and velocity at their budgets.
    assert safe.cost_scale.tolist() == pytest.approx([0.01 * 60 / 1.0, 0.01 * 60 / 0.5, 0.01 * 60 / 2.0])
