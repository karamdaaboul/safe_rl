"""The constrained Unitree G1 pair: config/unitree_g1/safe_reppo_pid.yaml (the best unconstrained REPPO with the PID
Lagrangian switched on) and config/unitree_g1/ppol_pid.yaml (Unitree's PPO recipe with a cost critic and the same PID
Lagrangian). Each must differ from its unconstrained parent only in the constraint, the budget and the run name; both
must use the fixed budget of 6 unsafe steps per episode, the same PID settings and 200M env steps."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from safe_rl.algorithms import PPOL_PID, SafeREPPO
from safe_rl.models import ActorCriticCost, SafeREPPOActorCritic

ROOT = Path(__file__).resolve().parents[2]
G1_ACTIONS, OBS = 29, 11
PID_KEYS = (
    "lagrangian_pid",
    "lambda_init",
    "lambda_max",
    "pid_i_max",
    "pid_delta_p_ema_alpha",
    "pid_delta_d_ema_alpha",
    "pid_d_delay",
)
ENV_STEPS = 200_000_000


def _cfg(name):
    return yaml.safe_load((ROOT / "config" / "unitree_g1" / name).read_text())


def _budget():
    return 6  # native unsafe steps per episode: half of PPO's deterministic cost


def test_safe_reppo_is_the_best_reppo_with_only_the_constraint_and_budget():
    base, safe = _cfg("reppo_ref_legs3_init0_klx.yaml"), _cfg("safe_reppo_pid.yaml")
    assert base["algorithm"].pop("constraint_mode") == "none"
    assert safe["algorithm"].pop("constraint_mode") == "lagrangian"
    base["algorithm"].pop("cost_limits")
    assert safe["algorithm"].pop("cost_limits") == [25.0]
    assert safe["runner"].pop("experiment_name") == "unitree_g1_safe_reppo_pid"
    base["runner"].pop("experiment_name")
    assert safe.pop("env") == {"cost_limit": float(_budget()), "cost_rescale_to": 25.0}
    base.pop("env")
    assert safe == base


def test_ppol_pid_is_unitree_ppo_with_only_the_cost_critic_pid_and_budget():
    base, safe = _cfg("ppo.yaml"), _cfg("ppol_pid.yaml")
    assert (base["algorithm"].pop("class_name"), safe["algorithm"].pop("class_name")) == ("PPO", "PPOL_PID")
    assert (base["policy"].pop("class_name"), safe["policy"].pop("class_name")) == ("ActorCritic", "ActorCriticCost")
    assert safe["policy"].pop("cost_critic_kwargs") == base["policy"]["critic_kwargs"]
    added = {
        "cost_limits": [25.0],
        "sum_norm": True,
        "diff_norm": False,
        "cost_loss_coef": 1.0,
        "use_clipped_cost_loss": True,
    }
    for k, v in added.items():
        assert safe["algorithm"].pop(k) == v, k
    for k in PID_KEYS:
        safe["algorithm"].pop(k)
    assert safe["runner"].pop("cost_signal") == "rollout_rate"
    assert safe["runner"].pop("max_iterations") == 2035 and base["runner"].pop("max_iterations") == 10001
    assert safe["runner"].pop("experiment_name") == "unitree_g1_ppol_pid"
    base["runner"].pop("experiment_name")
    assert safe.pop("env") == {"cost_limit": float(_budget()), "cost_rescale_to": 25.0}
    base.pop("env")
    assert safe == base


def test_both_use_the_frozen_budget_the_same_pid_and_200M_env_steps():
    reppo, ppo = _cfg("safe_reppo_pid.yaml"), _cfg("ppol_pid.yaml")
    assert reppo["env"] == ppo["env"]
    assert reppo["runner"]["cost_signal"] == ppo["runner"]["cost_signal"] == "rollout_rate"
    for k in PID_KEYS:
        assert reppo["algorithm"][k] == ppo["algorithm"][k], k
    reppo_steps = reppo["runner"]["max_iterations"] * reppo["runner"]["num_steps_per_env"] * 1024  # --num_envs 1024
    ppo_steps = ppo["runner"]["max_iterations"] * ppo["runner"]["num_steps_per_env"] * 4096
    for steps in (reppo_steps, ppo_steps):
        assert ENV_STEPS <= steps < ENV_STEPS * 1.001


def _build_pair():
    reppo, ppo = _cfg("safe_reppo_pid.yaml"), _cfg("ppol_pid.yaml")
    torch.manual_seed(0)
    pol = {k: v for k, v in reppo["policy"].items() if k != "class_name"}
    rp = SafeREPPOActorCritic(num_actor_obs=OBS, num_critic_obs=OBS, num_actions=G1_ACTIONS, num_costs=1, **pol)
    ra = SafeREPPO(rp, max_episode_length=1000, **{k: v for k, v in reppo["algorithm"].items() if k != "class_name"})
    pol = {k: v for k, v in ppo["policy"].items() if k != "class_name"}
    pp = ActorCriticCost(OBS, OBS, G1_ACTIONS, num_costs=1, **pol)
    pa = PPOL_PID(pp, **{k: v for k, v in ppo["algorithm"].items() if k != "class_name"})
    return ra, pa


def test_both_build_and_their_multipliers_rise_on_violation_and_come_back_down():
    ra, pa = _build_pair()
    assert ra.constraint_mode == "lagrangian" and ra.cost_limits == [25.0] and pa.cost_limits == [25.0]
    r_lam, p_lam = [], []
    for cost in [250.0] * 60 + [0.0] * 200:  # 10x the rescaled budget (early training), then a safe policy
        ra.pid.step([cost])
        pa.update_lagrangian_multipliers([torch.tensor(cost)])
        r_lam.append(ra.lambdas[0])
        p_lam.append(pa.lambdas[0])
    for lam in (r_lam, p_lam):
        assert max(lam[:60]) > 10.0  # rises while far over budget (P term + the integral, capped at 25)
        assert lam[-1] < 1.0  # the integral cap lets it come back down once the policy is safe
    assert r_lam == pytest.approx(p_lam, rel=1e-4, abs=1e-6)  # one PID: same multiplier for the same costs


@pytest.mark.parametrize("parent", ["safe_reppo_pid", "ppol_pid"])
def test_the_fall_variants_add_only_the_early_end_charge(parent):
    base, fall = _cfg(f"{parent}.yaml"), _cfg(f"{parent}_fall.yaml")
    assert fall["env"].pop("early_end_cost") is True and "early_end_cost" not in base["env"]
    assert fall["runner"].pop("experiment_name") == f"unitree_g1_{parent}_fall"
    base["runner"].pop("experiment_name")
    assert fall == base


def test_the_robust_variant_adds_only_the_fall_channel_and_stronger_pushes():
    fall, robust = _cfg("safe_reppo_pid_fall.yaml"), _cfg("safe_reppo_pid_robust.yaml")
    assert fall["env"].pop("early_end_cost") is True
    assert robust["env"].pop("fall_cost") == 25.0
    assert robust["env"].pop("push_scale") == 1.5 and robust["env"].pop("push_interval_s") == [2.5, 3.0]
    a = robust["algorithm"]
    assert a.pop("cost_limits") == [25.0, 250.0] and a.pop("pid_cost_limits") == [25.0, 0.0]
    assert a.pop("lambda_init") == [0.001, 0.001] and fall["algorithm"].pop("lambda_init") == [0.001]
    fall["algorithm"].pop("cost_limits")
    assert robust["runner"].pop("experiment_name") == "unitree_g1_safe_reppo_pid_robust"
    fall["runner"].pop("experiment_name")
    assert robust == fall


def test_the_robust_variant_builds_with_two_costs_and_one_fall_is_a_scaled_cost_of_3():
    cfg = _cfg("safe_reppo_pid_robust.yaml")
    torch.manual_seed(0)
    pol = {k: v for k, v in cfg["policy"].items() if k != "class_name"}
    rp = SafeREPPOActorCritic(num_actor_obs=OBS, num_critic_obs=OBS, num_actions=G1_ACTIONS, num_costs=2, **pol)
    ra = SafeREPPO(rp, max_episode_length=1000, **{k: v for k, v in cfg["algorithm"].items() if k != "class_name"})
    assert ra.pid_cost_limits == [25.0, 0.0]
    assert (ra.cost_scale * torch.tensor([25.0 / 6.0, 25.0])).tolist() == pytest.approx([5.0, 3.0])
    lam = [ra.pid.step([25.0, 25.0 * 0.05])[1] for _ in range(200)]  # on budget, 5% of episodes fall
    assert lam[-1] > lam[0] and lam[-1] == pytest.approx(min(25.0, 0.001 + 200 * 0.01 * 1.25) + 0.1 * 1.25, rel=0.02)
    assert ra.pid.step([25.0, 0.0])[1] > 2.0  # with a zero target the integral never unwinds: falls stay costly
