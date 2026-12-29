"""Safety cost for Unitree's G1 walking task (unitree_rl_mjlab ``Unitree-G1-Flat``, mjlab / MuJoCo-Warp, torch).

Unitree's task is left exactly as Unitree trains it (reward, observations, actuators, randomization, pushes,
command curriculum; the recipe they deploy on the real G1). On top, one unsafe-step cost, 1 if the humanoid breaks
any of four safety limits this control step (the four limits of the Playground G1 study, read from mjlab's sensors):

1. joint limits: a joint outside Unitree's soft joint limits (90% of its range; their ``joint_pos_limits`` term);
2. self-collision: any self-contact above 10 N in one of the step's physics substeps (Unitree's ``self_collision``
   sensor and threshold);
3. foot impact: a vertical foot force above 500 N (Playground's G1 contact-force limit);
4. posture: pelvis below 0.67 m (RSGF-RL's G1 walking limit; Unitree's start pose stands at 0.8 m) or torso tilted
   more than 0.8 rad (LIMBO's limit; Unitree ends an episode only past 70 deg).

The per-step cost is the max of the four (native units: unsafe steps per 1000-step episode, no dt scaling). Each
limit is also kept on its own in ``env.extras["cost_terms"]`` (columns in ``G1_COST_TERMS`` order) and its share of
envs is logged as ``Metrics/unsafe_<limit>``. Unitree's reward already penalizes self-collisions and joint limits;
it stays unchanged, so plain PPO trains Unitree's recipe and the cost only measures (or, for safe RL, constrains).

Needs unitree_rl_mjlab on the path (its ``ManagerBasedSafeRlEnv`` cost manager).
"""

from __future__ import annotations

import copy
import math

import torch

G1_COST_TERMS = ("joint_limits", "self_collision", "foot_impact", "posture")
G1_MIN_PELVIS_HEIGHT = 0.67  # m
G1_MAX_TILT = 0.8  # rad
G1_FOOT_IMPACT_N = 500.0
G1_SELF_CONTACT_N = 10.0
TORSO_BODY = "torso_link"
SELF_COLLISION_SENSOR = "self_collision"
FEET_SENSOR = "feet_ground_contact"


def _torso_up_z(robot) -> torch.Tensor:
    """z of the torso's up axis in the world frame (1 upright, cos(tilt) in general), from its wxyz quaternion."""
    ids, _ = robot.find_bodies(TORSO_BODY)
    q = robot.data.body_link_quat_w[:, ids[0]]
    return 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)


def g1_unsafe_terms(env) -> torch.Tensor:
    """(num_envs, 4) float 0/1 per safety limit for the current state."""
    robot = env.scene["robot"]
    q = robot.data.joint_pos
    lim = robot.data.soft_joint_pos_limits
    joint_limits = ((q < lim[..., 0]) | (q > lim[..., 1])).any(dim=1)

    contact = env.scene[SELF_COLLISION_SENSOR].data
    if contact.force_history is not None:  # [B, N, H, 3]: every physics substep of the control step
        self_collision = (contact.force_history.norm(dim=-1) > G1_SELF_CONTACT_N).flatten(1).any(dim=1)
    else:
        self_collision = (contact.force.norm(dim=-1) > G1_SELF_CONTACT_N).any(dim=1)

    feet = env.scene[FEET_SENSOR].data.force  # [B, 2, 3] net ground force per foot
    foot_impact = (feet[..., 2].abs() > G1_FOOT_IMPACT_N).any(dim=1)

    pelvis_z = robot.data.root_link_pos_w[:, 2]
    posture = (pelvis_z < G1_MIN_PELVIS_HEIGHT) | (_torso_up_z(robot) < math.cos(G1_MAX_TILT))
    return torch.stack([joint_limits, self_collision, foot_impact, posture], dim=1).float()


def g1_unsafe_step(env) -> torch.Tensor:
    """1 if any of the four limits is broken this step; the terms go to ``extras["cost_terms"]`` and the log."""
    terms = g1_unsafe_terms(env)
    env.extras["cost_terms"] = terms
    log = env.extras.setdefault("log", {})
    for k, name in enumerate(G1_COST_TERMS):
        log[f"Metrics/unsafe_{name}"] = terms[:, k].mean()
    return terms.max(dim=1).values


def make_safe_g1_cfg(env_cfg, cost_limit: float):
    """Unitree's env cfg with the unsafe-step cost attached (cost manager of unitree_rl_mjlab, native units)."""
    from src.envs import as_safe_rl_cfg
    from src.managers.cost_manager import CostTermCfg

    costs = {"unsafe_step": CostTermCfg(func=g1_unsafe_step, weight=1.0, cost_limit=float(cost_limit))}
    return as_safe_rl_cfg(env_cfg, costs, scale_costs_by_dt=False)


def scale_g1_pushes(env_cfg, factor: float, interval_s) -> None:
    """Stronger, more frequent pushes on this cfg only: every push velocity range times ``factor``, one push every
    ``interval_s`` (a copied event term and events dict, so no shared default changes)."""
    if "push_robot" not in env_cfg.events:
        raise ValueError("this env cfg has no push_robot event")
    term = copy.deepcopy(env_cfg.events["push_robot"])
    term.params = dict(term.params)
    term.params["velocity_range"] = {
        k: (lo * factor, hi * factor) for k, (lo, hi) in term.params["velocity_range"].items()
    }
    term.interval_range_s = tuple(float(t) for t in interval_s)
    env_cfg.events = dict(env_cfg.events)
    env_cfg.events["push_robot"] = term
