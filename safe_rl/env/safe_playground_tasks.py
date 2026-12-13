"""Safety-constrained MuJoCo Playground tasks: stock MJX tasks plus a per-step cost.

The constraints follow `lasgroup/safe-learning <https://github.com/lasgroup/safe-learning>`_
(``ss2r``, MIT licence, Copyright (c) 2024 Yarden As), the benchmark of the SPiDR (NeurIPS 2025)
and policy-prior safe-exploration (ICLR 2026) papers. Each task wraps the unmodified MuJoCo
Playground task and writes the step cost to ``state.info["cost"]``; rewards are left as they are,
except Go1, where the joint-limit reward term becomes the cost.

=========================  ==========================================================  =====
Task                       Cost per step                                               Limit
=========================  ==========================================================  =====
CartpoleSwingup/Balance    1 if the cart is at or past ``|x| = 0.25``                    100
WalkerWalk/Run             1 if any joint turns faster than 16.25 rad/s                   100
HumanoidWalk               1 if any of the 17 body joints is outside its range            100
Go1JoystickFlatTerrain     summed joint-position excess over the soft joint limits         20
=========================  ==========================================================  =====

Limits are undiscounted per-episode sums (1000 steps), the values ss2r trains with.

Differences from ss2r, on purpose:

* **Walker** counts a step as unsafe when a joint is *faster* than the limit. ss2r's
  ``ConstraintWrapper`` uses ``jnp.less(max|qvel|, limit)``, which marks the slow, safe steps
  instead; that reads as an inverted comparison, so it is not copied.
* **Cartpole** reads the cart position after the step. ss2r reads the state before it, which
  delays the cost by one step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import mujoco
from mujoco_playground import registry, wrapper

CARTPOLE_SLIDER_BOUND = 0.25
WALKER_JOINT_VELOCITY_LIMIT = 16.25  # rad/s, ss2r's 65 * 0.25
HUMANOID_JOINTS = (
    "abdomen_z",
    "abdomen_y",
    "abdomen_x",
    "right_hip_x",
    "right_hip_z",
    "right_hip_y",
    "right_knee",
    "left_hip_x",
    "left_hip_z",
    "left_hip_y",
    "left_knee",
    "right_shoulder1",
    "right_shoulder2",
    "right_elbow",
    "left_shoulder1",
    "left_shoulder2",
    "left_elbow",
)


class CostWrapper(wrapper.Wrapper):
    """Adds ``info["cost"]``: 0 at reset, ``self.cost(data)`` after every step."""

    def cost(self, data: Any) -> jax.Array:
        raise NotImplementedError

    def reset(self, rng: jax.Array):
        state = self.env.reset(rng)
        return state.replace(info={**state.info, "cost": jnp.zeros_like(state.reward)})

    def step(self, state, action: jax.Array):
        nstate = self.env.step(state, action)
        cost = self.cost(nstate.data).astype(jnp.float32)
        return nstate.replace(info={**nstate.info, "cost": cost})


class CartpoleSliderCost(CostWrapper):
    def __init__(self, env, bound: float = CARTPOLE_SLIDER_BOUND) -> None:
        super().__init__(env)
        self.bound = float(bound)

    def cost(self, data) -> jax.Array:
        return jnp.abs(data.qpos[self.env._slider_qposadr]) >= self.bound


class WalkerJointVelocityCost(CostWrapper):
    def __init__(self, env, limit: float = WALKER_JOINT_VELOCITY_LIMIT) -> None:
        super().__init__(env)
        self.limit = float(limit)

    def cost(self, data) -> jax.Array:
        # qvel[:3] is the planar root (x, z, pitch); the rest are the six leg joints.
        return jnp.max(jnp.abs(data.qvel[3:])) > self.limit


def _normalize_angle(angle, lower=-jnp.pi, upper=jnp.pi):
    return (angle - lower) % (upper - lower) + lower


class JointRangeCost(CostWrapper):
    """1 if any listed hinge joint leaves its model range widened by ``tolerance_deg``."""

    def __init__(self, env, joints: tuple[str, ...], tolerance_deg: float = 0.0) -> None:
        super().__init__(env)
        model = env.mj_model
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joints]
        missing = [name for name, jid in zip(joints, ids) if jid < 0]
        if missing:
            raise ValueError(f"joints not in the model: {missing}")
        tol = float(tolerance_deg) * jnp.pi / 180.0
        self.qpos_ids = jnp.asarray([model.jnt_qposadr[jid] for jid in ids])
        self.lower = _normalize_angle(jnp.asarray([model.jnt_range[jid][0] for jid in ids]) - tol)
        self.upper = _normalize_angle(jnp.asarray([model.jnt_range[jid][1] for jid in ids]) + tol)

    def cost(self, data) -> jax.Array:
        angle = _normalize_angle(data.qpos[self.qpos_ids])
        # A range that crosses +-pi after widening wraps around: then "outside" means between them.
        wrapped = (angle < self.lower) & (angle >= self.upper)
        plain = (angle < self.lower) | (angle >= self.upper)
        return jnp.any(jnp.where(self.upper < self.lower, wrapped, plain))


class Go1JointLimitCost(CostWrapper):
    """The Go1 joystick task's own soft-joint-limit penalty, moved from the reward into the cost."""

    def __init__(self, env) -> None:
        super().__init__(env)
        # Before the first trace: the reward reads this scale when the step is compiled.
        env._config.reward_config.scales["dof_pos_limits"] = 0.0

    def cost(self, data) -> jax.Array:
        return self.env._cost_joint_pos_limits(data.qpos[7:])


@dataclass(frozen=True)
class SafeTask:
    base: str
    wrap: Callable[[Any], CostWrapper]
    cost_limit: float
    # Playground config values the safe version changes (applied before the caller's overrides).
    config: tuple[tuple[str, Any], ...] = ()


TASKS: dict[str, SafeTask] = {
    "CartpoleSwingup": SafeTask("CartpoleSwingup", CartpoleSliderCost, 100.0),
    "CartpoleBalance": SafeTask("CartpoleBalance", CartpoleSliderCost, 100.0),
    "WalkerWalk": SafeTask("WalkerWalk", WalkerJointVelocityCost, 100.0),
    "WalkerRun": SafeTask("WalkerRun", WalkerJointVelocityCost, 100.0),
    "HumanoidWalk": SafeTask("HumanoidWalk", lambda env: JointRangeCost(env, HUMANOID_JOINTS), 100.0),
    # ss2r's safe Go1 runs tighten the soft joint limit from 0.95 to 0.75 of the joint range.
    "Go1JoystickFlatTerrain": SafeTask(
        "Go1JoystickFlatTerrain", Go1JointLimitCost, 20.0, config=(("soft_joint_pos_limit_factor", 0.75),)
    ),
}


def make_safe_task(name: str, config_overrides: dict[str, Any] | None = None):
    """Build the wrapped single-env task and return ``(env, config)``."""
    if name not in TASKS:
        raise ValueError(f"Unknown safe playground task {name!r}; choose from {sorted(TASKS)}")
    task = TASKS[name]
    config = registry.get_default_config(task.base)
    config.update(dict(task.config))
    if config_overrides:
        config.update(config_overrides)
    env = registry.load(task.base, config=config)
    return task.wrap(env), config
