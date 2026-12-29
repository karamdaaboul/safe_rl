"""CRAX VecEnv: GPU-parallel safe-RL tasks from CRAX behind the safe_rl ``VecEnv`` API.

`CRAX <https://github.com/TTomilin/CRAX>`_ is a JAX/MJX safe-RL benchmark (Safety-Gym style
navigation, velocity, height, pathway, lift and reach tasks). Physics stays on the GPU in JAX;
observations, rewards and costs cross into torch through dlpack without a host copy.

Env ids take the form ``Crax-<crax_env_name>[-L<level>]``::

    Crax-safe_goal_point-L1      # Point Goal, difficulty level 1
    Crax-safe_velocity_ant-L2    # Ant Velocity, level 2
    Crax-safe_reacher            # level 1 (the default)

Conventions:

- Actions are clipped to ``[-1, 1]`` (the CRAX action space).
- ``extras["costs"]`` holds the per-step safety cost (``state.info["cost"]``); the CRAX bound is an
  undiscounted episodic sum (25 in the paper), the same convention as Safety-Gymnasium
  ``cost_limits``.
- ``extras["time_outs"]`` marks time-limit terminations (CRAX ``info["truncation"]``).
- ``extras["final_observation"]`` holds every env's observation *before* auto-reset, so off-policy
  runners bootstrap time-outs from the real last state. CRAX's own ``AutoResetWrapper`` drops it,
  so this adapter runs the same reset logic itself (see ``_auto_reset_step``).
- Finished episodes report their undiscounted totals in ``extras["log"]`` (``reward``, ``cost``,
  ``length``) like the Safety-Gymnasium adapter.
- ``horizon_feature=True`` appends ``u = (T - t)/T`` to the observation (FH-DCMPO's finite-horizon
  input, same convention as ``HorizonAugmentedVecEnv``: ``u = 0`` on the final observation of a
  time-out, ``u = 1`` after a reset).
- Episode length defaults to the task's own (1000 Goal/Button/Circle/Height, 2000 Push/Pathway/
  Velocity, 500 Lift, 200 Reach).

JAX allocates GPU memory lazily here (``XLA_PYTHON_CLIENT_PREALLOCATE=false``) so it can share the
device with torch; set the variable yourself before importing JAX to override.
"""

from __future__ import annotations

import os
import re
import torch
from typing import Any

from .vec_env import VecEnv

ENV_ID_PREFIX = "Crax-"
# Seed offset of the evaluation twin, so evaluation never replays the training env's reset stream.
EVAL_SEED_OFFSET = 10_000
# Layout fields a CRAX env keeps in ``state.info`` next to the simulator state. Costs and goal rewards
# are computed from these, so a new start state needs them swapped together with it.
_LAYOUT_INFO_KEYS = ("hazard_positions", "goal_positions", "last_dist_goal")
# Safety-Gymnasium adapter options the shared scripts always pass (see ``make_env`` callers).
_SG_FEATURE_SWITCHES = frozenset(
    {"render_mode", "geom_margin", "goal_pseudo_terminal", "cost_limit_curriculum", "risk_modes", "cbf_state", "vision"}
)
_SG_FEATURE_PARAMS = frozenset({"geom_margin_d_safe", "geom_margin_min", "vision_size", "mp_context"})
_ENV_ID_RE = re.compile(r"^(?P<name>[a-z0-9_]+?)(?:-L(?P<level>[123]))?$")


def parse_crax_env_id(env_id: str) -> tuple[str, int | None]:
    """Split ``Crax-<name>[-L<level>]`` into the CRAX env name and difficulty level."""
    if not env_id.startswith(ENV_ID_PREFIX):
        raise ValueError(f"CRAX env ids start with {ENV_ID_PREFIX!r}, got {env_id!r}")
    match = _ENV_ID_RE.match(env_id[len(ENV_ID_PREFIX) :])
    if match is None:
        raise ValueError(f"Malformed CRAX env id {env_id!r}; expected 'Crax-<env_name>[-L<1|2|3>]'")
    level = match.group("level")
    return match.group("name"), int(level) if level is not None else None


class CraxVecEnv(VecEnv):
    """Batched CRAX environment with auto-reset, stepping on the GPU."""

    def __init__(
        self,
        env_id: str,
        num_envs: int,
        device: str = "cuda:0",
        seed: int | None = 0,
        level: int | None = None,
        episode_length: int | None = None,
        action_repeat: int = 1,
        cost_limits: list[float] | None = None,
        env_kwargs: dict[str, Any] | None = None,
        horizon_feature: bool = False,
        budget_feature: bool = False,
        budget_limit: float | None = None,
        num_eval_envs: int = 128,
        layout_refresh_steps: int = 0,
        **kwargs: Any,
    ) -> None:
        # Everything needed to build the evaluation twin lazily (see ``eval_env``).
        self._num_eval_envs = int(num_eval_envs)
        self._eval_env: CraxVecEnv | None = None
        self._eval_twin_kwargs = {
            "env_id": env_id,
            "device": device,
            "seed": (0 if seed is None else int(seed)) + EVAL_SEED_OFFSET,
            "level": level,
            "episode_length": episode_length,
            "action_repeat": action_repeat,
            "cost_limits": cost_limits,
            "env_kwargs": env_kwargs,
            "horizon_feature": horizon_feature,
            "num_eval_envs": 0,  # the twin never builds a twin of its own
        }
        # CRAX's auto-reset returns every env to its first start state, so a run sees ``num_envs`` layouts
        # and no others. N > 0 draws new start states every N steps; running episodes are not cut, an
        # env takes its new layout at its next reset. 0 keeps CRAX's behaviour.
        self._layout_refresh_steps = int(layout_refresh_steps)
        self._steps_since_refresh = 0
        if budget_feature:
            raise ValueError("CraxVecEnv does not implement budget_feature; only horizon_feature is supported")
        del budget_limit
        # Options of the Safety-Gymnasium adapter arrive from the shared train/eval scripts. Their
        # parameters (``geom_margin_d_safe``, ``vision_size``, ...) are ignored; switching a feature
        # on is an error rather than a silent no-op.
        unsupported = {k: v for k, v in kwargs.items() if k in _SG_FEATURE_SWITCHES and v not in (None, False, 0)}
        if unsupported:
            raise ValueError(f"CraxVecEnv does not support: {sorted(unsupported)}")
        unknown = sorted(set(kwargs) - _SG_FEATURE_SWITCHES - _SG_FEATURE_PARAMS)
        if unknown:
            raise TypeError(f"CraxVecEnv got unexpected keyword arguments: {unknown}")

        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax
        import jax.numpy as jnp
        from crax import envs as crax_envs

        self._jax = jax
        self._jnp = jnp

        name, id_level = parse_crax_env_id(env_id)
        if level is not None and id_level is not None and int(level) != id_level:
            raise ValueError(f"level={level} conflicts with env id {env_id!r}")
        level = int(level) if level is not None else id_level
        if level is None and crax_envs.supports_difficulty(name):
            level = 1

        self.env_id = env_id
        self.level = level
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.cost_limits = list(cost_limits) if cost_limits is not None else None

        # Episode + Vmap wrappers only; auto-reset is done in ``_auto_reset_step`` so the
        # pre-reset observation survives. ``AutoResetWrapper`` is kept for its ``reset``, which
        # records the ``first_obs``/``first_pipeline_state`` the reset logic restores.
        from crax.envs.wrappers.training import AutoResetWrapper

        inner = crax_envs.create(
            name,
            episode_length=episode_length,
            action_repeat=int(action_repeat),
            auto_reset=False,
            batch_size=self.num_envs,
            level=level,
            **(env_kwargs or {}),
        )
        self._inner_env = inner
        self._env = AutoResetWrapper(inner)
        base = crax_envs.get_environment(name, level=level, **(env_kwargs or {}))
        if episode_length is None:
            episode_length = getattr(base, "episode_length", None)
        if episode_length is None:
            raise ValueError(f"CRAX env {name!r} has no default episode length; pass episode_length")
        # CRAX counts raw simulator steps (``info['steps']`` advances by ``action_repeat``); the
        # runner, ``episode_length_buf`` and the horizon feature count agent steps.
        self._action_repeat = int(action_repeat)
        self.max_episode_length = -(-int(episode_length) // self._action_repeat)
        self.num_actions = int(self._env.action_size)
        self.horizon_feature = bool(horizon_feature)
        self.num_obs = int(self._env.observation_size) + int(self.horizon_feature)
        self.num_privileged_obs = 0
        self.cfg = {"env_id": env_id, "crax_name": name, "level": level, "episode_length": self.max_episode_length}

        self._reset_fn = jax.jit(self._env.reset)
        self._step_fn = jax.jit(self._auto_reset_step)
        self._key = jax.random.PRNGKey(0 if seed is None else int(seed))
        self._state = None
        self._last_obs: torch.Tensor | None = None

        self._episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._episode_reward = torch.zeros(self.num_envs, device=self.device)
        self._episode_cost = torch.zeros(self.num_envs, device=self.device)

    # All envs reset together, so without help every episode ends on the same step. Runners then see
    # finished episodes only once per episode length, and constraint controllers act on a stale
    # episodic cost for many updates in a row. Training scripts should desynchronise the first
    # episodes by assigning random step counts to ``episode_length_buf`` (rsl_rl's
    # ``init_at_random_ep_len``); this flag advertises that the assignment reaches the simulator.
    supports_random_episode_start = True

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self._episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self._episode_length_buf = value.to(device=self.device, dtype=torch.long).clone()
        if self._state is not None:
            self._write_step_counters()

    def _write_step_counters(self) -> None:
        """Copy ``episode_length_buf`` into CRAX's per-env step counters (the truncation clock)."""
        steps = self._state.info["steps"]
        raw = (self._episode_length_buf * self._action_repeat).to(torch.float32).contiguous()
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        new = self._jnp.array(self._jnp.from_dlpack(raw), copy=True)
        info = dict(self._state.info)
        info["steps"] = new.astype(steps.dtype).reshape(steps.shape)
        self._state = self._state.replace(info=info)

    def _auto_reset_step(self, state, action):
        """``AutoResetWrapper.step`` (crax/envs/wrappers/training.py), also returning the pre-reset obs."""
        jnp = self._jnp
        info = dict(state.info)
        info["steps"] = jnp.where(state.done, jnp.zeros_like(info["steps"]), info["steps"])
        state = state.replace(info=info, done=jnp.zeros_like(state.done))
        state = self._inner_env.step(state, action)
        final_obs = state.obs

        def where_done(x, y):
            done = state.done
            if done.shape:
                done = jnp.reshape(done, [x.shape[0]] + [1] * (len(x.shape) - 1))
            return jnp.where(done, x, y)

        pipeline_state = self._jax.tree.map(where_done, state.info["first_pipeline_state"], state.pipeline_state)
        obs = self._jax.tree.map(where_done, state.info["first_obs"], state.obs)
        if "first_layout" in state.info:  # layout refresh on, see ``_refresh_layouts``
            layout = {k: where_done(v, state.info[k]) for k, v in state.info["first_layout"].items()}
            state = state.replace(info={**state.info, **layout})
        return state.replace(pipeline_state=pipeline_state, obs=obs), final_obs

    def _layout_info(self, info: dict) -> dict:
        return {k: info[k] for k in _LAYOUT_INFO_KEYS if k in info}

    def _refresh_layouts(self) -> None:
        """Replace the start states that the auto-reset restores by freshly sampled ones."""
        jnp = self._jnp
        self._key, sub = self._jax.random.split(self._key)
        fresh = self._reset_fn(sub).info
        info = dict(self._state.info)
        fresh = {**fresh, "first_layout": self._layout_info(fresh)}
        for name in ("first_pipeline_state", "first_obs", "first_layout"):
            # Same dtypes as before (see ``reset``), or the jitted step would compile again.
            info[name] = self._jax.tree_util.tree_map(
                lambda new, old: jnp.asarray(new, dtype=old.dtype) if isinstance(old, self._jax.Array) else new,
                fresh[name],
                info[name],
            )
        self._state = self._state.replace(info=info)

    def _append_horizon(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.horizon_feature:
            return obs
        from safe_rl.extensions.fh_cost import normalized_remaining_horizon

        u = normalized_remaining_horizon(self._episode_length_buf, self.max_episode_length).to(obs.dtype)
        return torch.cat([obs, u], dim=-1)

    @property
    def eval_env(self) -> CraxVecEnv | None:
        """A second, independently seeded env of the same task for evaluation, built on first use.

        Evaluating on the training env would reset all its envs together, undoing the random
        episode starts, and hand the runner a rollout that begins at t = 0. None when
        ``num_eval_envs`` is 0.
        """
        if self._num_eval_envs <= 0:
            return None
        if self._eval_env is None:
            self._eval_env = CraxVecEnv(num_envs=self._num_eval_envs, **self._eval_twin_kwargs)
        return self._eval_env

    # ------------------------------------------------------------------ helpers

    def _actions_to_jax(self, actions: torch.Tensor):
        actions = actions.detach().to(self.device, torch.float32).clamp(-1.0, 1.0).contiguous()
        if self.device.type == "cuda":
            # JAX reads the buffer on its own stream: torch must have finished writing it.
            torch.cuda.current_stream(self.device).synchronize()
        # Copy out of the dlpack view. Feeding the zero-copy view straight into the jitted step
        # costs ~100x per call (measured: 1.8 s vs 17 ms per step for 2048 envs), so one small
        # device-to-device copy is by far the cheaper option.
        return self._jnp.array(self._jnp.from_dlpack(actions), copy=True)

    def _to_torch(self, x) -> torch.Tensor:
        t = torch.from_dlpack(x)
        if t.device != self.device:
            t = t.to(self.device)
        return t.float()

    # ------------------------------------------------------------------ VecEnv API

    def reset(self) -> tuple[torch.Tensor, dict]:
        self._key, sub = self._jax.random.split(self._key)
        state = self._reset_fn(sub)
        # reset() returns some weakly-typed leaves (e.g. info["cost"]) that step() returns strongly
        # typed; without this the second step() call retraces and recompiles the whole physics step.
        jnp = self._jnp
        self._state = self._jax.tree_util.tree_map(
            lambda x: jnp.asarray(x, dtype=x.dtype) if isinstance(x, self._jax.Array) else x, state
        )
        if self._layout_refresh_steps > 0:
            info = self._state.info
            self._state = self._state.replace(info={**info, "first_layout": self._layout_info(info)})
            self._steps_since_refresh = 0
        self._jax.block_until_ready(self._state.obs)
        self._episode_length_buf.zero_()
        self._episode_reward.zero_()
        self._episode_cost.zero_()
        self._last_obs = self._append_horizon(self._to_torch(self._state.obs).clone())
        return self._last_obs, {"observations": {}}

    def get_observations(self) -> tuple[torch.Tensor, dict]:
        if self._last_obs is None:
            return self.reset()
        return self._last_obs, {"observations": {}}

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        if self._state is None:
            self.reset()
        if self._layout_refresh_steps > 0:
            self._steps_since_refresh += 1
            if self._steps_since_refresh >= self._layout_refresh_steps:
                self._steps_since_refresh = 0
                self._refresh_layouts()
        state, final_obs = self._step_fn(self._state, self._actions_to_jax(actions))
        self._jax.block_until_ready((state.obs, final_obs, state.reward, state.done, state.info["cost"]))
        self._state = state

        # .clone(): the runner keeps these tensors across steps; never alias JAX-owned buffers.
        obs = self._to_torch(state.obs).clone()
        final_obs = self._to_torch(final_obs).clone()
        rewards = self._to_torch(state.reward).view(-1).clone()
        costs = self._to_torch(state.info["cost"]).view(-1).clone()
        dones = self._to_torch(state.done).view(-1) > 0.5
        time_outs = self._to_torch(state.info["truncation"]).view(-1) > 0.5

        self._episode_length_buf += 1
        self._episode_reward += rewards
        self._episode_cost += costs
        # Stamped before the done block zeroes the counters: a time-out's final obs reads u = 0.
        final_obs = self._append_horizon(final_obs)
        extras: dict = {"observations": {}, "time_outs": time_outs, "costs": costs, "final_observation": final_obs}
        done_ids = dones.nonzero(as_tuple=False).flatten()
        if done_ids.numel() > 0:
            extras["log"] = {
                "reward": self._episode_reward[done_ids].clone(),
                "cost": self._episode_cost[done_ids].clone(),
                "length": self._episode_length_buf[done_ids].float(),
            }
            self._episode_length_buf[done_ids] = 0
            self._episode_reward[done_ids] = 0.0
            self._episode_cost[done_ids] = 0.0

        obs = self._append_horizon(obs)
        self._last_obs = obs
        return obs, rewards, dones, extras

    def close(self) -> None:
        self._state = None
        if self._eval_env is not None:
            self._eval_env.close()
            self._eval_env = None
