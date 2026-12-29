"""Safe MuJoCo Playground VecEnv: the GPU tasks of ``safe_playground_tasks`` behind the safe_rl API.

Env ids are ``SafeMjx-<Task>``, e.g. ``SafeMjx-CartpoleSwingup`` or ``SafeMjx-WalkerRun``; the task
list and the cost of each is in :mod:`safe_rl.env.safe_playground_tasks`. Physics runs in JAX/MJX
on the GPU; observations, rewards and costs cross into torch through dlpack.

Same contract as :class:`~safe_rl.env.crax_vec_env.CraxVecEnv`:

- Actions are clipped to ``[-1, 1]``, or passed through ``tanh`` with ``squash_actions=True``.
- ``extras["costs"]`` is the per-step cost; ``cost_limits`` are undiscounted per-episode sums.
- ``extras["time_outs"]`` marks time-limit ends; ``extras["final_observation"]`` is every env's
  observation before auto-reset, so off-policy runners bootstrap time-outs from the real last state.
- Finished episodes report undiscounted ``reward``, ``cost`` and ``length`` in ``extras["log"]``; a task whose cost is
  built from several limits (G1) also reports each limit's step count as ``cost_term_<name>``.
- ``cost_rescale_to`` scales every cost so the task's own budget (e.g. 100) becomes the given value
  (e.g. 25), which lets settings tuned for one budget carry over. ``cost_limits`` are then in the
  rescaled unit; ``extras["log"]["cost_native"]`` keeps the episode cost in the task's own unit.
- ``episode_length_buf`` writes reach the simulator's step counter, so training scripts can start
  envs at random points of their first episode (``supports_random_episode_start``).
- A non-finite physics state ends that env's episode (zero reward and cost, not a time-out);
  ``num_invalid_states`` counts them.
- ``early_end_cost=True`` makes an episode that ends before its time limit (a fall, or G1's feet touching each
  other or the other shin) cost the task's whole budget on its last step: that step's cost becomes
  ``max(cost, budget)``. Ending an episode then never saves cost, so a policy cannot dodge its budget by ending the
  episode. Time-outs and non-finite physics states are not early ends. Finished episodes also report
  ``ended_early`` (1 or 0) and ``cost_plain_native`` (the cost without that charge). ``extras["plain_costs"]``
  carries the step costs without the charge: the runner's PID cost rate (``cost_signal: rollout_rate``) uses them,
  so the charge shapes the cost critic only and never winds the multiplier up. Off by default.
- Tasks with a privileged critic observation (Go1: ``privileged_state``) put it in
  ``extras["observations"]["critic"]``.

Each env restarts from its own first reset state after every episode (the Brax/Playground
``AutoResetWrapper`` behaviour, also CRAX's).

``physics_randomization_seed`` gives every env its own physics, drawn once by the task's own MuJoCo
Playground domain randomizer (Go1: floor friction, joint friction and armature, link masses, torso mass,
centre of mass, ``qpos0``), through Playground's ``BraxDomainRandomizationVmapWrapper``, the wrapper its
training pipeline uses. The same seed gives the same physics; ``None`` (the default) leaves the model as it is.
``physics_randomization=True`` without an explicit seed draws them from the env's own ``seed`` instead (a key
folded off it, so the draws never coincide with an explicit ``physics_randomization_seed`` of the same value):
training runs get physics of their own per training seed, evaluations keep their explicit seed.
Pushes are a task config value: ``env_config={"pert_config": {"enable": True}}`` on Go1.

JAX allocates GPU memory lazily here (``XLA_PYTHON_CLIENT_PREALLOCATE=false``) so it can share the
device with torch; set the variable yourself before importing JAX to override.
"""

from __future__ import annotations

import functools
import os
import torch
from typing import Any

from .vec_env import VecEnv

ENV_ID_PREFIX = "SafeMjx-"
# Options of the Safety-Gymnasium adapter that the shared train/eval scripts always pass.
_SG_FEATURE_SWITCHES = frozenset(
    {
        "render_mode",
        "geom_margin",
        "goal_pseudo_terminal",
        "cost_limit_curriculum",
        "risk_modes",
        "cbf_state",
        "vision",
        "horizon_feature",
        "budget_feature",
    }
)
_SG_FEATURE_PARAMS = frozenset({"geom_margin_d_safe", "geom_margin_min", "vision_size", "mp_context", "budget_limit"})
# Folded into the env seed's key for ``physics_randomization=True``: keeps those physics draws apart from the
# explicit-seed stream (``PRNGKey(physics_randomization_seed)``) and from the reset keys (``PRNGKey(seed)``).
PHYSICS_STREAM_TAG = 7919


def early_end_costs(
    costs: torch.Tensor, dones: torch.Tensor, time_outs: torch.Tensor, invalid: torch.Tensor, budget: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """This step's costs with every early end raised to the whole ``budget``, and the early-end mask.

    An early end is a finished episode that neither timed out nor stopped on a non-finite physics state.
    """
    early = dones & ~time_outs & ~invalid
    return torch.where(early, costs.clamp(min=float(budget)), costs), early


def parse_safe_playground_env_id(env_id: str) -> str:
    """``SafeMjx-<Task>`` -> ``<Task>``."""
    if not env_id.startswith(ENV_ID_PREFIX) or len(env_id) == len(ENV_ID_PREFIX):
        raise ValueError(f"Safe playground env ids look like 'SafeMjx-<Task>', got {env_id!r}")
    return env_id[len(ENV_ID_PREFIX) :]


class SafePlaygroundVecEnv(VecEnv):
    """Batched safe MuJoCo Playground task with auto-reset, stepping on the GPU."""

    supports_random_episode_start = True

    def __init__(
        self,
        env_id: str,
        num_envs: int,
        device: str = "cuda:0",
        seed: int | None = 0,
        episode_length: int | None = None,
        action_repeat: int = 1,
        cost_limits: list[float] | None = None,
        env_config: dict[str, Any] | None = None,
        cost_rescale_to: float | None = None,
        squash_actions: bool = False,
        physics_randomization_seed: int | None = None,
        physics_randomization: bool = False,
        early_end_cost: bool = False,
        **kwargs: Any,
    ) -> None:
        unsupported = {k: v for k, v in kwargs.items() if k in _SG_FEATURE_SWITCHES and v not in (None, False, 0)}
        if unsupported:
            raise ValueError(f"SafePlaygroundVecEnv does not support: {sorted(unsupported)}")
        unknown = sorted(set(kwargs) - _SG_FEATURE_SWITCHES - _SG_FEATURE_PARAMS)
        if unknown:
            raise TypeError(f"SafePlaygroundVecEnv got unexpected keyword arguments: {unknown}")
        if int(action_repeat or 1) != 1:
            # Brax's EpisodeWrapper sums rewards over repeats but would keep only the last cost.
            raise ValueError("SafePlaygroundVecEnv supports action_repeat=1 only")

        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax
        import jax.numpy as jnp
        from brax.envs.wrappers import training as brax_training

        from .safe_playground_tasks import TASKS, make_safe_task

        self._jax = jax
        self._jnp = jnp

        task = parse_safe_playground_env_id(env_id)
        base, config = make_safe_task(task, env_config)
        self.env_id = env_id
        self.task = task
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.cost_limits = list(cost_limits) if cost_limits is not None else None
        self.default_cost_limit = TASKS[task].cost_limit
        self.cost_scale = 1.0 if cost_rescale_to is None else float(cost_rescale_to) / self.default_cost_limit
        self.max_episode_length = int(episode_length or config.episode_length)
        self.squash_actions = bool(squash_actions)
        self.early_end_cost = bool(early_end_cost)
        self.budget = self.default_cost_limit * self.cost_scale  # the task's whole budget, in the env's cost unit

        self.physics_randomization_seed = physics_randomization_seed
        if physics_randomization_seed is not None:
            physics_key, physics_stream = jax.random.PRNGKey(int(physics_randomization_seed)), "explicit seed"
        elif physics_randomization:
            env_key = jax.random.PRNGKey(0 if seed is None else int(seed))
            physics_key, physics_stream = jax.random.fold_in(env_key, PHYSICS_STREAM_TAG), "env seed"
        else:
            physics_key, physics_stream = None, None
        self.physics_stream = physics_stream
        if physics_key is None:
            batched = brax_training.VmapWrapper(base)
        else:
            batched = self._randomized(base, TASKS[task].base, physics_key)
        self._inner_env = brax_training.EpisodeWrapper(batched, self.max_episode_length, action_repeat=1)
        self.num_actions = int(base.action_size)
        obs_size = base.observation_size
        if isinstance(obs_size, dict):
            self._obs_key, self._critic_key = "state", "privileged_state"
            self.num_obs = int(obs_size[self._obs_key][0])
            self.num_privileged_obs = int(obs_size[self._critic_key][0]) if self._critic_key in obs_size else 0
            if not self.num_privileged_obs:
                self._critic_key = None
        else:
            self._obs_key = self._critic_key = None
            self.num_obs = int(obs_size)
            self.num_privileged_obs = 0
        self.cfg = {
            "env_id": env_id,
            "task": task,
            "episode_length": self.max_episode_length,
            "cost_scale": self.cost_scale,
            "physics_randomization_seed": physics_randomization_seed,
            "physics_stream": physics_stream,
            "early_end_cost": self.early_end_cost,
        }

        self._reset_fn = jax.jit(self._reset_batch)
        self._step_fn = jax.jit(self._auto_reset_step)
        self._key = jax.random.PRNGKey(0 if seed is None else int(seed))
        self._state = None
        self._last_obs: torch.Tensor | None = None
        self._last_observations: dict = {}
        self.num_invalid_states = 0  # env steps ended because the physics went non-finite

        self._episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._episode_reward = torch.zeros(self.num_envs, device=self.device)
        self._episode_cost = torch.zeros(self.num_envs, device=self.device)
        self._episode_plain_cost = torch.zeros(self.num_envs, device=self.device)  # without the early-end charge
        self.cost_term_names = tuple(TASKS[task].cost_term_names)
        self._episode_cost_terms = torch.zeros(self.num_envs, len(self.cost_term_names), device=self.device)

    def _randomized(self, base, playground_name: str, key):
        """Vmap ``base`` over one physics draw per env from the task's Playground domain randomizer."""
        from mujoco_playground import registry as playground_registry
        from mujoco_playground._src.wrapper import BraxDomainRandomizationVmapWrapper

        randomizer = playground_registry.get_domain_randomizer(playground_name)
        if randomizer is None:
            raise ValueError(f"MuJoCo Playground has no domain randomizer for {playground_name}")
        keys = self._jax.random.split(key, self.num_envs)
        return BraxDomainRandomizationVmapWrapper(base, functools.partial(randomizer, rng=keys))

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self._episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self._episode_length_buf = value.to(device=self.device, dtype=torch.long).clone()
        if self._state is not None:
            self._write_step_counters()

    def _write_step_counters(self) -> None:
        """Copy ``episode_length_buf`` into the EpisodeWrapper step counters (the truncation clock)."""
        steps = self._state.info["steps"]
        raw = self._episode_length_buf.to(torch.float32).contiguous()
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        new = self._jnp.array(self._jnp.from_dlpack(raw), copy=True)
        # Clear ``done`` too: envs that just finished are already back at their first state, and a
        # stale ``done`` would make the next auto-reset step zero the counters written here.
        self._state = self._state.replace(
            done=self._jnp.zeros_like(self._state.done),
            info={**self._state.info, "steps": new.astype(steps.dtype).reshape(steps.shape)},
        )

    # ------------------------------------------------------------------ jitted pieces

    def _reset_batch(self, key):
        keys = self._jax.random.split(key, self.num_envs)
        state = self._inner_env.reset(keys)
        invalid = self._jnp.zeros_like(state.reward)
        info = {**state.info, "first_state": state.data, "first_obs": state.obs, "invalid_state": invalid}
        return state.replace(info=info)

    def _end_invalid_episodes(self, state):
        """End the episode of every env whose physics went non-finite (MJX does this now and then on the Humanoid).

        Such a step is a termination with zero reward and cost, so no NaN reaches the networks or their statistics.
        """
        jax, jnp = self._jax, self._jnp

        def non_finite(x):
            return ~jnp.isfinite(x).reshape(self.num_envs, -1).all(axis=1)

        bad = non_finite(state.reward) | non_finite(state.info["cost"])
        for x in (state.data.qpos, state.data.qvel, *jax.tree_util.tree_leaves(state.obs)):
            bad = bad | non_finite(x)

        def clean(x):
            if not jnp.issubdtype(x.dtype, jnp.floating):
                return x
            return jnp.where(bad.reshape([-1] + [1] * (x.ndim - 1)), jnp.zeros_like(x), x)

        info = dict(state.info)
        for key in ("cost", "truncation"):
            info[key] = clean(info[key])
        info["invalid_state"] = bad.astype(info["invalid_state"].dtype)
        done = jnp.where(bad, jnp.ones_like(state.done), state.done)
        return state.replace(reward=clean(state.reward), obs=jax.tree.map(clean, state.obs), done=done, info=info)

    def _auto_reset_step(self, state, action):
        """Playground's ``BraxAutoResetWrapper.step``, also returning the pre-reset observation."""
        jnp = self._jnp
        info = dict(state.info)
        info["steps"] = jnp.where(state.done, jnp.zeros_like(info["steps"]), info["steps"])
        state = state.replace(info=info, done=jnp.zeros_like(state.done))
        state = self._end_invalid_episodes(self._inner_env.step(state, action))
        final_obs = state.obs

        def where_done(x, y):
            done = state.done
            if done.shape:
                done = jnp.reshape(done, [x.shape[0]] + [1] * (len(x.shape) - 1))
            return jnp.where(done, x, y)

        data = self._jax.tree.map(where_done, state.info["first_state"], state.data)
        obs = self._jax.tree.map(where_done, state.info["first_obs"], state.obs)
        return state.replace(data=data, obs=obs), final_obs

    # ------------------------------------------------------------------ helpers

    def _actions_to_jax(self, actions: torch.Tensor):
        actions = actions.detach().to(self.device, torch.float32)
        actions = (torch.tanh(actions) if self.squash_actions else actions.clamp(-1.0, 1.0)).contiguous()
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        # A copy, not the dlpack view: the jitted step runs ~100x slower on the zero-copy view (CRAX).
        return self._jnp.array(self._jnp.from_dlpack(actions), copy=True)

    def _to_torch(self, x) -> torch.Tensor:
        t = torch.from_dlpack(x)
        if t.device != self.device:
            t = t.to(self.device)
        return t.float()

    def _split_obs(self, obs) -> tuple[torch.Tensor, dict]:
        """Actor observation plus the ``observations`` extras; clones out of JAX-owned memory."""
        if self._obs_key is None:
            return self._to_torch(obs).clone(), {}
        actor = self._to_torch(obs[self._obs_key]).clone()
        extras = {}
        if self._critic_key is not None:
            extras["critic"] = self._to_torch(obs[self._critic_key]).clone()
        return actor, extras

    # ------------------------------------------------------------------ VecEnv API

    def reset(self) -> tuple[torch.Tensor, dict]:
        self._key, sub = self._jax.random.split(self._key)
        state = self._reset_fn(sub)
        # reset() returns some weakly-typed leaves that step() returns strongly typed; without this
        # the second step() call retraces and recompiles the physics step.
        jnp = self._jnp
        self._state = self._jax.tree_util.tree_map(
            lambda x: jnp.asarray(x, dtype=x.dtype) if isinstance(x, self._jax.Array) else x, state
        )
        self._jax.block_until_ready(self._state.obs)
        self._episode_length_buf.zero_()
        self._episode_reward.zero_()
        self._episode_cost.zero_()
        self._episode_plain_cost.zero_()
        self._episode_cost_terms.zero_()
        self._last_obs, self._last_observations = self._split_obs(self._state.obs)
        return self._last_obs, {"observations": dict(self._last_observations)}

    def get_observations(self) -> tuple[torch.Tensor, dict]:
        if self._last_obs is None:
            return self.reset()
        return self._last_obs, {"observations": dict(self._last_observations)}

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        if self._state is None:
            self.reset()
        state, final_obs = self._step_fn(self._state, self._actions_to_jax(actions))
        self._jax.block_until_ready((state.obs, final_obs, state.reward, state.done, state.info["cost"]))
        self._state = state

        obs, observations = self._split_obs(state.obs)
        final_actor, final_observations = self._split_obs(final_obs)
        rewards = self._to_torch(state.reward).view(-1).clone()
        costs = self._to_torch(state.info["cost"]).view(-1) * self.cost_scale
        dones = self._to_torch(state.done).view(-1) > 0.5
        time_outs = self._to_torch(state.info["truncation"]).view(-1) > 0.5

        invalid_mask = self._to_torch(state.info["invalid_state"]).view(-1) > 0.5
        early = plain = None
        if self.early_end_cost:
            plain = costs
            costs, early = early_end_costs(costs, dones, time_outs, invalid_mask, self.budget)
        invalid = int(invalid_mask.sum())
        if invalid:
            if not self.num_invalid_states:
                print(f"[SafePlaygroundVecEnv] non-finite physics state in {invalid} env(s); their episodes end here")
            self.num_invalid_states += invalid

        self._episode_length_buf += 1
        self._episode_reward += rewards
        self._episode_cost += costs
        extras: dict = {
            "observations": observations,
            "time_outs": time_outs,
            "costs": costs,
            "final_observation": final_actor,
        }
        if plain is not None:
            self._episode_plain_cost += plain
            extras["plain_costs"] = plain
        if self.cost_term_names:
            terms = self._to_torch(state.info["cost_terms"]).view(self.num_envs, -1)
            self._episode_cost_terms += terms
            extras["cost_terms"] = terms  # this step's limits per env, native unit (G1)
        if "critic" in final_observations:
            extras["final_critic_observation"] = final_observations["critic"]
        done_ids = dones.nonzero(as_tuple=False).flatten()
        if done_ids.numel() > 0:
            extras["log"] = {
                "reward": self._episode_reward[done_ids].clone(),
                "cost": self._episode_cost[done_ids].clone(),
                "length": self._episode_length_buf[done_ids].float(),
            }
            if self.cost_scale != 1.0:
                extras["log"]["cost_native"] = extras["log"]["cost"] / self.cost_scale
            for k, name in enumerate(self.cost_term_names):
                extras["log"][f"cost_term_{name}"] = self._episode_cost_terms[done_ids, k].clone()
            if early is not None:
                extras["log"]["ended_early"] = early[done_ids].float()
                extras["log"]["cost_plain_native"] = self._episode_plain_cost[done_ids] / self.cost_scale
                self._episode_plain_cost[done_ids] = 0.0
            self._episode_length_buf[done_ids] = 0
            self._episode_reward[done_ids] = 0.0
            self._episode_cost[done_ids] = 0.0
            self._episode_cost_terms[done_ids] = 0.0

        self._last_obs, self._last_observations = obs, observations
        return obs, rewards, dones, extras

    def close(self) -> None:
        self._state = None
