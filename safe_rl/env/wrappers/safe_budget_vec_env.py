"""Safe-RL extras of the Playground adapter for any safe VecEnv (used for Unitree's G1 on mjlab).

``SafePlaygroundVecEnv`` and ``BudgetPlaygroundVecEnv`` give the Playground tasks four things the Safe-REPPO
configs rely on; this wrapper gives them to a VecEnv that returns one per-step cost in ``extras["costs"]``
(``MjlabVecEnv``), with the same definitions:

* ``cost_rescale_to``: every cost is multiplied by ``cost_rescale_to / d`` so the budget ``d`` becomes that value
  (the PID gains of the Safe-REPPO configs are set for a budget of 25); ``cost_limits`` reads the rescaled budget.
* ``early_end_cost``: an episode that ends early (a termination, not a time-out) costs at least the whole budget
  (``early_end_costs`` of the Playground adapter); the plain cost stays in ``extras["plain_costs"]``, which the
  runner's PID reads.
* ``fall_cost``: a second cost channel that is ``fall_cost`` on the step an episode ends early (a fall) and 0
  otherwise, with a target of 0 (``cost_limits == [budget, 0.0]``); ``cost_scale_refs`` gives the positive cost scale
  Safe REPPO needs for it (``10 * fall_cost``, so one fall is a scaled cost of ``3`` at gamma 0.97 and T 1000).
  It replaces the ``early_end_cost`` charge (the two cannot be combined).
* ``horizon_feature`` + ``budget_feature``: the columns ``[tau, b]`` (time left, budget left; ``budget_features``
  of the Playground wrapper) are appended to the actor and critic observations, with the pre-reset values on the
  final observations.
* per-episode logs: ``cost`` (env unit), ``cost_native``, ``ended_early``, ``cost_plain_native`` and
  ``cost_term_<name>`` (the limits behind the cost, from ``extras["cost_terms"]``), next to the env's own logs.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch

from ..safe_playground_vec_env import early_end_costs
from ..vec_env import VecEnv
from .budget_playground_vec_env import NUM_BUDGET_FEATURES, budget_features


class SafeBudgetVecEnv(VecEnv):
    def __init__(
        self,
        env: Any,
        budget: float,
        cost_rescale_to: float | None = None,
        horizon_feature: bool = False,
        budget_feature: bool = False,
        early_end_cost: bool = False,
        cost_term_names: Sequence[str] = (),
        fall_cost: float | None = None,
    ) -> None:
        if horizon_feature != budget_feature:
            raise ValueError("append both columns or neither: the budget left means nothing without the time left")
        if float(budget) <= 0.0:
            raise ValueError(f"budget must be positive; got {budget}")
        if fall_cost is not None and (float(fall_cost) <= 0.0 or early_end_cost):
            raise ValueError("fall_cost must be positive and replaces early_end_cost (do not set both)")
        self.env = env
        self.num_envs = env.num_envs
        self.num_actions = env.num_actions
        self.max_episode_length = int(env.max_episode_length)
        self.device = env.device
        self.step_dt = float(getattr(env, "step_dt", 0.0))
        self.cfg = getattr(env, "cfg", None)
        self.features = bool(horizon_feature)
        self.early_end_cost = bool(early_end_cost)
        self.native_budget = float(budget)
        self.cost_scale = 1.0 if cost_rescale_to is None else float(cost_rescale_to) / self.native_budget
        self.budget = self.native_budget * self.cost_scale
        self.fall_cost = None if fall_cost is None else float(fall_cost)
        self.cost_limits = [self.budget] + ([0.0] if self.fall_cost else [])  # the PID targets
        self.cost_scale_refs = [self.budget] + ([10.0 * self.fall_cost] if self.fall_cost else [])
        self.cost_term_names = tuple(cost_term_names)
        extra = NUM_BUDGET_FEATURES if self.features else 0
        # MjlabVecEnv has no num_obs (the runner reads sizes from the observations), so read it off one observation.
        num_obs = getattr(env, "num_obs", None)
        if num_obs is None:
            num_obs = env.get_observations()[0].shape[-1]
        self.num_obs = int(num_obs) + extra
        self.num_privileged_obs = int(getattr(env, "num_privileged_obs", 0) or 0)
        if self.num_privileged_obs:
            self.num_privileged_obs += extra
        n, dev = self.num_envs, self.device
        self._episode_cost = torch.zeros(n, device=dev)  # env unit, with any early-end charge (the budget input)
        self._episode_plain = torch.zeros(n, device=dev)
        self._episode_terms = torch.zeros(n, max(len(self.cost_term_names), 1), device=dev)
        self._last: tuple[torch.Tensor, dict] | None = None

    # ------------------------------------------------------------------ pass-through
    @property
    def unwrapped(self) -> Any:
        return getattr(self.env, "unwrapped", self.env)

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.env.episode_length_buf = value

    def enable_final_observations(self, *args, **kwargs) -> None:
        self.env.enable_final_observations(*args, **kwargs)

    def close(self) -> None:
        self.env.close()

    # ------------------------------------------------------------------ features
    def _features(self, steps: torch.Tensor, cost: torch.Tensor) -> torch.Tensor:
        return budget_features(steps, cost, self.max_episode_length, self.budget)

    def _augment(self, obs: torch.Tensor, extras: dict, feats: torch.Tensor) -> tuple[torch.Tensor, dict]:
        if not self.features:
            return obs, extras
        observations = dict(extras.get("observations", {}))
        if "critic" in observations:
            observations["critic"] = torch.cat([observations["critic"], feats.to(observations["critic"].dtype)], -1)
        extras = {**extras, "observations": observations}
        return torch.cat([obs, feats.to(obs.dtype)], dim=-1), extras

    # ------------------------------------------------------------------ VecEnv API
    def reset(self) -> tuple[torch.Tensor, dict]:
        obs, extras = self.env.reset()
        self._episode_cost.zero_()
        self._episode_plain.zero_()
        self._episode_terms.zero_()
        self._last = self._augment(obs, extras, self._features(self.episode_length_buf, self._episode_cost))
        return self._last

    def get_observations(self) -> tuple[torch.Tensor, dict]:
        if self._last is None:
            return self.reset()
        obs, extras = self.env.get_observations()  # recomputed so a random episode start is seen
        return self._augment(obs, extras, self._features(self.episode_length_buf, self._episode_cost))

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        steps_before = self.episode_length_buf.clone()
        obs, rewards, dones, extras = self.env.step(actions)
        extras = dict(extras)
        done = dones.view(-1) > 0
        time_outs = extras.get("time_outs", torch.zeros_like(rewards)).view(-1) > 0.5
        plain = extras["costs"].view(-1).float() * self.cost_scale
        costs = plain
        early = done & ~time_outs
        if self.early_end_cost:
            costs, early = early_end_costs(plain, done, time_outs, torch.zeros_like(done), self.budget)
            extras["plain_costs"] = plain
        extras["costs"] = costs
        if self.fall_cost:
            extras["costs"] = torch.stack([costs, early.float() * self.fall_cost], dim=-1)
        self._episode_cost += costs
        self._episode_plain += plain
        if self.cost_term_names and "cost_terms" in extras:
            self._episode_terms += extras["cost_terms"].float()
        final_feats = self._features(steps_before + 1, self._episode_cost)
        ids = done.nonzero(as_tuple=False).flatten()
        if ids.numel():
            log = dict(extras.get("log", {}))
            log["cost"] = self._episode_cost[ids].clone()
            log["cost_native"] = self._episode_cost[ids] / self.cost_scale
            log["cost_plain_native"] = self._episode_plain[ids] / self.cost_scale
            log["ended_early"] = early[ids].float()
            for k, name in enumerate(self.cost_term_names):
                log[f"cost_term_{name}"] = self._episode_terms[ids, k].clone()
            extras["log"] = log
            self._episode_cost[ids] = 0.0
            self._episode_plain[ids] = 0.0
            self._episode_terms[ids] = 0.0
        obs, extras = self._augment(obs, extras, self._features(self.episode_length_buf, self._episode_cost))
        if self.features:
            for key in ("final_observation", "final_critic_observation"):
                if key in extras:
                    extras[key] = torch.cat([extras[key], final_feats.to(extras[key].dtype)], dim=-1)
        self._last = (obs, extras)
        return obs, rewards, dones, extras
