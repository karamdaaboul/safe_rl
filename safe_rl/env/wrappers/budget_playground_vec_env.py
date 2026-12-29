"""Safe MuJoCo Playground env whose observation also carries the time and the safety budget left.

Two columns are appended to the actor observation and, on tasks with a privileged critic observation
(Go1), to that one too:

    tau_t = (T - t) / T                    time left: 1 at reset, 0 when the episode reaches its time limit
    b_t   = clip((d - C_t) / d, -1, 1)     budget left: 1 at reset, 0 once the budget is spent, < 0 beyond

t counts the steps taken in the current episode and C_t the cost they produced, in the env's own cost unit
(after ``cost_rescale_to``); d is the episode budget in that unit (``cost_limits[0]``, or ``budget_limit``).
Both are things a robot can track: a clock, and the running sum of the cost its own joint sensors define.

The observation ``step`` returns describes the state the NEXT action is taken in, so after an auto-reset it
reads tau = 1, b = 1. ``extras["final_observation"]`` (and ``"final_critic_observation"``) carry the
pre-reset values instead, so a time-out bootstraps from tau = 0 and the budget the episode ended with.
The features are read from the env's own counters, never from the physics observation, and
``get_observations`` recomputes them, so a random episode start (``episode_length_buf`` writes) is seen.

Column order: ``[physics observation, tau, b]``.
"""

from __future__ import annotations

import torch
from typing import Any

from ..safe_playground_vec_env import SafePlaygroundVecEnv

NUM_BUDGET_FEATURES = 2


def budget_features(steps: torch.Tensor, cost: torch.Tensor, horizon: int, budget: float) -> torch.Tensor:
    """``[tau, b]`` per env, shape ``[num_envs, 2]``, from the step counter and the episode cost so far."""
    if horizon <= 0 or budget <= 0.0:
        raise ValueError(f"horizon and budget must be positive; got {horizon}, {budget}")
    tau = ((float(horizon) - steps.to(torch.float32)) / float(horizon)).clamp(0.0, 1.0)
    b = ((float(budget) - cost.to(torch.float32)) / float(budget)).clamp(-1.0, 1.0)
    return torch.stack([tau, b], dim=-1)


class BudgetPlaygroundVecEnv(SafePlaygroundVecEnv):
    """:class:`SafePlaygroundVecEnv` plus the time-left and budget-left observation columns."""

    def __init__(
        self,
        *args: Any,
        horizon_feature: bool = True,
        budget_feature: bool = True,
        budget_limit: float | None = None,
        **kwargs: Any,
    ) -> None:
        if not (horizon_feature and budget_feature):
            raise ValueError(
                "BudgetPlaygroundVecEnv appends both columns: the budget left means nothing without the time "
                "left to spend it in. Set horizon_feature and budget_feature (or use SafePlaygroundVecEnv)."
            )
        super().__init__(*args, **kwargs)
        limit = budget_limit
        if limit is None:
            if not self.cost_limits or len(self.cost_limits) != 1:
                raise ValueError(f"budget feature needs one cost limit (or budget_limit); got {self.cost_limits}")
            limit = self.cost_limits[0]
        if float(limit) <= 0.0:
            raise ValueError(f"budget_limit must be positive; got {limit}")
        self.budget_limit = float(limit)
        self.num_obs += NUM_BUDGET_FEATURES
        if self.num_privileged_obs:
            self.num_privileged_obs += NUM_BUDGET_FEATURES
        self.cfg.update({"horizon_feature": True, "budget_feature": True, "budget_limit": self.budget_limit})
        print(
            f"[BudgetPlaygroundVecEnv] appending time left and budget left (T={self.max_episode_length}, "
            f"d={self.budget_limit} in the env's cost unit)"
        )

    def _features(self, steps: torch.Tensor, cost: torch.Tensor) -> torch.Tensor:
        return budget_features(steps, cost, self.max_episode_length, self.budget_limit)

    @staticmethod
    def _augment(obs: torch.Tensor, observations: dict, feats: torch.Tensor) -> tuple[torch.Tensor, dict]:
        out = dict(observations)
        if "critic" in out:
            out["critic"] = torch.cat([out["critic"], feats.to(out["critic"].dtype)], dim=-1)
        return torch.cat([obs, feats.to(obs.dtype)], dim=-1), out

    def reset(self) -> tuple[torch.Tensor, dict]:
        obs, extras = super().reset()
        obs, observations = self._augment(
            obs, extras["observations"], self._features(self.episode_length_buf, self._episode_cost)
        )
        return obs, {"observations": observations}

    def get_observations(self) -> tuple[torch.Tensor, dict]:
        if self._last_obs is None:
            return self.reset()
        obs, observations = self._augment(
            self._last_obs, self._last_observations, self._features(self.episode_length_buf, self._episode_cost)
        )
        return obs, {"observations": observations}

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        if self._state is None:
            self.reset()
        steps_before = self.episode_length_buf.clone()
        cost_before = self._episode_cost.clone()
        obs, rewards, dones, extras = super().step(actions)
        # The episode that took this step, before any auto-reset: one more step and this step's cost.
        final_feats = self._features(steps_before + 1, cost_before + extras["costs"])
        # The state the next action sees: the same values, or (1, 1) where the episode just restarted.
        obs, extras["observations"] = self._augment(
            obs, extras["observations"], self._features(self.episode_length_buf, self._episode_cost)
        )
        extras["final_observation"] = torch.cat(
            [extras["final_observation"], final_feats.to(extras["final_observation"].dtype)], dim=-1
        )
        if "final_critic_observation" in extras:
            fc = extras["final_critic_observation"]
            extras["final_critic_observation"] = torch.cat([fc, final_feats.to(fc.dtype)], dim=-1)
        return obs, rewards, dones, extras
