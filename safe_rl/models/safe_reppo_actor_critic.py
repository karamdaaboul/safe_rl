"""REPPO actor-critic plus action-value cost critics, for Safe-REPPO.

The reward side (actor, reward critic, observation normalizers) is ``REPPOActorCritic``
unchanged. Each constraint ``i`` gets its own ``ReferenceREPPOCritic`` Q_c_i(s, a) with its
own support: by default ``[0, 10]`` with 201 atoms, sized for costs scaled by the budget
(``c * (1 - gamma) * T / d``, so a policy exactly on budget has Q_c ~ 1). No encoder is shared
with the reward critic, so the reward path is untouched.

The cost critics are built under a forked CPU RNG with their own seed. Building them from
the global stream would shift every later random draw (action noise, minibatch order) and
make a Safe-REPPO run with the constraint off differ from the REPPO run of the same seed.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Any

from safe_rl.models.critic import ReferenceREPPOCritic
from safe_rl.models.reppo_actor_critic import REPPOActorCritic

COST_CRITIC_DEFAULTS: dict[str, Any] = {"num_atoms": 201, "v_min": 0.0, "v_max": 10.0}
# Offset from the run seed for the cost critics' initialisation stream.
COST_CRITIC_SEED_OFFSET = 7919


class SafeREPPOActorCritic(REPPOActorCritic):
    """``REPPOActorCritic`` with ``num_costs`` action-value cost critics (``cost_critics``)."""

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        num_costs: int = 1,
        cost_critic_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(num_actor_obs, num_critic_obs, num_actions, **kwargs)
        if self.critic_type != "reference":
            raise ValueError(f"SafeREPPOActorCritic needs critic_type 'reference'; got {self.critic_type!r}")
        if int(num_costs) < 1:
            raise ValueError(f"num_costs must be >= 1; got {num_costs}")
        self.num_costs = int(num_costs)

        # Architecture follows the reward critic unless overridden; the support does not.
        arch = {
            k: v for k, v in (kwargs.get("critic_kwargs") or {}).items() if k not in ("num_atoms", "v_min", "v_max")
        }
        # No aux loss on the cost critics, so no reward-prediction slot either.
        arch.pop("predict_reward", None)
        self.cost_critic_kwargs = {**arch, **COST_CRITIC_DEFAULTS, **(cost_critic_kwargs or {})}

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((torch.initial_seed() + COST_CRITIC_SEED_OFFSET) % 2**63)
            self.cost_critics = nn.ModuleList(
                [
                    ReferenceREPPOCritic(num_obs=num_critic_obs, num_actions=num_actions, **self.cost_critic_kwargs)
                    for _ in range(self.num_costs)
                ]
            )
        print(f"Safe-REPPO cost critics ({self.num_costs}): {self.cost_critics[0]}")

    def evaluate_cost_q_dist(self, obs: torch.Tensor, actions: torch.Tensor, normalized: bool = False) -> torch.Tensor:
        """Logits of every cost critic, ``[B, num_costs, num_atoms]``."""
        if not normalized:
            obs = self.critic_obs_normalizer(obs)
        return torch.stack([critic(obs, actions) for critic in self.cost_critics], dim=-2)

    def evaluate_cost_q(self, obs: torch.Tensor, actions: torch.Tensor, normalized: bool = False) -> torch.Tensor:
        """Scaled cost values Q_c(s, a), ``[B, num_costs]``."""
        if not normalized:
            obs = self.critic_obs_normalizer(obs)
        return torch.stack(
            [critic.get_value(critic.get_dist(critic(obs, actions))) for critic in self.cost_critics], dim=-1
        )
