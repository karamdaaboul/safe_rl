from __future__ import annotations

import torch
from copy import deepcopy
from typing import Any

from safe_rl.models.actor_critic import ActorCritic
from safe_rl.models.critic import StandardCritic


class ActorCriticCost(ActorCritic):
    """ActorCritic with a state-only cost-value head V_C(s) for constrained (safe) RL.

    Every on-policy safe RL algorithm (P3O, PPOL-PID, CPO, CUP, FOCOPS, PCRPO, FPPO) needs a
    cost critic to build the cost advantages its constraint machinery acts on.
    Splitting it into its own class means the config states which one it is: plain
    ``ActorCritic`` is reward-only, ``ActorCriticCost`` carries the constraint head. The
    algorithms can then rely on ``cost_critic`` existing rather than testing a ``None``
    sentinel that used to make every guard vacuously true.

    ``num_costs`` is injected by the runner from ``len(cost_limits)`` and must be > 0.
    """

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        num_costs: int = 1,
        cost_critic_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize Actor-Critic with a cost critic.

        Args:
            num_actor_obs: Dimension of actor observations.
            num_critic_obs: Dimension of critic observations.
            num_actions: Dimension of action space.
            num_costs: Number of constraint cost heads. The runner injects this from
                `len(cost_limits)`. Must be > 0.
            cost_critic_kwargs: Cost-critic MLP parameters (hidden_dims, activation, ...).
            **kwargs: Forwarded to `ActorCritic` (actor/critic type, normalization, ...).
        """
        super().__init__(num_actor_obs, num_critic_obs, num_actions, **kwargs)

        if num_costs <= 0:
            raise ValueError(
                f"ActorCriticCost requires num_costs > 0, got {num_costs}. Use it with a safe RL "
                "algorithm and cost_limits set so the runner injects num_costs; for reward-only "
                "training use ActorCritic instead."
            )

        # Deep copy to avoid modifying original dicts
        cost_critic_kwargs = deepcopy(cost_critic_kwargs) if cost_critic_kwargs is not None else {}

        self.num_costs = num_costs

        # ==================== Cost critic ====================
        # Shares the reward critic's observation normalizer and input width, so it sees exactly
        # the same (normalized) critic observations as V_R(s).
        self.cost_critic = StandardCritic(
            num_obs=num_critic_obs,
            num_actions=0,
            output_dim=num_costs,
            **cost_critic_kwargs,
        )
        print(f"Cost critic: {self.cost_critic}")

    def evaluate_cost(self, critic_observations: torch.Tensor, **kwargs: dict[str, Any]) -> torch.Tensor:
        """Evaluate the cost-value function.

        Returns:
            cost_value: [batch_size, num_costs].
        """
        critic_observations = self.critic_obs_normalizer(critic_observations)
        return self.cost_critic(critic_observations)
