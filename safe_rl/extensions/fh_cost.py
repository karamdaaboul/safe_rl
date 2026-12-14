"""Finite-horizon observation features for the cost constraint.

With an undiscounted episodic cost, the cost-to-go ``sum_{t'=t}^{T-1} c_t'`` depends on how much
of the episode is left, so ``(s, a)`` alone does not determine it. Appending the normalized
remaining horizon ``u_t = (T - t) / T`` restores the Markov property, as Saute RL (Sootla et al.,
ICML 2022) does for the remaining safety budget, which is the optional second feature here.
"""

from __future__ import annotations

import torch

__all__ = [
    "normalized_remaining_horizon",
    "normalized_remaining_budget",
    "horizon_feature_dim",
]


def horizon_feature_dim(include_budget: bool) -> int:
    """Number of appended observation columns: remaining horizon, optionally + remaining budget."""
    return 2 if include_budget else 1


def normalized_remaining_horizon(episode_length_buf: torch.Tensor, horizon: int) -> torch.Tensor:
    """``u_t = (T - t) / T`` in ``[0, 1]``, shape ``[num_envs, 1]``.

    ``u = 1`` at the first step of an episode and ``u = 0`` once ``t`` reaches ``T``. The value
    ``0`` matters: it is the boundary condition that pins the undiscounted cost-to-go to zero and
    gives the backup something to contract toward. Without it there is no contraction anywhere in
    the undiscounted recursion.

    ``episode_length_buf`` is the runner's per-env step counter, so this is exact rather than
    inferred from the observation.
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    t = episode_length_buf.reshape(-1, 1).to(torch.float32)
    return ((horizon - t) / float(horizon)).clamp(0.0, 1.0)


def normalized_remaining_budget(cost_in_episode: torch.Tensor, cost_limit: float) -> torch.Tensor:
    """``b_t = (d - sum_{t' < t} c_t') / d`` clamped to ``[-1, 1]``, shape ``[num_envs, 1]``.

    Sauté RL's safety state. ``b = 1`` at episode start, ``0`` when the budget is exactly spent,
    and negative once it is blown -- the clamp at ``-1`` keeps the feature bounded without
    collapsing "just over" and "far over" onto the same value until 2x the budget.

    Optional, behind a config flag: it makes the *policy* budget-conditional, which is a real
    behavioural change on top of the finite-horizon critic and deserves its own ablation.
    """
    if cost_limit <= 0.0:
        raise ValueError(f"cost_limit must be positive, got {cost_limit}")
    spent = cost_in_episode.reshape(-1, 1).to(torch.float32)
    return ((cost_limit - spent) / float(cost_limit)).clamp(-1.0, 1.0)
