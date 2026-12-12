"""CUP's projection (Phase 2) must stay close to the Phase-1 policy, not the behaviour policy."""

from __future__ import annotations

import torch

from safe_rl.algorithms import CUP
from safe_rl.models import ActorCriticCost

NUM_ENVS, STEPS, NUM_OBS, NUM_ACT = 8, 16, 4, 2


def _make_cup() -> CUP:
    torch.manual_seed(0)
    policy = ActorCriticCost(
        NUM_OBS, NUM_OBS, NUM_ACT, num_costs=1,
        actor_kwargs={"hidden_dims": [16]}, critic_kwargs={"hidden_dims": [16]},
        cost_critic_kwargs={"hidden_dims": [16]},
    )
    alg = CUP(policy, num_learning_epochs=2, num_mini_batches=2, learning_rate=1e-2, cost_limits=[25.0], delta=10.0)
    alg.init_storage("saferl", NUM_ENVS, STEPS, [NUM_OBS], [NUM_OBS], [NUM_ACT])
    for _ in range(STEPS):
        obs = torch.randn(NUM_ENVS, NUM_OBS)
        alg.act(obs, obs)
        alg.process_env_step(torch.randn(NUM_ENVS), torch.rand(NUM_ENVS), torch.zeros(NUM_ENVS), {})
    last = torch.randn(NUM_ENVS, NUM_OBS)
    alg.compute_returns(last)
    alg.compute_cost_returns(last)
    return alg


def _actor_params(alg: CUP) -> list[torch.Tensor]:
    """Every policy parameter outside the value and cost critics (actor network and its noise)."""
    return [
        p.detach().clone()
        for name, p in alg.policy.named_parameters()
        if not name.startswith(("critic", "cost_critic"))
    ]


def test_projection_without_active_constraint_keeps_the_phase1_policy():
    alg = _make_cup()
    alg._ppo_update()
    half = _actor_params(alg)
    # Plain SGD without Phase-1 momentum, so only the Phase-2 loss gradient moves the parameters
    # (Adam would rescale float round-off at the optimum into lr-sized steps).
    alg.optimizer = torch.optim.SGD(alg.policy.parameters(), lr=1e-1)
    alg.nu = [0.0]
    alg._constraint_projection()
    for before, after in zip(half, _actor_params(alg)):
        torch.testing.assert_close(after, before)


def test_projection_with_active_constraint_moves_the_policy():
    alg = _make_cup()
    alg._ppo_update()
    half = _actor_params(alg)
    alg.nu = [1.0]
    alg._constraint_projection()
    moved = sum(float((a - b).abs().sum()) for a, b in zip(_actor_params(alg), half))
    assert moved > 0.0
