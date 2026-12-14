"""CUP's projection (Phase 2): anchored on the Phase-1 policy, stepped at its own fixed rate."""

from __future__ import annotations

import torch

from safe_rl.algorithms import CUP
from safe_rl.models import ActorCriticCost

NUM_ENVS, STEPS, NUM_OBS, NUM_ACT = 8, 16, 4, 2


def _make_cup() -> CUP:
    torch.manual_seed(0)
    policy = ActorCriticCost(
        NUM_OBS,
        NUM_OBS,
        NUM_ACT,
        num_costs=1,
        actor_kwargs={"hidden_dims": [16]},
        critic_kwargs={"hidden_dims": [16]},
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


def test_projection_steps_at_its_own_rate_and_restores_the_phase1_rate():
    """Phase 2 must not inherit Phase 1's adaptive rate (it swings 1e-5..1e-3 and made the projection
    inert or overshooting); Phase 1's rate is put back for its next update."""
    alg = _make_cup()
    assert alg.projection_lr == 1e-2  # defaults to the initial learning_rate
    alg.projection_lr = 3e-4
    seen = []
    step = alg.optimizer.step

    def record(*args, **kwargs):
        seen.append({g["lr"] for g in alg.optimizer.param_groups})
        return step(*args, **kwargs)

    for group in alg.optimizer.param_groups:
        group["lr"] = 1e-5  # where the adaptive schedule had driven Phase 1
    alg.optimizer.step = record
    alg.nu = [1.0]
    alg._constraint_projection()
    assert seen and all(lrs == {3e-4} for lrs in seen)
    assert {g["lr"] for g in alg.optimizer.param_groups} == {1e-5}


def test_projection_lr_is_configurable():
    policy = ActorCriticCost(
        NUM_OBS,
        NUM_OBS,
        NUM_ACT,
        num_costs=1,
        actor_kwargs={"hidden_dims": [8]},
        critic_kwargs={"hidden_dims": [8]},
        cost_critic_kwargs={"hidden_dims": [8]},
    )
    assert CUP(policy, learning_rate=1e-3, projection_lr=2e-4, cost_limits=[25.0]).projection_lr == 2e-4


def _cost_critic_mse(alg: CUP) -> float:
    with torch.no_grad():
        obs = alg.storage.privileged_observations if alg.storage.privileged_observations is not None else None
        obs = alg.storage.observations if obs is None else obs
        pred = alg.policy.evaluate_cost(obs.flatten(0, 1))
        return float((pred - alg.storage.cost_returns.flatten(0, 1)).pow(2).mean())


def test_phase1_trains_the_cost_critic():
    """The cost critic is the baseline of the cost GAE used by the projection, so Phase 1 must fit it."""
    alg = _make_cup()
    before = [p.detach().clone() for p in alg.policy.cost_critic.parameters()]
    mse_before = _cost_critic_mse(alg)
    loss_dict = alg._ppo_update()
    for _ in range(4):
        alg._ppo_update()
    assert "cost_value_function" in loss_dict
    assert any(not torch.equal(b, a) for b, a in zip(before, alg.policy.cost_critic.parameters()))
    assert _cost_critic_mse(alg) < mse_before
