"""P3O penalty factor κ and cost surrogate: the "gate" κ rule and the clipped cost surrogate."""

from __future__ import annotations

import torch

import pytest

from safe_rl.algorithms import P3O
from safe_rl.models import ActorCriticCost

NUM_ENVS, STEPS, NUM_OBS, NUM_ACT = 8, 16, 4, 2


def _make_p3o(**kwargs) -> P3O:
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
    kwargs = {
        "num_learning_epochs": 2,
        "num_mini_batches": 2,
        "learning_rate": 1e-2,
        **kwargs,
    }
    alg = P3O(policy, cost_limits=[25.0], **kwargs)
    alg.init_storage("saferl", NUM_ENVS, STEPS, [NUM_OBS], [NUM_OBS], [NUM_ACT])
    return alg


def _fill_storage(alg: P3O) -> torch.Tensor:
    torch.manual_seed(1)
    first = None
    for _ in range(STEPS):
        obs = torch.randn(NUM_ENVS, NUM_OBS)
        first = obs if first is None else first
        alg.act(obs, obs)
        alg.process_env_step(torch.randn(NUM_ENVS), torch.rand(NUM_ENVS), torch.zeros(NUM_ENVS), {})
    last = torch.randn(NUM_ENVS, NUM_OBS)
    alg.compute_returns(last)
    alg.compute_cost_returns(last)
    return first


def _rising_costs_below_limit(n: int = 60) -> list[float]:
    """Episodic cost creeping up inside (margin·d, d]: the band where the old rule wound κ up."""
    return [22.0 + 2.9 * i / (n - 1) for i in range(n)]


def test_early_rule_grows_kappa_while_the_penalty_is_off():
    # Documents the windup the "gate" rule removes: below the limit the ReLU gate is closed,
    # yet the early-warning rule keeps multiplying κ.
    alg = _make_p3o(kappa=[1.0], rho=1.1, kappa_update="early")
    for c in _rising_costs_below_limit():
        alg.update_penalty_factor([torch.tensor(c)])
    assert alg.kappa[0] > 10.0


def test_gate_rule_keeps_kappa_at_its_floor_below_the_limit():
    alg = _make_p3o(kappa=[1.0], rho=1.1, kappa_update="gate", kappa_min=1.0, kappa_max=50.0)
    for c in _rising_costs_below_limit():
        alg.update_penalty_factor([torch.tensor(c)])
    assert alg.kappa[0] == pytest.approx(1.0)


def test_gate_rule_grows_above_the_limit_within_bounds_and_decays_back():
    alg = _make_p3o(kappa=[1.0], rho=1.1, kappa_update="gate", kappa_min=1.0, kappa_max=50.0)
    for _ in range(10):
        alg.update_penalty_factor([torch.tensor(30.0)])
    assert alg.kappa[0] == pytest.approx(1.1**10)
    for _ in range(200):
        alg.update_penalty_factor([torch.tensor(30.0)])
    assert alg.kappa[0] == pytest.approx(50.0)
    for _ in range(200):
        alg.update_penalty_factor([torch.tensor(10.0)])
    assert alg.kappa[0] == pytest.approx(1.0)


def test_unknown_kappa_update_is_rejected():
    with pytest.raises(ValueError, match="kappa_update"):
        _make_p3o(kappa_update="late")


def _action_mean_shift(clip_cost_surrogate: bool) -> float:
    """How far a violated-constraint update with a huge κ moves the action mean."""
    alg = _make_p3o(
        kappa=[1000.0],
        adaptive_penalty=False,
        clip_cost_surrogate=clip_cost_surrogate,
        learning_rate=0.05,
    )
    alg.num_learning_epochs = 20
    probe = _fill_storage(alg)
    with torch.no_grad():
        before = alg.policy.act_inference(probe).clone()
    alg.update(current_costs=[torch.tensor(40.0)])
    with torch.no_grad():
        after = alg.policy.act_inference(probe)
    return (after - before).abs().mean().item()


def test_clipped_cost_surrogate_limits_how_far_one_update_moves_the_policy():
    assert _action_mean_shift(clip_cost_surrogate=True) < 0.5 * _action_mean_shift(clip_cost_surrogate=False)
