"""PPOL-PID integral anti-windup (``pid_i_max``)."""

from __future__ import annotations

import pytest

from safe_rl.algorithms import PPOL_PID
from safe_rl.models import ActorCriticCost


def _make(**kwargs) -> PPOL_PID:
    policy = ActorCriticCost(
        4,
        4,
        2,
        num_costs=1,
        actor_kwargs={"hidden_dims": [8]},
        critic_kwargs={"hidden_dims": [8]},
        cost_critic_kwargs={"hidden_dims": [8]},
    )
    return PPOL_PID(policy, cost_limits=[25.0], lagrangian_pid=[0.1, 0.01, 0.01], **kwargs)


def _violate_then_recover(alg: PPOL_PID, n_bad: int = 100, n_good: int = 60) -> list[float]:
    for _ in range(n_bad):  # cost 9x the limit, as early in a Cartpole run
        alg.update_lagrangian_multipliers([225.0])
    lambdas = []
    for _ in range(n_good):
        alg.update_lagrangian_multipliers([0.0])
        lambdas.append(alg.lambdas[0])
    return lambdas


def test_uncapped_integral_keeps_lambda_at_its_maximum_after_recovery():
    alg = _make()
    lambdas = _violate_then_recover(alg)
    assert alg.pid_i[0] > 100.0
    assert lambdas[-1] == pytest.approx(100.0)


def test_capped_integral_lets_lambda_come_back_down():
    alg = _make(pid_i_max=25.0)
    lambdas = _violate_then_recover(alg)
    assert max(alg.pid_i) <= 25.0
    assert lambdas[-1] < 15.0
