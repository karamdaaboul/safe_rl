"""PIDLagrangian against PPOL_PID's multiplier update, the logic it was extracted from."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from safe_rl.algorithms import PPOL_PID  # noqa: E402
from safe_rl.models import ActorCriticCost  # noqa: E402
from safe_rl.utils.pid_lagrangian import PIDLagrangian  # noqa: E402


def _cost_sequence(n: int = 300) -> list[float]:
    """CRAX Goal shape: starts near 110, falls under the limit of 25, then oscillates around it."""
    return [25.0 + 85.0 * math.exp(-k / 40.0) * math.cos(k / 25.0) + 4.0 * math.sin(k * 1.7) for k in range(n)]


@pytest.mark.parametrize("i_max", [None, 25.0, 5.0])
@pytest.mark.parametrize("lambda_max", [100.0, 8.0])
def test_reproduces_ppol_pid_multiplier_sequence(i_max, lambda_max):
    small = {"hidden_dims": [8]}
    policy = ActorCriticCost(3, 3, 1, num_costs=2, actor_kwargs=small, critic_kwargs=small, cost_critic_kwargs=small)
    ref = PPOL_PID(
        policy, cost_limits=[25.0, 10.0], lambda_init=[0.001], lambda_max=lambda_max, pid_i_max=i_max, device="cpu"
    )
    pid = PIDLagrangian([25.0, 10.0], lambda_init=[0.001], lambda_max=lambda_max, i_max=i_max)
    seen = []
    for c in _cost_sequence():
        costs = [c, 0.5 * c]
        ref.update_lagrangian_multipliers([torch.tensor(x, dtype=torch.float64) for x in costs])
        seen.append(pid.step(costs))
        assert seen[-1] == ref.lambdas
    assert max(x[0] for x in seen) > 1.0 and min(x[0] for x in seen) < max(x[0] for x in seen)


def test_terms_add_up_to_the_multiplier():
    pid = PIDLagrangian([25.0])
    for c in _cost_sequence(50):
        (lam,) = pid.step([c])
        assert lam == pytest.approx(min(max(sum(pid.terms[0].values()), 0.0), 100.0))


def test_rejects_mismatched_sizes():
    with pytest.raises(ValueError):
        PIDLagrangian([25.0, 10.0]).step([1.0])
    with pytest.raises(ValueError):
        PIDLagrangian([25.0, 10.0], lambda_init=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        PIDLagrangian([25.0]).load_state_dict(PIDLagrangian([25.0, 10.0]).state_dict())


def test_without_i_band_the_integral_always_moves():
    plain, banded = PIDLagrangian([25.0], i_max=25.0), PIDLagrangian([25.0], i_max=25.0, i_band=None)
    for c in _cost_sequence():
        assert plain.step([c]) == banded.step([c])
        assert banded.integrating == [True]


def test_i_band_keeps_a_far_too_high_cost_out_of_the_integral():
    # The G1 start: every episode falls (cost about 30 times the target), then the cost sits just under it.
    pid = PIDLagrangian([21.25], i_max=25.0, i_band=1.0)
    old = PIDLagrangian([21.25], i_max=25.0)
    for _ in range(50):
        pid.step([600.0])
        old.step([600.0])
    assert pid.integral == [pytest.approx(0.001)] and pid.integrating == [False]
    assert old.integral == [25.0]
    assert pid.lambdas[0] == pytest.approx(min(pid.terms[0]["p"] + pid.terms[0]["d"] + 0.001, 100.0))
    for _ in range(300):
        pid.step([17.0])
        old.step([17.0])
    assert pid.integrating == [True] and pid.integral == [0.0]
    assert old.integral[0] > 10.0  # 25 - 300 * 0.01 * 4.25: the old controller is still far from empty


def test_i_band_integrates_inside_the_band_in_both_directions():
    pid = PIDLagrangian([20.0], gains=(0.0, 0.1, 0.0), lambda_init=0.0, i_band=0.5)
    pid.step([29.0])  # delta 9 <= 10: integrates
    assert pid.integral == [pytest.approx(0.9)] and pid.integrating == [True]
    pid.step([31.0])  # delta 11 > 10: frozen
    assert pid.integral == [pytest.approx(0.9)] and pid.integrating == [False]
    pid.step([15.0])  # delta -5: integrates down
    assert pid.integral == [pytest.approx(0.4)]
    pid.step([5.0])  # delta -15 > 10 in size: frozen too
    assert pid.integral == [pytest.approx(0.4)] and pid.integrating == [False]


def test_i_band_must_be_positive():
    with pytest.raises(ValueError):
        PIDLagrangian([25.0], i_band=0.0)


def test_i_band_rejects_a_zero_limit_whose_band_would_be_empty():
    """The band is ``i_band * d``: at d = 0 the integral of a violated limit would silently never rise."""
    with pytest.raises(ValueError, match="non-zero"):
        PIDLagrangian([20.0, 0.0], i_band=1.0)
    pid = PIDLagrangian([0.0], gains=(0.0, 0.1, 0.0), lambda_init=0.0)  # without the band a zero limit integrates
    pid.step([2.0])
    assert pid.integral == [pytest.approx(0.2)]
