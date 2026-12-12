"""TD(lambda) cost target (SDAC-style) for FH-DCMPO.

The target is the only thing that can inject real return spread into an undiscounted cost critic,
so every piece of it is checked against hand-computed values rather than against itself.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from safe_rl.models.critic import quantile_huber_loss  # noqa: E402
from safe_rl.storage.replay_storage import ReplayStorage  # noqa: E402

OBS, ACT = 4, 2


def _store(costs, dones, n_step=2, cost_n_step=6):
    s = ReplayStorage(
        num_envs=1,
        max_size=64,
        obs_shape=[OBS],
        action_shape=[ACT],
        n_step=n_step,
        gamma=0.99,
        cost_gamma=1.0,
        cost_n_step=cost_n_step,
    )
    for i, (c, d) in enumerate(zip(costs, dones)):
        s.add(
            torch.full((1, OBS), float(i)),
            torch.zeros(1, ACT),
            torch.zeros(1),
            torch.full((1,), float(d)),
            torch.full((1, OBS), float(i + 1)),
            costs=torch.full((1, 1), float(c)),
            bootstrap=torch.zeros(1, 1),
        )
    return s


def _window(s):
    b = s._gather_n_step(torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long))
    return b["cost_window_returns"][0], b["cost_window_mask"][0], b["cost_window_next_obs"][0]


# -- weights -----------------------------------------------------------------------------------


# -- the window itself -------------------------------------------------------------------------


def test_window_returns_are_undiscounted_partial_sums() -> None:
    s = _store(costs=[1, 2, 3, 4, 5, 6, 7, 8], dones=[0] * 8)
    ret, mask, _ = _window(s)
    # G_j = sum_{k<j} c_k, undiscounted: 1, 3, 6, 10, 15, 21
    assert ret.tolist() == pytest.approx([1, 3, 6, 10, 15, 21])
    assert mask.tolist() == pytest.approx([1] * 6)  # no episode ends in the window


def test_window_freezes_at_an_episode_boundary_and_stops_bootstrapping() -> None:
    """Past the boundary the component is the EXACT realized remaining cost: a pure MC atom."""
    s = _store(costs=[1, 2, 3, 9, 9, 9, 9, 9], dones=[0, 0, 1, 0, 0, 0, 0, 0])
    ret, mask, _ = _window(s)
    # Episode ends on step 3 (index 2). Returns freeze at 1+2+3 = 6 and never absorb the next
    # episode's 9s; the mask goes to 0 there, so those atoms carry no critic value at all.
    assert ret.tolist() == pytest.approx([1, 3, 6, 6, 6, 6])
    assert mask.tolist() == pytest.approx([1, 1, 0, 0, 0, 0])


def test_window_next_obs_is_the_observation_at_t_plus_j() -> None:
    s = _store(costs=[0] * 8, dones=[0] * 8)
    _, _, nobs = _window(s)
    # next_obs stored at window step j-1 is obs j, i.e. the state reached after j steps.
    assert [float(x[0]) for x in nobs] == pytest.approx([1, 2, 3, 4, 5, 6])


def test_cost_window_absent_by_default_so_existing_algorithms_are_untouched() -> None:
    s = ReplayStorage(num_envs=1, max_size=64, obs_shape=[OBS], action_shape=[ACT], n_step=2, gamma=0.99)
    assert s.cost_n_step == s.n_step and s.window_len == 2
    for i in range(8):
        s.add(
            torch.zeros(1, OBS),
            torch.zeros(1, ACT),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1, OBS),
            costs=torch.zeros(1, 1),
        )
    b = s._gather_n_step(torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long))
    assert "cost_window_returns" not in b


# -- weighted loss -----------------------------------------------------------------------------


def test_uniform_target_weights_reproduce_the_unweighted_loss() -> None:
    """If this drifts, every pre-TD(lambda) arm silently changes."""
    torch.manual_seed(0)
    theta, target = torch.randn(4, 8), torch.randn(4, 12)
    tau = (torch.arange(8, dtype=torch.float32) + 0.5) / 8
    w = torch.full((4, 12), 1.0 / 12)
    assert torch.allclose(
        quantile_huber_loss(theta, target, tau, 1.0),
        quantile_huber_loss(theta, target, tau, 1.0, target_weights=w),
        atol=1e-6,
    )


def test_target_weights_actually_reweight() -> None:
    theta = torch.zeros(1, 4)
    tau = (torch.arange(4, dtype=torch.float32) + 0.5) / 4
    target = torch.tensor([[0.0, 100.0]])
    near = quantile_huber_loss(theta, target, tau, 1.0, target_weights=torch.tensor([[0.99, 0.01]]))
    far = quantile_huber_loss(theta, target, tau, 1.0, target_weights=torch.tensor([[0.01, 0.99]]))
    assert float(far) > float(near) * 10


def test_target_weight_shape_mismatch_is_rejected() -> None:
    tau = (torch.arange(4, dtype=torch.float32) + 0.5) / 4
    with pytest.raises(ValueError, match="target_weights"):
        quantile_huber_loss(torch.zeros(2, 4), torch.zeros(2, 6), tau, 1.0, target_weights=torch.full((2, 5), 0.2))


# -- end to end --------------------------------------------------------------------------------
