"""FPPO corrector: limits, KL cap, and the episodic-budget rescale."""

from __future__ import annotations

import torch

import pytest

from safe_rl.algorithms import FPPO
from safe_rl.models import ActorCriticCost

NUM_ENVS, STEPS, NUM_OBS, NUM_ACT = 8, 16, 4, 2


def _make_fppo(**kwargs) -> FPPO:
    torch.manual_seed(0)
    small = {"hidden_dims": [16]}
    policy = ActorCriticCost(
        NUM_OBS, NUM_OBS, NUM_ACT, num_costs=1, actor_kwargs=small, critic_kwargs=small, cost_critic_kwargs=small
    )
    alg = FPPO(policy, num_learning_epochs=2, num_mini_batches=2, cost_limits=[25.0], **kwargs)
    alg.init_storage("saferl", NUM_ENVS, STEPS, [NUM_OBS], [NUM_OBS], [NUM_ACT])
    for _ in range(STEPS):
        obs = torch.randn(NUM_ENVS, NUM_OBS)
        alg.act(obs, obs)
        alg.process_env_step(torch.randn(NUM_ENVS), torch.rand(NUM_ENVS), torch.zeros(NUM_ENVS), {})
    last = torch.randn(NUM_ENVS, NUM_OBS)
    alg.compute_returns(last)
    alg.compute_cost_returns(last)
    return alg


@pytest.mark.parametrize("horizon, expected", [(None, 5.0), (1000, 0.005)])
def test_corrector_slack_is_per_step_when_a_horizon_is_set(horizon, expected):
    """The QP compares g^T dtheta (per-step surrogate) with the slack: (d - J_c) / T once T is given."""
    alg = _make_fppo(corrector_budget_horizon=horizon, adaptive_constraint_curriculum=False)
    torch.testing.assert_close(alg._corrector_slack([20.0]), torch.tensor([expected]))


def test_cost_advantages_keep_their_raw_scale():
    """The slack rescale assumes mean-centred, not std-normalised, cost advantages."""
    alg = _make_fppo()
    raw = alg.storage.cost_returns - alg.storage.cost_values
    torch.testing.assert_close(alg.storage.cost_advantages, raw - raw.mean())


@pytest.mark.parametrize("horizon", [None, 1000])
def test_update_runs_with_and_without_budget_rescale(horizon):
    alg = _make_fppo(corrector_budget_horizon=horizon, adaptive_constraint_curriculum=False)
    # Over budget, so the corrector is asked to act.
    out = alg.update(current_costs=[40.0], iteration=0)
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in out.values() if isinstance(v, (int, float)))


def _projection_setup(**kwargs):
    alg = _make_fppo(adaptive_constraint_curriculum=False, corrector_budget_horizon=1000, **kwargs)
    params = list(alg.policy.actor.parameters())
    batch = next(alg.storage.mini_batch_generator(1, 1))
    obs, actions, cost_adv, old_logp = batch[0], batch[2], batch[7], batch[9]
    a_mat, _ = alg._compute_constraint_gradients(params, obs, actions, old_logp, cost_adv)
    return alg, params, obs, a_mat


@pytest.mark.parametrize("metric", ["euclidean", "fisher"])
def test_projection_meets_the_linearised_constraint(metric):
    """The correction c removes exactly the violation v along the cost gradient: a^T c = v."""
    alg, params, obs, a_mat = _projection_setup(
        corrector_metric=metric, corrector_cg_iters=300, corrector_fvp_subsample=1
    )
    v = torch.tensor([1e-3])
    c = alg._projection_step(params, obs, a_mat, v)
    torch.testing.assert_close(a_mat[:, 0] @ c, v[0], rtol=1e-2, atol=1e-7)


def test_fisher_projection_has_the_smallest_kl_norm():
    """Among corrections with a^T c = v, the Fisher one minimises c^T (F + damping I) c."""
    alg, params, obs, a_mat = _projection_setup(
        corrector_metric="fisher", corrector_cg_iters=300, corrector_fvp_subsample=1
    )
    v = torch.tensor([1e-3])
    c_fisher = alg._projection_step(params, obs, a_mat, v)
    alg.corrector_metric = "euclidean"
    c_euclid = alg._projection_step(params, obs, a_mat, v)

    def kl_norm(c):
        return float(c @ alg._fisher_vector_product(params, obs, c))

    assert kl_norm(c_fisher) <= kl_norm(c_euclid) * (1.0 + 1e-2)


def test_update_runs_with_the_fisher_corrector():
    alg = _make_fppo(corrector_budget_horizon=1000, adaptive_constraint_curriculum=False, corrector_metric="fisher")
    out = alg.update(current_costs=[40.0], iteration=0)
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in out.values() if isinstance(v, (int, float)))


def test_unknown_corrector_metric_is_rejected():
    with pytest.raises(ValueError, match="corrector_metric"):
        _make_fppo(corrector_metric="l1")


def test_corrector_integral_lowers_the_target_under_a_steady_violation():
    alg = _make_fppo(corrector_integral_gain=0.5, adaptive_constraint_curriculum=False)
    for _ in range(3):
        alg._update_corrector_integral([29.0])
    assert alg._corrector_integral == [6.0]
    torch.testing.assert_close(alg._constraint_budget([25.0]), torch.tensor([-6.0]))
    alg._update_corrector_integral([5.0])  # far below the limit: the integral unwinds, never below 0
    assert alg._corrector_integral == [0.0]
    for _ in range(100):
        alg._update_corrector_integral([125.0])
    assert alg._corrector_integral == [25.0]  # capped at the limit by default


def test_corrector_integral_is_off_by_default():
    alg = _make_fppo(adaptive_constraint_curriculum=False)
    alg._update_corrector_integral([40.0])
    assert alg._corrector_integral == [0.0]


def _run_corrector(alg, current_costs):
    """One predictor step, then the corrector; returns the corrector dict and a, b at theta_predictor."""
    from safe_rl.utils.torch_utils import get_flat_params_from, set_param_values_to_parameters

    params = list(alg.policy.actor.parameters())
    alg._theta_anchor = get_flat_params_from(params)
    alg._predictor_phase()
    alg._theta_predictor = get_flat_params_from(params)
    batch = next(alg.storage.mini_batch_generator(1, 1))
    a_mat, _ = alg._compute_constraint_gradients(params, batch[0], batch[2], batch[9], batch[7])
    out = alg._corrector_phase(current_costs)
    theta = get_flat_params_from(params)
    set_param_values_to_parameters(params, theta)
    return out, a_mat, theta, batch


@pytest.mark.parametrize("metric", ["euclidean", "fisher"])
def test_feasibility_first_meets_the_linearised_target_within_the_kl_limit(metric):
    alg = _make_fppo(
        corrector_budget_horizon=1000,
        adaptive_constraint_curriculum=False,
        corrector_metric=metric,
        corrector_line_search="feasibility_first",
        corrector_kl_limit=0.02,
    )
    out, a_mat, theta, batch = _run_corrector(alg, [40.0])
    slack = alg._corrector_slack([40.0])
    kl = alg._kl_at(list(alg.policy.actor.parameters()), theta, batch[0], batch[10], batch[11])
    assert kl <= 0.02 + 1e-6
    if out["corrector_target_met"] == 1.0:
        assert float(a_mat[:, 0] @ (theta - alg._theta_anchor)) <= float(slack[0]) + 1e-6


def test_integral_anti_windup_integrates_holds_and_unwinds():
    alg = _make_fppo(
        corrector_integral_gain=1.0, corrector_integral_error_clip=2.0, adaptive_constraint_curriculum=False
    )
    alg._corrector_state = "free"  # full step met the target: integrate the (clipped) error
    alg._update_corrector_integral([30.0])
    alg._update_corrector_integral([30.0])
    assert alg._corrector_integral == [4.0]
    alg._corrector_state = "partial"  # target met only by shrinking the reward step: hold
    alg._update_corrector_integral([30.0])
    assert alg._corrector_integral == [4.0]
    alg._corrector_state = "saturated"  # correction cut short by the KL limit: unwind
    alg._update_corrector_integral([30.0])
    assert alg._corrector_integral == [2.0]


def test_unknown_corrector_line_search_is_rejected():
    with pytest.raises(ValueError, match="corrector_line_search"):
        _make_fppo(corrector_line_search="greedy")


def test_corrector_integral_error_clip_bounds_each_increment():
    alg = _make_fppo(
        corrector_integral_gain=0.1, corrector_integral_error_clip=5.0, adaptive_constraint_curriculum=False
    )
    alg._update_corrector_integral([80.0])
    assert alg._corrector_integral == pytest.approx([0.5])


@pytest.mark.parametrize("metric", ["euclidean", "fisher"])
def test_mean_only_correction_leaves_the_noise_std_and_meets_the_target(metric):
    alg, params, obs, a_mat = _projection_setup(
        corrector_metric=metric, corrector_moves_std=False, corrector_cg_iters=300, corrector_fvp_subsample=1
    )
    v = torch.tensor([1e-3])
    c = alg._projection_step(params, obs, a_mat, v)
    mask = alg._correction_mask(params)
    assert int((mask == 0).sum()) == alg.policy.actor.std.numel()
    assert torch.all(c[mask == 0] == 0)
    torch.testing.assert_close(a_mat[:, 0] @ c, v[0], rtol=1e-2, atol=1e-7)
