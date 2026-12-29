"""Safe-REPPO: action-value cost critics next to REPPO's reward path, and the PID Lagrangian mode."""

from __future__ import annotations

import copy
import torch

import pytest

from safe_rl.algorithms import REPPO, SafeREPPO
from safe_rl.models import REPPOActorCritic, SafeREPPOActorCritic

OBS, ACT, N, H = 5, 2, 4, 3
T_EP, D = 100, 25.0
CRITIC = {"num_atoms": 21, "v_min": -5.0, "v_max": 5.0, "hidden_dim": 16}
COST_CRITIC = {"num_atoms": 41, "v_min": 0.0, "v_max": 10.0}


def _policy_kwargs():
    return dict(
        num_actor_obs=OBS,
        num_critic_obs=OBS,
        num_actions=ACT,
        actor_type="stochastic",
        critic_type="reference",
        squash="tanh",
        actor_kwargs={"hidden_dims": [16], "activation": "elu"},
        critic_kwargs=CRITIC,
    )


def _alg_kwargs(**overrides):
    kw = dict(
        num_learning_epochs=2,
        num_mini_batches=2,
        gamma=0.9,
        lam=0.95,
        kl_clip_mode="clipped",
        optimizer_class="adam",
        weight_decay=0.0,
        dual_optim_mode="actor",
        aux_loss_mult=1.0,
        aux_loss_norm="rms",
        reward_normalization=True,
        device="cpu",
    )
    kw.update(overrides)
    return kw


def _make_reppo(seed=0, **overrides):
    torch.manual_seed(seed)
    alg = REPPO(REPPOActorCritic(**_policy_kwargs()), **_alg_kwargs(**overrides))
    alg.init_storage("rl", N, H, [OBS], [OBS], [ACT])
    return alg


def _make_safe(seed=0, steps=H, **overrides):
    torch.manual_seed(seed)
    policy = SafeREPPOActorCritic(num_costs=1, cost_critic_kwargs=COST_CRITIC, **_policy_kwargs())
    alg = SafeREPPO(policy, cost_limits=[D], max_episode_length=T_EP, **_alg_kwargs(**overrides))
    alg.init_storage("saferl", N, steps, [OBS], [OBS], [ACT])
    return alg


def _env_stream(steps=H, seed=123, time_out_at=None):
    """Fixed env data, independent of the global RNG (both algorithms must see the same)."""
    g = torch.Generator().manual_seed(seed)
    obs0 = torch.randn(N, OBS, generator=g)
    out = []
    for t in range(steps):
        nxt = torch.randn(N, OBS, generator=g)
        rew = torch.randn(N, generator=g)
        cost = (torch.rand(N, generator=g) < 0.3).float()
        tout = torch.zeros(N)
        infos = {"time_outs": tout}
        if time_out_at is not None and t == time_out_at:
            tout[0] = 1.0
            infos["final_observation"] = torch.randn(N, OBS, generator=g)
        out.append((nxt, rew, cost, torch.zeros(N), infos))
    return obs0, out


def _rollout(alg, stream, safe):
    obs, steps = stream
    for nxt, rew, cost, done, infos in steps:
        alg.act(obs, obs)
        if safe:
            alg.process_env_step(rew, cost, done, infos, next_obs=nxt, next_critic_obs=nxt)
        else:
            alg.process_env_step(rew, done, infos, next_obs=nxt, next_critic_obs=nxt)
        obs = nxt
    alg.compute_returns(obs)
    if safe:
        alg.compute_cost_returns(obs)


# ---------------------------------------------------------------------------
# Reward path identical to REPPO with the constraint off (test 1, and the Phase 1 gate)
# ---------------------------------------------------------------------------


def test_cost_critic_construction_leaves_the_global_rng_and_reward_nets_unchanged():
    torch.manual_seed(0)
    reppo = REPPOActorCritic(**_policy_kwargs())
    after_reppo = torch.rand(4)
    torch.manual_seed(0)
    safe = SafeREPPOActorCritic(num_costs=2, cost_critic_kwargs=COST_CRITIC, **_policy_kwargs())
    after_safe = torch.rand(4)
    torch.testing.assert_close(after_reppo, after_safe, rtol=0, atol=0)
    safe_sd = safe.state_dict()
    for k, v in reppo.state_dict().items():
        torch.testing.assert_close(safe_sd[k], v, rtol=0, atol=0)
    assert len(safe.cost_critics) == 2


def _train(alg, safe, iterations=2):
    returns, metrics = [], []
    for it in range(iterations):
        torch.manual_seed(1000 + it)  # each algorithm replays the same global stream
        _rollout(alg, _env_stream(seed=100 + it, time_out_at=1), safe=safe)
        returns.append(alg.storage.returns.clone())
        metrics.append(alg.update(current_costs=[30.0], iteration=it) if safe else alg.update())
    return returns, metrics


def test_constraint_off_reproduces_reppo_exactly_over_two_iterations():
    reppo, safe = _make_reppo(), _make_safe()
    ret_r, met_r = _train(reppo, safe=False)
    ret_s, met_s = _train(safe, safe=True)
    for r_r, r_s, m_r, m_s in zip(ret_r, ret_s, met_r, met_s):
        torch.testing.assert_close(r_s, r_r, rtol=0, atol=0)
        for key in ("value_function", "surrogate", "kl", "entropy", "q_value", "critic_grad_norm"):
            assert m_s[key] == m_r[key], key
    s_sd = safe.policy.state_dict()
    for k, v in reppo.policy.state_dict().items():
        torch.testing.assert_close(s_sd[k], v, rtol=0, atol=0, msg=k)
    torch.testing.assert_close(safe.log_alpha_temp, reppo.log_alpha_temp, rtol=0, atol=0)
    torch.testing.assert_close(safe.log_alpha_kl, reppo.log_alpha_kl, rtol=0, atol=0)


def test_constraint_off_actor_loss_and_gradients_equal_reppo_on_a_fixed_batch():
    reppo, safe = _make_reppo(), _make_safe()
    g = torch.Generator().manual_seed(7)
    obs = torch.randn(8, OBS, generator=g)
    old_mu, old_sigma = torch.randn(8, ACT, generator=g), torch.rand(8, ACT, generator=g) + 0.5
    torch.manual_seed(5)
    m_r = reppo._update_actor(obs, obs, old_mu, old_sigma)
    torch.manual_seed(5)
    m_s = safe._update_actor(obs, obs, old_mu, old_sigma)
    assert m_s["actor_loss"] == m_r["actor_loss"]
    assert m_s["actor_grad_norm"] == m_r["actor_grad_norm"]
    for (k, p_r), p_s in zip(reppo.policy.actor.named_parameters(), safe.policy.actor.parameters()):
        torch.testing.assert_close(p_s, p_r, rtol=0, atol=0, msg=k)


# ---------------------------------------------------------------------------
# Lagrangian mode
# ---------------------------------------------------------------------------


def _fixed_actor_batch():
    g = torch.Generator().manual_seed(7)
    return torch.randn(8, OBS, generator=g), torch.randn(8, ACT, generator=g), torch.rand(8, ACT, generator=g) + 0.5


@pytest.mark.parametrize("mode", ["lagrangian", "state_hinge"])
def test_zero_multiplier_equals_reppo_on_a_fixed_batch(mode):
    reppo, safe = _make_reppo(), _make_safe(constraint_mode=mode, lambda_init=0.0)
    obs, old_mu, old_sigma = _fixed_actor_batch()
    torch.manual_seed(5)
    m_r = reppo._update_actor(obs, obs, old_mu, old_sigma)
    torch.manual_seed(5)
    m_s = safe._update_actor(obs, obs, old_mu, old_sigma)
    assert m_s["actor_loss"] == m_r["actor_loss"] and m_s["actor_grad_norm"] == m_r["actor_grad_norm"]
    for (k, p_r), p_s in zip(reppo.policy.actor.named_parameters(), safe.policy.actor.parameters()):
        torch.testing.assert_close(p_s, p_r, rtol=0, atol=0, msg=k)


def test_lagrangian_objective_divides_the_whole_q_term():
    alg = _make_safe(constraint_mode="lagrangian", lambda_init=3.0)
    obs, act = torch.randn(6, OBS), torch.rand(6, ACT) * 2 - 1
    q_r = alg.policy.evaluate_q(obs, act, normalized=True).squeeze(-1)
    q_c = alg.policy.evaluate_cost_q(obs, act, normalized=True)[:, 0]
    params = (torch.zeros(6, ACT), torch.ones(6, ACT))
    torch.testing.assert_close(alg._actor_q_objective(obs, act, q_r, params, params), (q_r - 3.0 * q_c) / 4.0)


@pytest.mark.parametrize("mode", ["lagrangian", "state_hinge"])
def test_constrained_actor_step_leaves_no_gradient_in_the_critics(mode):
    alg = _make_safe(constraint_mode=mode, lambda_init=3.0)
    obs, old_mu, old_sigma = _fixed_actor_batch()
    alg._update_actor(obs, obs, old_mu, old_sigma)
    critics = list(alg.policy.critic.parameters()) + list(alg.policy.cost_critics.parameters())
    assert all(p.grad is None for p in critics)
    assert all(p.requires_grad for p in alg.policy.cost_critics.parameters())


# ---------------------------------------------------------------------------
# Per-state hinge (test 7)
# ---------------------------------------------------------------------------


def _hinge_alg(shared_noise=False, slack=0.0, **kw):
    alg = _make_safe(constraint_mode="state_hinge", lambda_init=3.0, hinge_shared_noise=shared_noise, **kw)
    alg._hinge_slack = torch.tensor([slack])
    return alg


def _linear_cost_q(offset_scale=0.0):
    w = torch.tensor([0.7, -0.4])
    return lambda obs, act, normalized=False: ((act * w).sum(-1) + offset_scale * obs.sum(-1).sin()).unsqueeze(-1)


@pytest.mark.parametrize("shared_noise", [False, True])
def test_hinge_ignores_a_state_dependent_critic_offset(shared_noise):
    obs, old_mu, old_sigma = _fixed_actor_batch()
    new, old = (old_mu + 0.3, old_sigma), (old_mu, old_sigma)
    act, q_r = torch.tanh(new[0]), torch.zeros(8)
    out = []
    for offset in (0.0, 50.0):
        alg = _hinge_alg(shared_noise)
        alg.policy.evaluate_cost_q = _linear_cost_q(offset)
        out.append(alg._actor_q_objective(obs, act, q_r, new, old))
    assert out[0].abs().max() > 0
    torch.testing.assert_close(out[1], out[0], rtol=0, atol=1e-4)


def test_hinge_mean_sample_form_is_zero_for_the_collecting_policy():
    obs, mu, _ = _fixed_actor_batch()
    params = (mu, torch.full_like(mu, 1e-12))  # every sample is the mean action
    for slack in (0.0, 0.002):
        alg = _hinge_alg(slack=slack)
        alg.policy.evaluate_cost_q = _linear_cost_q()
        q_r = torch.randn(8)
        torch.testing.assert_close(alg._actor_q_objective(obs, torch.tanh(mu), q_r, params, params), q_r / 4.0)
    # Over budget the slack is negative: every state must get cheaper, so standing still is penalised.
    alg = _hinge_alg(slack=-0.01)
    alg.policy.evaluate_cost_q = _linear_cost_q()
    out = alg._actor_q_objective(obs, torch.tanh(mu), torch.zeros(8), params, params)
    torch.testing.assert_close(out, torch.full((8,), -3.0 * 0.01 / 4.0), rtol=1e-3, atol=1e-7)


def test_shared_noise_makes_the_change_exactly_zero_for_the_collecting_policy():
    obs, mu, sigma = _fixed_actor_batch()
    _, change = _hinge_alg(shared_noise=True)._state_cost_change(obs, torch.tanh(mu), (mu, sigma), (mu, sigma))
    assert change.abs().max() == 0.0
    _, noisy = _hinge_alg(shared_noise=False)._state_cost_change(obs, torch.tanh(mu), (mu, sigma), (mu, sigma))
    assert noisy.abs().max() > 0.0


def test_shared_and_independent_noise_estimate_the_same_change():
    _, mu, sigma = _fixed_actor_batch()
    obs, old, new = torch.zeros(8, OBS), (mu, sigma), (mu + 0.2, sigma * 0.9)
    est = []
    for shared in (False, True):
        alg = _hinge_alg(shared, hinge_num_new_actions=40_000, hinge_num_old_actions=40_000)
        alg.policy.evaluate_cost_q = _linear_cost_q()
        est.append(alg._state_cost_change(obs, torch.tanh(new[0]), new, old)[1])
    torch.testing.assert_close(est[0], est[1], rtol=0, atol=0.02)


def test_hinge_slack_follows_the_measured_cost_and_is_logged():
    alg = _make_safe(constraint_mode="state_hinge")
    _rollout(alg, _env_stream(), safe=True)
    out = alg.update(current_costs=[0.8 * D], iteration=0)
    assert out["hinge_slack_0"] == pytest.approx((1 - alg.gamma) * 0.2)
    assert 0.0 <= out["hinge_active_frac_0"] <= 1.0 and out["hinge_violation_0"] >= 0.0
    assert "hinge_cost_change_0" in out and "lambda_c_0" in out


def test_multiplier_steps_once_per_update_on_the_native_cost_and_holds_without_one():
    alg = _make_safe(constraint_mode="lagrangian", lagrangian_pid=(0.0, 0.5, 0.0), lambda_init=0.0)
    _rollout(alg, _env_stream(), safe=True)
    out = alg.update(current_costs=[D + 4.0], iteration=0)
    assert out["lambda_c"] == out["lambda_c_0"] == out["pid_i_0"] == pytest.approx(2.0)  # Ki * (J - d)
    _rollout(alg, _env_stream(seed=5), safe=True)
    assert alg.update(current_costs=None, iteration=1)["lambda_c"] == pytest.approx(2.0)


def test_checkpoint_restores_the_multiplier_and_the_pid_state():
    alg = _make_safe(constraint_mode="lagrangian")
    for cost in (80.0, 60.0, 41.0):
        alg.pid.step([cost])
    fresh = _make_safe(seed=9, constraint_mode="lagrangian")
    fresh.load_extra_state(copy.deepcopy(alg.extra_state_dict()))
    assert fresh.lambdas == alg.lambdas and fresh.pid.state_dict() == alg.pid.state_dict()
    assert fresh.pid.step([30.0]) == alg.pid.step([30.0])  # the delay queue and EMAs continue too


# ---------------------------------------------------------------------------
# Cost targets (tests 2, 3, 4)
# ---------------------------------------------------------------------------


def test_cost_target_does_not_depend_on_the_temperature():
    low, high = _make_safe(), _make_safe()
    with torch.no_grad():
        high.log_alpha_temp.fill_(2.0)
    stream = _env_stream(seed=3)
    torch.manual_seed(11)
    _rollout(low, stream, safe=True)
    torch.manual_seed(11)
    _rollout(high, stream, safe=True)
    torch.testing.assert_close(high.storage.cost_returns, low.storage.cost_returns, rtol=0, atol=0)
    assert not torch.allclose(high.storage.returns, low.storage.returns)


def test_one_step_cost_target_uses_the_reward_targets_next_action():
    alg = _make_safe(steps=1)
    seen = []
    original_sample = alg.policy.sample_with_log_prob

    def counting_sample(*args, **kwargs):
        out = original_sample(*args, **kwargs)
        seen.append(out[0].detach().clone())
        return out

    alg.policy.sample_with_log_prob = counting_sample
    recorded = []
    original_hook = alg._collect_extra_bootstrap

    def recording_hook(next_obs, next_actions):
        recorded.append((next_obs.clone(), next_actions.clone()))
        original_hook(next_obs, next_actions)

    alg._collect_extra_bootstrap = recording_hook
    obs0, steps = _env_stream(steps=1)
    nxt, rew, cost, done, infos = steps[0]
    alg.act(obs0, obs0)
    alg.process_env_step(rew, cost, done, infos, next_obs=nxt, next_critic_obs=nxt)
    assert len(seen) == 1  # one a' for the reward bootstrap, the cost bootstrap reuses it
    next_obs_n, next_a = recorded[0]
    torch.testing.assert_close(next_a, seen[0], rtol=0, atol=0)
    alg.compute_returns(nxt)
    alg.compute_cost_returns(nxt)
    with torch.no_grad():
        q_next = alg.policy.evaluate_cost_q(next_obs_n, next_a, normalized=True)
    expected = cost.view(-1, 1) * alg.cost_scale + alg.gamma * q_next
    torch.testing.assert_close(alg.storage.cost_returns[0], expected, rtol=1e-6, atol=1e-6)


def test_truncation_bootstraps_from_final_observation_and_cuts_the_trace():
    alg = _make_safe(steps=2)
    recorded = []
    original_hook = alg._collect_extra_bootstrap
    alg._collect_extra_bootstrap = lambda o, a: (recorded.append((o.clone(), a.clone())), original_hook(o, a))[1]
    stream = _env_stream(steps=2, time_out_at=0)
    _rollout(alg, stream, safe=True)
    nxt0, final = stream[1][0][0], stream[1][0][4]["final_observation"]
    # observation normalization is off here, so states compare exactly. Env 0 timed out at step 0:
    # its bootstrap state is the final observation, the others bootstrap from the next obs, and the
    # cost bootstrap uses the same s' as the reward target.
    torch.testing.assert_close(recorded[0][0][0], final[0], rtol=0, atol=0)
    torch.testing.assert_close(recorded[0][0][1:], nxt0[1:], rtol=0, atol=0)
    torch.testing.assert_close(recorded[0][0], alg.storage.next_privileged_observations[0], rtol=0, atol=0)
    with torch.no_grad():
        q0 = alg.policy.evaluate_cost_q(*recorded[0], normalized=True)
    c0 = stream[1][0][2][0] * alg.cost_scale[0]
    # trace cut: target = c + gamma * Q_c(s', a'), no lambda blend with the next episode's target
    torch.testing.assert_close(alg.storage.cost_returns[0, 0, 0], c0 + alg.gamma * q0[0, 0], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("mask_truncated", [True, False])
def test_cost_critic_follows_the_reward_critics_truncation_mask_setting(mask_truncated):
    """A batch of truncated steps trains the cost critic only when ``critic_mask_truncated`` is off."""
    alg = _make_safe(critic_mask_truncated=mask_truncated)
    before = copy.deepcopy(alg.policy.cost_critics.state_dict())
    obs, act = torch.randn(8, OBS), torch.zeros(8, ACT)
    loss = alg._update_cost_critic(obs, act, torch.ones(8, 1), torch.ones(8, 1))
    changed = any(not torch.equal(v, before[k]) for k, v in alg.policy.cost_critics.state_dict().items())
    assert (loss > 0.0) is (not mask_truncated)
    assert changed is (not mask_truncated)


def test_constant_on_budget_cost_has_unit_scaled_value_at_the_fixed_point():
    alg = _make_safe()
    gamma = alg.gamma
    # cost at rate d/T per step scales to exactly 1 - gamma
    torch.testing.assert_close(alg.cost_scale * D / T_EP, torch.tensor([1.0 - gamma]), rtol=1e-6, atol=0)
    alg.policy.evaluate_cost_q = lambda obs, act, normalized=False: torch.ones(obs.shape[0], 1)
    obs0, steps = _env_stream()
    steps = [(nxt, rew, torch.full((N,), D / T_EP), done, infos) for nxt, rew, _, done, infos in steps]
    _rollout(alg, (obs0, steps), safe=True)
    torch.testing.assert_close(
        alg.storage.cost_returns, torch.ones_like(alg.storage.cost_returns), rtol=1e-6, atol=1e-6
    )


# ---------------------------------------------------------------------------
# Cost head preserves the mean (test 5, uniform grid)
# ---------------------------------------------------------------------------


def test_cost_head_fits_the_mean_of_a_two_point_target():
    alg = _make_safe(learning_rate=3e-3, max_grad_norm=10.0)
    g = torch.Generator().manual_seed(0)
    obs = torch.zeros(256, OBS)
    act = torch.zeros(256, ACT)
    for _ in range(400):
        target = torch.where(torch.rand(256, generator=g) < 0.5, 0.3, 1.7).view(-1, 1)
        alg._update_cost_critic(obs, act, target, torch.zeros(256, 1))
    with torch.no_grad():
        fitted = alg.policy.evaluate_cost_q(obs[:1], act[:1], normalized=True).item()
    assert fitted == pytest.approx(1.0, abs=0.03)


# ---------------------------------------------------------------------------
# Plumbing: checkpoint (test 8), logging, input checks
# ---------------------------------------------------------------------------


def test_checkpoint_round_trip_restores_cost_critics_and_their_optimizer():
    alg = _make_safe()
    _rollout(alg, _env_stream(), safe=True)
    alg.update(current_costs=[10.0], iteration=0)
    state, policy_sd = copy.deepcopy(alg.extra_state_dict()), copy.deepcopy(alg.policy.state_dict())
    assert "cost_critic_optimizer" in state and any(k.startswith("cost_critics.0.") for k in policy_sd)
    fresh = _make_safe(seed=9)
    fresh.policy.load_state_dict(policy_sd)
    fresh.load_extra_state(state)
    a, b = fresh.cost_critic_optimizer.state_dict(), alg.cost_critic_optimizer.state_dict()
    assert a["state"].keys() == b["state"].keys() and len(a["state"]) > 0
    for k in a["state"]:
        torch.testing.assert_close(a["state"][k]["exp_avg"], b["state"][k]["exp_avg"])
    x, u = torch.randn(3, OBS), torch.rand(3, ACT) * 2 - 1
    torch.testing.assert_close(fresh.policy.evaluate_cost_q(x, u), alg.policy.evaluate_cost_q(x, u))


def test_update_logs_cost_metrics_and_diagnostics():
    alg = _make_safe()
    _rollout(alg, _env_stream(), safe=True)
    out = alg.update(current_costs=[30.0], iteration=0)
    for key in (
        "cost_critic_loss",
        "cost_critic_grad_norm",
        "cost_critic_clip_frac",
        "lambda_c",
        "J_hat_0",
        "cost_q_bias_0",
        "cost_q_implied_J_0",
        "frac_cost_targets_clipped_0",
        "cost_q_within_state_std_0",
        "cost_q_across_state_std_0",
        "cost_q_resid_std_0",
        "frac_action_saturated",
        "kl_p99",
        "kl_max",
    ):
        assert key in out, key
    assert out["lambda_c"] == 0.0 and out["J_hat_0"] == 30.0
    assert out["kl_max"] >= out["kl_p99"] >= 0.0


def test_input_checks():
    alg = _make_safe()
    obs0, steps = _env_stream(steps=1)
    nxt, rew, cost, done, infos = steps[0]
    alg.act(obs0, obs0)
    with pytest.raises(ValueError, match="next_obs"):
        alg.process_env_step(rew, cost, done, infos)
    with pytest.raises(ValueError, match="cost channels"):
        alg.process_env_step(rew, torch.zeros(N, 2), done, infos, next_obs=nxt, next_critic_obs=nxt)
    policy = SafeREPPOActorCritic(num_costs=1, **_policy_kwargs())
    with pytest.raises(ValueError, match="max_episode_length"):
        SafeREPPO(policy, cost_limits=[D], **_alg_kwargs())
    with pytest.raises(ValueError, match="constraint_mode"):
        SafeREPPO(policy, cost_limits=[D], max_episode_length=T_EP, constraint_mode="typo", **_alg_kwargs())
    with pytest.raises(ValueError, match="cost_limits"):
        SafeREPPO(policy, cost_limits=[D, D], max_episode_length=T_EP, **_alg_kwargs())


def test_a_zero_pid_target_is_allowed_and_keeps_the_positive_cost_scale():
    # "No falls at all": the PID target is 0 while the cost scale keeps its positive reference d.
    alg = _make_safe(
        constraint_mode="lagrangian", lagrangian_pid=(0.0, 0.5, 0.0), lambda_init=0.0, pid_cost_limits=[0.0]
    )
    assert float(alg.cost_scale[0]) == pytest.approx((1.0 - alg.gamma) * T_EP / D)
    _rollout(alg, _env_stream(), safe=True)
    assert alg.update(current_costs=[0.2], iteration=0)["lambda_c"] == pytest.approx(0.1)  # Ki * (0.2 - 0)
    policy = SafeREPPOActorCritic(num_costs=1, **_policy_kwargs())
    with pytest.raises(ValueError, match="pid_cost_limits"):
        SafeREPPO(policy, cost_limits=[D], max_episode_length=T_EP, pid_cost_limits=[-1.0], **_alg_kwargs())
    with pytest.raises(ValueError, match="cost_limits must be positive"):
        SafeREPPO(policy, cost_limits=[0.0], max_episode_length=T_EP, **_alg_kwargs())
