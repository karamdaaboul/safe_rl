"""Safe-REPPO options: the detached actor cost term and the auxiliary-loss normalisation."""

from __future__ import annotations

import copy

import pytest
import torch

from tests.algorithms.test_safe_reppo import _env_stream, _make_safe, _rollout

TOL = {"rtol": 1e-4, "atol": 1e-6}


def _batch(seed=7, shift=0.0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(16, 5, generator=g)
    return obs, torch.randn(16, 2, generator=g) + shift, torch.rand(16, 2, generator=g) + 0.5


def _live_cost_critic(alg):
    """Drop the cost critics' learnable zero prior (prior_scale x hl_gauss(0) added to the logits).

    At initialisation that prior puts nearly all softmax mass on the zero atom, so dQ_c/da is ~1e-9 and the direct
    cost path is numerically invisible; without it the freshly initialised head gives a non-trivial action gradient.
    """
    with torch.no_grad():
        for critic in alg.policy.cost_critics:
            critic.zero_dist.zero_()
    return alg


def _pair(lam, desired_kl):
    """A (direct cost gradient) and S (detached) with the same parameters, optimiser state and multiplier."""
    a = _make_safe(constraint_mode="lagrangian", lambda_init=lam, desired_kl=desired_kl, max_grad_norm=1e9)
    _live_cost_critic(a)
    s = copy.deepcopy(a)
    s.detach_actor_cost = True
    assert a.lambdas == s.lambdas == [lam]
    return a, s


def _grads_at_step(alg, obs, old_mu, old_sigma, seed=5):
    """Actor gradients as the optimiser sees them (unclipped here), and the logged metrics; the step is applied."""
    seen = {}
    step = alg.optimizer.step

    def record(*args, **kwargs):
        seen["g"] = [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in alg.policy.actor.parameters()]
        return step(*args, **kwargs)

    alg.optimizer.step = record
    torch.manual_seed(seed)
    metrics = alg._update_actor(obs, obs, old_mu, old_sigma)
    alg.optimizer.step = step
    return seen["g"], metrics


def _probe(alg, obs, old_mu, old_sigma, seed=5):
    """The action sample and the clipped-KL estimate of ``_update_actor``, with the same draws in the same order."""
    pol = alg.policy
    torch.manual_seed(seed)
    action, _, mu_new, sigma_new = pol.sample_with_log_prob(obs, normalized=True)
    new_td = pol.squashed(torch.distributions.Normal(mu_new, sigma_new.clamp_min(1e-8)))
    with torch.no_grad():
        old_td = pol.squashed(torch.distributions.Normal(old_mu, old_sigma.clamp_min(1e-8)))
        old_a = pol._clamp_squashed(old_td.sample((16,)))
        kl = (old_td.log_prob(old_a).sum(-1) - new_td.log_prob(old_a).sum(-1)).mean(0)
    return action, kl.detach()


def _cost_grad(alg, obs, action, weight):
    """d/d(actor) of mean_b[weight_b * Q_c(s_b, a_b(theta))] through the reparameterised sample ``action``."""
    alg._set_critic_grad(False)
    qc = alg.policy.evaluate_cost_q(obs, action, normalized=True)[:, 0]
    params = list(alg.policy.actor.parameters())
    grads = torch.autograd.grad((weight * qc).mean(), params, allow_unused=True)
    alg._set_critic_grad(True)
    return [torch.zeros_like(p) if g is None else g for g, p in zip(grads, params)]


@pytest.mark.parametrize("lam", [0.0, 3.0])
def test_detached_cost_keeps_the_objective_and_drops_exactly_the_weighted_cost_gradient(lam):
    obs, old_mu, old_sigma = _batch()
    a, s = _pair(lam, desired_kl=1e9)  # every sample inside the KL bound
    probe = copy.deepcopy(a)
    action, _ = _probe(probe, obs, old_mu, old_sigma)
    expected = _cost_grad(probe, obs, action, lam / (1.0 + lam))
    g_a, m_a = _grads_at_step(a, obs, old_mu, old_sigma)
    g_s, m_s = _grads_at_step(s, obs, old_mu, old_sigma)
    assert m_a["actor_loss"] == m_s["actor_loss"]  # identical forward values
    assert m_a["kl"] == m_s["kl"] and m_a["entropy"] == m_s["entropy"] and m_a["q_value"] == m_s["q_value"]
    for ga, gs, ge in zip(g_a, g_s, expected):
        torch.testing.assert_close(ga - gs, ge, **TOL)
    if lam == 0.0:
        assert all(torch.equal(ga, gs) for ga, gs in zip(g_a, g_s))
    else:
        assert max(float(ge.abs().max()) for ge in expected) > 1e-4  # the removed path is not trivially zero
    # S keeps reward and entropy gradients: its actor gradient is not zero.
    assert max(float(gs.abs().max()) for gs in g_s) > 1e-4


def test_closed_kl_gate_makes_the_detach_irrelevant():
    obs, old_mu, old_sigma = _batch()
    a, s = _pair(3.0, desired_kl=-1e9)  # every sample replaced by alpha_kl * KL
    g_a, m_a = _grads_at_step(a, obs, old_mu, old_sigma)
    g_s, m_s = _grads_at_step(s, obs, old_mu, old_sigma)
    assert m_a["actor_loss"] == m_s["actor_loss"]
    assert all(torch.equal(ga, gs) for ga, gs in zip(g_a, g_s))


def test_partly_open_gate_drops_the_cost_gradient_of_the_open_samples_only():
    obs, old_mu, old_sigma = _batch(shift=0.6)
    a, _ = _pair(3.0, desired_kl=1e9)
    probe = copy.deepcopy(a)
    action, kl = _probe(probe, obs, old_mu, old_sigma)
    bound = float(kl.median())  # about half the samples strictly inside
    gate = (kl < bound).float()
    assert 0 < int(gate.sum()) < gate.numel()
    a.desired_kl = bound
    s = copy.deepcopy(a)
    s.detach_actor_cost = True
    expected = _cost_grad(probe, obs, action, gate * 0.75)
    g_a, m_a = _grads_at_step(a, obs, old_mu, old_sigma)
    g_s, m_s = _grads_at_step(s, obs, old_mu, old_sigma)
    assert m_a["actor_loss"] == m_s["actor_loss"]
    assert abs(m_a["kl_frac_over_bound"] - (1.0 - float(gate.mean()))) < 1e-6
    for ga, gs, ge in zip(g_a, g_s, expected):
        torch.testing.assert_close(ga - gs, ge, **TOL)


def test_detached_run_keeps_targets_critic_training_and_the_live_pid():
    """One rollout and update on the same data: targets, critics and multiplier agree; only the actors differ."""
    a = _live_cost_critic(_make_safe(constraint_mode="lagrangian", lambda_init=0.5))
    s = copy.deepcopy(a)
    s.detach_actor_cost = True
    cost0 = copy.deepcopy(a.policy.cost_critics.state_dict())
    stream = _env_stream()
    for alg in (a, s):
        torch.manual_seed(1000)  # the same collection draws
        _rollout(alg, stream, safe=True)
    torch.testing.assert_close(a.storage.cost_returns, s.storage.cost_returns, rtol=0, atol=0)
    torch.testing.assert_close(a.storage.returns, s.storage.returns, rtol=0, atol=0)
    torch.manual_seed(11)
    m_a = a.update(current_costs=[60.0])
    torch.manual_seed(11)
    m_s = s.update(current_costs=[60.0])
    assert a.lambdas == s.lambdas and a.lambdas[0] > 0.5  # each run steps its own PID, here on the same J_hat
    assert m_a["cost_critic_loss"] == m_s["cost_critic_loss"]
    for name in ("cost_critics", "critic"):
        sd_a, sd_s = getattr(a.policy, name).state_dict(), getattr(s.policy, name).state_dict()
        for k, v in sd_a.items():
            torch.testing.assert_close(v, sd_s[k], rtol=0, atol=0, msg=f"{name}.{k}")
    assert any(not torch.equal(v, cost0[k]) for k, v in s.policy.cost_critics.state_dict().items())  # S learns Q_c
    assert any(not torch.equal(p, q) for p, q in zip(a.policy.actor.parameters(), s.policy.actor.parameters()))


def test_detach_is_refused_outside_the_lagrangian_mode():
    with pytest.raises(ValueError):
        _make_safe(constraint_mode="none", detach_actor_cost=True)


def test_aux_normalisation_is_reward_critic_only():
    a = _make_safe(constraint_mode="lagrangian", lambda_init=1.0)
    a0 = copy.deepcopy(a)
    a0.aux_loss_norm = "none"
    g = torch.Generator().manual_seed(3)
    pred, target = 5.0 * torch.randn(16, 8, generator=g), 5.0 * torch.randn(16, 8, generator=g)
    p0, t0 = a0._aux_feature_pair(pred, target)
    assert torch.equal(p0, pred) and torch.equal(t0, target)  # the reference raw MSE
    p1, _ = a._aux_feature_pair(pred, target)
    torch.testing.assert_close(p1.pow(2).mean(-1), torch.ones(16), rtol=1e-4, atol=1e-4)
    obs, old_mu, _ = _batch()
    ret, trunc = 3.0 * torch.rand(16, 1, generator=g), torch.zeros(16, 1)
    for alg in (a, a0):
        alg._update_cost_critic(obs, torch.tanh(old_mu), ret, trunc)
    sd0 = a0.policy.cost_critics.state_dict()
    for k, v in a.policy.cost_critics.state_dict().items():
        torch.testing.assert_close(v, sd0[k], rtol=0, atol=0, msg=k)
