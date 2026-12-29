"""Safe-REPPO options: a PID setpoint separate from the cost limit, and the read-only shadow cost rate (GPU only)."""

from __future__ import annotations

import torch

import pytest

from safe_rl.algorithms import SafeREPPO
from safe_rl.models import SafeREPPOActorCritic
from safe_rl.utils.pid_lagrangian import PIDLagrangian

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="these tests run on the GPU")

DEV = "cuda"
OBS, ACT, N, H = 5, 2, 4, 3
T_EP, D = 100, 25.0
CRITIC = {"num_atoms": 21, "v_min": -5.0, "v_max": 5.0, "hidden_dim": 16}
COST_CRITIC = {"num_atoms": 41, "v_min": 0.0, "v_max": 10.0}


def _policy():
    return SafeREPPOActorCritic(
        num_actor_obs=OBS,
        num_critic_obs=OBS,
        num_actions=ACT,
        num_costs=1,
        cost_critic_kwargs=COST_CRITIC,
        actor_type="stochastic",
        critic_type="reference",
        squash="tanh",
        actor_kwargs={"hidden_dims": [16], "activation": "elu"},
        critic_kwargs=CRITIC,
    ).to(DEV)


def _make(seed=0, **kw):
    torch.manual_seed(seed)
    args = dict(
        cost_limits=[D],
        max_episode_length=T_EP,
        constraint_mode="lagrangian",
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
        device=DEV,
    )
    args.update(kw)
    alg = SafeREPPO(_policy(), **args)
    alg.init_storage("saferl", N, H, [OBS], [OBS], [ACT])
    return alg


def _stream(seed=123, time_out_at=1):
    g = torch.Generator(device=DEV).manual_seed(seed)
    obs0 = torch.randn(N, OBS, generator=g, device=DEV)
    out = []
    for t in range(H):
        nxt = torch.randn(N, OBS, generator=g, device=DEV)
        rew = torch.randn(N, generator=g, device=DEV)
        cost = (torch.rand(N, generator=g, device=DEV) < 0.4).float() * 0.25  # adapter units (native x 0.25)
        tout = torch.zeros(N, device=DEV)
        infos = {"time_outs": tout}
        if t == time_out_at:
            tout[0] = 1.0
            infos["final_observation"] = torch.randn(N, OBS, generator=g, device=DEV)
        out.append((nxt, rew, cost, torch.zeros(N, device=DEV), infos))
    return obs0, out


def _rollout(alg, stream):
    obs, steps = stream
    for nxt, rew, cost, done, infos in steps:
        alg.act(obs, obs)
        alg.process_env_step(rew, cost, done, infos, next_obs=nxt, next_critic_obs=nxt)
        obs = nxt
    alg.compute_returns(obs)
    alg.compute_cost_returns(obs)


def _train(alg, costs=(30.0, 22.0)):
    out = []
    for it, j in enumerate(costs):
        torch.manual_seed(1000 + it)
        _rollout(alg, _stream(seed=100 + it))
        cost_returns = alg.storage.cost_returns.clone()
        out.append((cost_returns, alg.update(current_costs=[j], iteration=it)))
    return out


def _assert_same_params(a, b):
    sb = b.policy.state_dict()
    for k, v in a.policy.state_dict().items():
        torch.testing.assert_close(sb[k], v, rtol=0, atol=0, msg=k)


def test_arm_a_extras_leave_training_bit_identical():
    """Shadow logging and the default setpoint change nothing: A is the current trainer."""
    ref, arm_a = _make(), _make(shadow_num_envs=2)
    out_ref, out_a = _train(ref), _train(arm_a)
    for (g_r, m_r), (g_a, m_a) in zip(out_ref, out_a):
        torch.testing.assert_close(g_a, g_r, rtol=0, atol=0)
        for key in ("value_function", "surrogate", "kl", "lambda_c", "cost_critic_loss"):
            assert m_a[key] == m_r[key], key
        assert m_a["pid_setpoint_0"] == D and "J_shadow_0" in m_a and "J_shadow_0" not in m_r
    _assert_same_params(ref, arm_a)


def test_shadow_rate_is_the_rollout_rate_of_the_first_envs():
    alg = _make(shadow_num_envs=2)
    obs, steps = _stream(seed=7)
    total = torch.zeros((), device=DEV)
    for nxt, rew, cost, done, infos in steps:
        total += cost[:2].sum()
        alg.act(obs, obs)
        alg.process_env_step(rew, cost, done, infos, next_obs=nxt, next_critic_obs=nxt)
        obs = nxt
    alg.compute_returns(obs)
    alg.compute_cost_returns(obs)
    m = alg.update(current_costs=[20.0], iteration=0)
    assert m["J_shadow_0"] == pytest.approx(total.item() / (2 * H) * T_EP, rel=1e-6)
    assert m["J_hat_0"] == 20.0  # the PID input is still the runner's full estimate


def test_arm_b_moves_only_the_setpoint():
    a, b = _make(), _make(pid_cost_limits=[31.25])
    torch.testing.assert_close(b.cost_scale, a.cost_scale, rtol=0, atol=0)  # c~ = c (1 - g) T / 25 in both
    assert b.pid.cost_limits == [31.25] and a.pid.cost_limits == [25.0]
    out_a, out_b = _train(a), _train(b)
    # Same first rollout and targets; the multiplier follows a PID on 31.25 instead of 25.
    torch.testing.assert_close(out_b[0][0], out_a[0][0], rtol=0, atol=0)
    ref = PIDLagrangian([31.25], gains=(0.1, 0.01, 0.01), lambda_init=0.001, lambda_max=100.0)
    for (_, m), j in zip(out_b, (30.0, 22.0)):
        assert m["lambda_c_0"] == pytest.approx(ref.step([j])[0], abs=0)
        assert m["pid_setpoint_0"] == 31.25 and m["cost_limit_0"] == 25.0


def test_same_forced_multiplier_gives_the_same_actor_step_in_a_and_b():
    a, b = _make(seed=3), _make(seed=3, pid_cost_limits=[31.25])
    for alg in (a, b):
        torch.manual_seed(11)
        _rollout(alg, _stream(seed=5))
        alg.pid.lambdas = [0.7]
    g = torch.Generator(device=DEV).manual_seed(0)
    obs = torch.randn(8, OBS, generator=g, device=DEV)
    old_mu, old_sigma = torch.randn(8, ACT, generator=g, device=DEV), torch.rand(8, ACT, generator=g, device=DEV) + 0.3
    res = []
    for alg in (a, b):
        torch.manual_seed(99)
        m = alg._update_actor(obs, obs, old_mu, old_sigma)
        res.append((m, [p.detach().clone() for p in alg.policy.actor.parameters()]))
    assert res[0][0]["actor_loss"] == res[1][0]["actor_loss"]
    for p_a, p_b in zip(res[0][1], res[1][1]):
        torch.testing.assert_close(p_b, p_a, rtol=0, atol=0)


def test_pid_setpoint_input_checks():
    with pytest.raises(ValueError):
        _make(pid_cost_limits=[0.0])
    with pytest.raises(ValueError):
        _make(pid_cost_limits=[25.0, 30.0])
