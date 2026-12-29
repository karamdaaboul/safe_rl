"""Budget-paced Safe-REPPO: the per-sample price from the episode's budget pace."""

from __future__ import annotations

import torch

import pytest

from safe_rl.algorithms import SafeREPPO, SafeREPPOBudget
from safe_rl.algorithms.safe_reppo_budget import pace_error, pace_price
from safe_rl.models import SafeREPPOActorCritic
from tests.algorithms.test_safe_reppo import ACT, COST_CRITIC, D, H, N, OBS, T_EP, _alg_kwargs, _policy_kwargs

RHO = 0.85


def _policy(seed=0):
    torch.manual_seed(seed)
    return SafeREPPOActorCritic(num_costs=1, cost_critic_kwargs=COST_CRITIC, **_policy_kwargs())


def _make_budget(seed=0, steps=H, **overrides):
    kw = dict(constraint_mode="lagrangian", pace_ratio=RHO, pace_gain=10.0)
    kw.update(overrides)
    alg = SafeREPPOBudget(_policy(seed), cost_limits=[D], max_episode_length=T_EP, **_alg_kwargs(**kw))
    alg.init_storage("saferl", N, steps, [OBS], [OBS], [ACT])
    return alg


def _make_pid(seed=0, **overrides):
    kw = dict(constraint_mode="lagrangian", pid_cost_limits=[RHO * D])
    kw.update(overrides)
    alg = SafeREPPO(_policy(seed), cost_limits=[D], max_episode_length=T_EP, **_alg_kwargs(**kw))
    alg.init_storage("saferl", N, H, [OBS], [OBS], [ACT])
    return alg


def _raw_obs(g, tau, b):
    """Random physics columns, then the env's raw [tau, b]."""
    return torch.cat([torch.randn(tau.shape[0], OBS - 2, generator=g), tau[:, None], b[:, None]], dim=-1)


def _stream(steps=H, seed=11):
    """Observations whose last two columns are a clock and a budget, with their expected pace errors."""
    g = torch.Generator().manual_seed(seed)
    taus = [torch.rand(N, generator=g) for _ in range(steps + 1)]
    bs = [torch.rand(N, generator=g) * 2 - 1 for _ in range(steps + 1)]
    obs = [_raw_obs(g, t, b) for t, b in zip(taus, bs)]
    pace = torch.stack([pace_error(t, b, RHO) for t, b in zip(taus[:-1], bs[:-1])])  # [steps, N]
    data = []
    for t in range(steps):
        data.append((obs[t + 1], torch.randn(N, generator=g), (torch.rand(N, generator=g) < 0.3).float()))
    return obs[0], data, pace


def _rollout(alg, stream):
    obs, data, _ = stream
    for nxt, rew, cost in data:
        alg.act(obs, obs)
        alg.process_env_step(
            rew, cost, torch.zeros(N), {"time_outs": torch.zeros(N)}, next_obs=nxt, next_critic_obs=nxt
        )
        obs = nxt
    alg.compute_returns(obs)
    alg.compute_cost_returns(obs)


# ---------------------------------------------------------------------------
# The price
# ---------------------------------------------------------------------------


def test_pace_error_and_price_by_hand():
    tau = torch.tensor([1.0, 0.5, 0.5, 0.0])
    b = torch.tensor([1.0, 0.6, 0.4, -1.0])
    p = pace_error(tau, b, RHO)
    torch.testing.assert_close(p, torch.tensor([0.0, -0.025, 0.175, 1.15]))
    # On pace: the PID's price. Budget to spare: cheaper, never negative. Behind: dearer, capped.
    torch.testing.assert_close(pace_price(0.2, p, 10.0, 100.0), torch.tensor([0.2, 0.0, 1.95, 11.7]))
    torch.testing.assert_close(pace_price(0.2, p, 10.0, 5.0)[-1], torch.tensor(5.0))


def test_pid_targets_the_pace_and_costs_keep_the_budget_scale():
    alg = _make_budget()
    assert alg.pid_cost_limits == [pytest.approx(RHO * D)] and alg.cost_limits == [D]
    torch.testing.assert_close(alg.cost_scale, torch.tensor([(1 - alg.gamma) * T_EP / D]))


def test_objective_uses_each_samples_price():
    alg = _make_budget(lambda_init=0.5)
    g = torch.Generator().manual_seed(3)
    obs, act = torch.randn(6, OBS, generator=g), torch.rand(6, ACT, generator=g) * 2 - 1
    alg._mb_pace = torch.tensor([-0.2, -0.05, 0.0, 0.03, 0.2, 2.0])
    q_r = alg.policy.evaluate_q(obs, act, normalized=True).squeeze(-1)
    q_c = alg.policy.evaluate_cost_q(obs, act, normalized=True)[:, 0]
    params = (torch.zeros(6, ACT), torch.ones(6, ACT))
    mu = torch.tensor([0.0, 0.0, 0.5, 0.8, 2.5, 20.5])
    torch.testing.assert_close(alg._actor_q_objective(obs, act, q_r, params, params), (q_r - mu * q_c) / (1 + mu))


def test_zero_gain_is_safe_reppo_pid_with_the_pace_target_on_a_fixed_batch():
    pid, budget = _make_pid(lambda_init=0.7), _make_budget(pace_gain=0.0, lambda_init=0.7)
    g = torch.Generator().manual_seed(7)
    obs = torch.randn(8, OBS, generator=g)
    old_mu, old_sigma = torch.randn(8, ACT, generator=g), torch.rand(8, ACT, generator=g) + 0.5
    budget._mb_pace = torch.randn(8, generator=g)  # any pace: the gain is zero
    torch.manual_seed(5)
    m_p = pid._update_actor(obs, obs, old_mu, old_sigma)
    torch.manual_seed(5)
    m_b = budget._update_actor(obs, obs, old_mu, old_sigma)
    assert m_b["actor_loss"] == m_p["actor_loss"] and m_b["actor_grad_norm"] == m_p["actor_grad_norm"]
    for (k, p_p), p_b in zip(pid.policy.actor.named_parameters(), budget.policy.actor.parameters()):
        torch.testing.assert_close(p_b, p_p, rtol=0, atol=0, msg=k)
    assert budget._mb_pace is None  # consumed by exactly one actor step


def test_zero_gain_trains_like_safe_reppo_pid_over_two_iterations():
    runs = {}
    for name, alg in (("pid", _make_pid()), ("budget", _make_budget(pace_gain=0.0))):
        out = []
        for it in range(2):
            torch.manual_seed(1000 + it)  # each algorithm replays the same global stream
            _rollout(alg, _stream(seed=40 + it))
            returns = alg.storage.returns.clone()
            out.append((returns, alg.update(current_costs=[30.0])))
        runs[name] = (alg, out)
    (pid, out_p), (budget, out_b) = runs["pid"], runs["budget"]
    for (r_p, m_p), (r_b, m_b) in zip(out_p, out_b):
        torch.testing.assert_close(r_b, r_p, rtol=0, atol=0)
        for key in ("value_function", "surrogate", "kl", "q_value", "cost_critic_loss", "lambda_c"):
            assert m_b[key] == m_p[key], key
    for (k, p_p), p_b in zip(pid.policy.state_dict().items(), budget.policy.state_dict().values()):
        torch.testing.assert_close(p_b, p_p, rtol=0, atol=0, msg=k)


def test_pid_i_band_reaches_the_controller_and_is_logged():
    assert _make_budget().pid.i_band is None  # default: the controller integrates always
    alg = _make_budget(pid_i_band=1.0)
    assert alg.pid.i_band == 1.0
    before = list(alg.pid.integral)
    _rollout(alg, _stream(seed=5))
    m = alg.update(current_costs=[30.0 * RHO * D])  # every episode falling: far above the target
    assert m["pid_i_active_0"] == 0.0 and alg.pid.integral == before
    _rollout(alg, _stream(seed=6))
    m = alg.update(current_costs=[1.2 * RHO * D])  # near the target: the integral moves again
    assert m["pid_i_active_0"] == 1.0 and alg.pid.integral[0] > before[0]


# ---------------------------------------------------------------------------
# Collection and minibatch alignment
# ---------------------------------------------------------------------------


def test_each_minibatch_gets_the_pace_of_its_own_samples():
    alg = _make_budget(steps=H)
    stream = _stream(steps=H)
    _rollout(alg, stream)
    torch.testing.assert_close(alg._pace_buf, stream[2])
    expected = stream[2].flatten(0, 1)  # [T * N], the storage's flatten order
    seen = []
    original = SafeREPPOBudget._after_critic_update

    def record(self, idx, critic_obs, actions, truncated):
        original(self, idx, critic_obs, actions, truncated)
        seen.append((idx.clone(), self._mb_pace.clone()))

    alg._after_critic_update = record.__get__(alg)
    metrics = alg.update(current_costs=[30.0])
    assert len(seen) == alg.num_mini_batches * alg.num_learning_epochs
    for idx, mb in seen:
        torch.testing.assert_close(mb, expected[idx])
    for key in ("pace_error_mean", "price_mean", "price_frac_zero", "price_frac_above_lambda"):
        assert torch.isfinite(torch.tensor(metrics[key])), key
    torch.testing.assert_close(torch.tensor(metrics["pace_error_mean"]), expected.mean())


def test_update_needs_a_full_rollout():
    alg = _make_budget()
    obs, data, _ = _stream()
    alg.act(obs, obs)
    with pytest.raises(RuntimeError):
        alg.update(current_costs=[30.0])


def test_normalised_columns_are_rejected():
    alg = _make_budget()
    obs = torch.zeros(N, OBS)
    obs[:, -2] = 3.0  # not a raw time-left value
    with pytest.raises(ValueError):
        alg.act(obs, obs)


def test_constrained_step_leaves_no_gradient_in_the_critics():
    alg = _make_budget(lambda_init=1.0)
    g = torch.Generator().manual_seed(9)
    obs = torch.randn(8, OBS, generator=g)
    alg._mb_pace = torch.randn(8, generator=g)
    alg._update_actor(obs, obs, torch.randn(8, ACT, generator=g), torch.rand(8, ACT, generator=g) + 0.5)
    for p in list(alg.policy.critic.parameters()) + list(alg.policy.cost_critics.parameters()):
        assert p.grad is None or torch.count_nonzero(p.grad) == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"constraint_mode": "none"},
        {"pace_ratio": 0.0},
        {"pace_ratio": 1.2},
        {"pace_gain": -1.0},
        {"pid_cost_limits": [D]},
        {"detach_actor_cost": True},
    ],
)
def test_input_checks(overrides):
    with pytest.raises(ValueError):
        _make_budget(**overrides)
    with pytest.raises(ValueError):
        SafeREPPOBudget(
            SafeREPPOActorCritic(num_costs=2, cost_critic_kwargs=COST_CRITIC, **_policy_kwargs()),
            cost_limits=[D, D],
            max_episode_length=T_EP,
            **_alg_kwargs(constraint_mode="lagrangian"),
        )


# ---------------------------------------------------------------------------
# Through the runner, from the real config
# ---------------------------------------------------------------------------


class _BudgetEnv:
    """Four envs, 6-step episodes, raw [tau, b] columns as BudgetPlaygroundVecEnv appends them."""

    num_envs, num_actions, device, cost_limits, max_episode_length = 4, 2, "cpu", [25.0], 6

    def __init__(self):
        from safe_rl.env.wrappers.budget_playground_vec_env import budget_features

        self._features = budget_features
        self.t = torch.zeros(4, dtype=torch.long)
        self.c = torch.zeros(4)
        self.g = torch.Generator().manual_seed(0)

    def _obs(self):
        feats = self._features(self.t, self.c, self.max_episode_length, self.cost_limits[0])
        return torch.cat([torch.randn(4, 3, generator=self.g), feats], dim=-1)

    def get_observations(self):
        return self._obs(), {"observations": {}}

    def step(self, actions):
        cost = torch.tensor([10.0, 0.0, 5.0, 1.0])
        self.t += 1
        self.c += cost
        final = self._obs()
        done = self.t >= self.max_episode_length
        self.t[done] = 0
        self.c[done] = 0.0
        extras = {"observations": {}, "costs": cost, "time_outs": done.float(), "final_observation": final}
        return self._obs(), torch.randn(4, generator=self.g), done.float(), extras


def test_runner_trains_the_real_config_with_its_pace_target(tmp_path):
    from safe_rl.runners import OnPolicyRunner
    from safe_rl.runners.registry import ON_POLICY_TRAINING_TYPES
    from scripts.train.train_safety_gymnasium import load_train_cfg

    assert ON_POLICY_TRAINING_TYPES["SafeREPPOBudget"] == "saferl"
    train_cfg = load_train_cfg("config/safe_mjx/safe_reppo_budget.yaml")[0]
    train_cfg["policy"]["actor_kwargs"]["hidden_dims"] = [16]
    for key in ("critic_kwargs", "cost_critic_kwargs"):
        train_cfg["policy"].setdefault(key, {})["hidden_dim"] = 16
    train_cfg["algorithm"].update({"num_mini_batches": 2, "num_learning_epochs": 1})
    train_cfg["num_steps_per_env"] = 4
    train_cfg["logger"] = "tensorboard"  # the config logs to wandb; tests stay local
    runner = OnPolicyRunner(_BudgetEnv(), train_cfg, log_dir=str(tmp_path), device="cpu")
    alg = runner.alg
    assert isinstance(alg, SafeREPPOBudget) and alg.max_episode_length == 6
    assert alg.pid_cost_limits == [pytest.approx(0.85 * 25.0)] and alg.pace_gain == 10.0
    seen = []
    update = alg.update

    def record(*args, **kwargs):
        seen.append(update(*args, **kwargs))
        return seen[-1]

    alg.update = record
    runner.learn(2)
    assert len(seen) == 2 and all(torch.isfinite(torch.tensor(m["price_mean"])) for m in seen)
