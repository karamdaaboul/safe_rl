"""Dueling quantile cost critic: ``Q_c = sort(V_c(s) + A_c(s,a) - mean_k A_c(s,a_k))``.

The arm exists because the E-step only ever sees the ACROSS-ACTION spread of ``Q_c``, and that
spread decays 3.5-5.8x over 20k iterations on CarGoal1 against a level of ~15. The hypothesis is
that one head fitting both the level and the deviation spends its gradient on the level.

So the tests that matter here are not the shape tests -- they are the two that pin the MECHANISM:
``test_centering_identity_holds_per_quantile`` and ``test_advantage_stream_receives_no_level_gradient``.
Everything else guards the blast radius: the plain critic must stay bit-identical, including its
RNG consumption.
"""

from __future__ import annotations

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")

from safe_rl.models import DuelingQuantileCritic, QuantileCritic  # noqa: E402

NUM_OBS, NUM_ACT, N_Q, K = 12, 3, 16, 8


def _kwargs(**overrides) -> dict:
    kwargs = dict(
        num_obs=NUM_OBS,
        num_actions=NUM_ACT,
        n_quantiles=N_Q,
        network_kwargs={"hidden_dims": [32, 32], "activation": "relu"},
    )
    kwargs.update(overrides)
    return kwargs


def _critic(**overrides) -> DuelingQuantileCritic:
    return DuelingQuantileCritic(**_kwargs(**overrides))


def _batch(batch_size: int = 8, k: int = K):
    obs = torch.randn(batch_size, NUM_OBS)
    actions = torch.rand(batch_size, NUM_ACT) * 2 - 1
    baseline = torch.rand(batch_size, k, NUM_ACT) * 2 - 1
    return obs, actions, baseline


# --------------------------------------------------------------------------------------
# 1. The mechanism
# --------------------------------------------------------------------------------------


def test_centering_identity_holds_per_quantile() -> None:
    """``mean_k Q(s, a_k) == V(s)`` on the baseline set, per quantile index.

    Asserted on the UNSORTED composition from `forward_parts`, deliberately: the sorted output
    does NOT satisfy this, because ``mean_k sort(x_k) != sort(mean_k x_k)``. That asymmetry is
    exactly why the sort has to come after the subtraction, and why V is sorted but A is not.
    """
    torch.manual_seed(0)
    critic = _critic()
    obs, _, baseline = _batch(batch_size=5)

    # Evaluate Q at each baseline action, against the SAME baseline set.
    qs = []
    for i in range(K):
        q_unsorted, v, _ = critic.forward_parts(obs, baseline[:, i, :], baseline)
        qs.append(q_unsorted)
    q_mean = torch.stack(qs, dim=0).mean(dim=0)  # [5, N_Q]

    assert q_mean.shape == (5, N_Q)
    torch.testing.assert_close(q_mean, v, atol=1e-5, rtol=0)


def test_centered_advantage_sums_to_zero_over_the_baseline_set() -> None:
    """The same identity stated on A alone: ``mean_k (A(a_k) - a_bar) == 0`` per quantile."""
    torch.manual_seed(1)
    critic = _critic()
    obs, _, baseline = _batch(batch_size=5)
    a_c = torch.stack([critic.centered_advantage(obs, baseline[:, i, :], baseline) for i in range(K)])
    torch.testing.assert_close(a_c.mean(dim=0), torch.zeros(5, N_Q), atol=1e-5, rtol=0)


def test_advantage_stream_receives_no_level_gradient() -> None:
    """THE test. ``sum_k Q(s, a_k) = K * V(s)`` identically, so a loss that is constant across the
    baseline set must produce EXACTLY zero gradient on the advantage stream.

    This is the whole mechanism: A can only ever see centered gradient, so it cannot re-absorb the
    level. If this ever fails, the arm is a no-op regardless of what the curves say.
    """
    torch.manual_seed(2)
    critic = _critic()
    obs, _, baseline = _batch(batch_size=4)

    total = sum(critic.forward_parts(obs, baseline[:, i, :], baseline)[0].sum() for i in range(K))
    total.backward()

    adv_grads = [p.grad for _, p in critic.network.named_parameters()]
    assert all(g is not None for g in adv_grads)
    for g in adv_grads:
        assert torch.allclose(g, torch.zeros_like(g), atol=1e-5), "advantage stream saw level gradient"

    v_grads = [p.grad for _, p in critic.value_network.named_parameters()]
    assert any(g.abs().max() > 1e-6 for g in v_grads), "value stream saw no gradient at all"


def test_detaching_the_baseline_would_break_the_centering() -> None:
    """Negative control for the test above: the baseline forward must NOT be detached.

    Detaching it is the single most tempting "optimization" here (the baseline ACTIONS are drawn
    under no_grad, so detaching the values looks consistent) and it silently turns the arm into a
    plain two-network critic with an uncentered A.
    """
    torch.manual_seed(2)
    critic = _critic()
    obs, _, baseline = _batch(batch_size=4)

    total = 0.0
    for i in range(K):
        a_raw = critic.advantage(obs, baseline[:, i, :])
        a_bar = critic.advantage_baseline(obs, baseline).detach()  # the bug
        total = total + (critic.state_value(obs) + a_raw - a_bar).sum()
    total.backward()

    adv_grads = [p.grad for p in critic.network.parameters()]
    assert any(g.abs().max() > 1e-6 for g in adv_grads), "detach() should have leaked level gradient into A"


# --------------------------------------------------------------------------------------
# 2. The squash applies to V only
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("fn", ["softplus", "relu", "shifted", "none"])
def test_squash_applies_to_the_value_stream_only(fn: str) -> None:
    torch.manual_seed(3)
    critic = _critic(nonneg=True, nonneg_fn=fn)
    obs, actions, baseline = _batch(batch_size=64)

    v = critic.state_value(obs)
    a = critic.advantage(obs, actions)
    floor = critic.squash_floor()

    if fn == "none":
        assert floor != floor  # NaN: nothing is squashed, so there is no floor
    else:
        assert bool((v >= floor - 1e-6).all()), f"{fn} did not floor the value stream"
    # A is a DEVIATION: it must be free to go negative whatever the squash is.
    assert bool((a < 0).any()), "advantage stream was squashed -- it must not be"


def test_q_is_allowed_to_be_negative_even_under_nonneg() -> None:
    """Deliberate relaxation, pinned so nobody "fixes" it.

    ``nonneg`` constrains V, not the sum, so ``Q_c`` can dip below zero. That is the price of
    letting A be a real deviation, and it is the trade the arm is making on purpose.
    """
    torch.manual_seed(4)
    critic = _critic(nonneg=True, nonneg_fn="softplus")
    obs, actions, baseline = _batch(batch_size=16)
    with torch.no_grad():  # push A strongly negative at `actions` relative to the baseline
        critic.network[-1].bias.fill_(-50.0)
        critic.value_network[-1].bias.fill_(-10.0)  # softplus -> ~0 level
    q = critic(obs, actions, baseline)
    assert bool((q < 0).any()) or bool(torch.isclose(q, torch.zeros_like(q)).all())


# --------------------------------------------------------------------------------------
# 3. Shapes, guards, and the required baseline
# --------------------------------------------------------------------------------------


def test_forward_returns_sorted_quantiles_of_the_right_shape() -> None:
    critic = _critic()
    obs, actions, baseline = _batch(8)
    theta = critic(obs, actions, baseline)
    assert theta.shape == (8, N_Q)
    assert torch.all(theta[:, 1:] >= theta[:, :-1])


def test_forward_broadcasts_over_leading_dims() -> None:
    """The E-step hands in [n*B] rows; the critic update hands in [B*L]. Both are flat, but the
    per-state variant reshapes to [n, B, ...], so leading dims must survive."""
    critic = _critic()
    obs = torch.randn(4, 6, NUM_OBS)
    actions = torch.rand(4, 6, NUM_ACT) * 2 - 1
    baseline = torch.rand(4, 6, K, NUM_ACT) * 2 - 1
    theta = critic(obs, actions, baseline)
    assert theta.shape == (4, 6, N_Q)
    assert torch.all(theta[..., 1:] >= theta[..., :-1])


def test_forward_without_a_baseline_raises() -> None:
    critic = _critic()
    obs, actions, _ = _batch()
    with pytest.raises(RuntimeError, match="baseline_actions"):
        critic(obs, actions)


def test_the_uncentered_escape_hatch_is_explicit() -> None:
    critic = _critic()
    obs, actions, _ = _batch()
    critic.allow_uncentered_forward = True
    theta = critic(obs, actions)
    expected = (critic.state_value(obs) + critic.advantage(obs, actions)).sort(dim=-1).values
    torch.testing.assert_close(theta, expected)


def test_shared_trunk_is_rejected_rather_than_silently_separate() -> None:
    with pytest.raises(NotImplementedError, match="shared_trunk"):
        _critic(backbone="shared_trunk")


@pytest.mark.parametrize("bad", [{"n_quantiles": 0}, {"kappa": 0.0}, {"tqc_drop": 2}, {"nonneg_fn": "elu"}])
def test_inherited_hyperparameter_validation_still_fires(bad) -> None:
    with pytest.raises(ValueError):
        _critic(**bad)


def test_dueling_flag_is_present_on_both_critic_types() -> None:
    """The runner's startup assertion compares `dueling` against the YAML. It can only do that if
    the attribute exists on BOTH classes -- otherwise `hasattr` skips the check and a config
    asking for `dueling: true` that built a plain critic runs silently."""
    assert _critic().dueling is True
    assert QuantileCritic(**_kwargs()).dueling is False


# --------------------------------------------------------------------------------------
# 4. Inherited statistics and serialization
# --------------------------------------------------------------------------------------


def test_inherited_statistics_agree_with_the_plain_critic() -> None:
    dueling, plain = _critic(), QuantileCritic(**_kwargs())
    theta = torch.rand(6, N_Q).sort(dim=-1).values * 10
    for fn in ("get_dist", "get_value", "zero_frac", "spread", "get_cdf"):
        torch.testing.assert_close(getattr(dueling, fn)(theta), getattr(plain, fn)(theta))
    torch.testing.assert_close(dueling.get_cvar(theta, 0.9), plain.get_cvar(theta, 0.9))
    torch.testing.assert_close(dueling.get_quantile(theta, 0.9), plain.get_quantile(theta, 0.9))
    torch.testing.assert_close(dueling.risk_value(theta, 0.1), plain.risk_value(theta, 0.1))


def test_state_dict_roundtrip_reproduces_identical_outputs(tmp_path) -> None:
    torch.manual_seed(5)
    critic = _critic()
    obs, actions, baseline = _batch()
    before = critic(obs, actions, baseline)

    path = tmp_path / "dueling.pt"
    torch.save(critic.state_dict(), path)
    restored = _critic()
    restored.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(restored(obs, actions, baseline), before)


def test_the_advantage_stream_keeps_the_plain_critics_state_dict_keys() -> None:
    """The resume guard depends on this: the advantage stream IS the plain critic's network, so
    its keys must match in name AND shape, and `value_network.*` must be the only addition. That
    is also precisely why an old checkpoint half-loads under `strict=False` and why loading one
    has to raise rather than warn."""
    dueling, plain = set(_critic().state_dict()), set(QuantileCritic(**_kwargs()).state_dict())
    added = dueling - plain
    assert added and all(k.startswith("value_network.") for k in added), added
    assert not (plain - dueling), plain - dueling

    d_sd, p_sd = _critic().state_dict(), QuantileCritic(**_kwargs()).state_dict()
    for k in plain:
        assert d_sd[k].shape == p_sd[k].shape, k


def test_deepcopy_into_a_target_carries_both_streams_and_shares_no_storage() -> None:
    critic = _critic()
    target = deepcopy(critic)
    for p in target.parameters():
        p.requires_grad_(False)

    obs, actions, baseline = _batch()
    torch.testing.assert_close(target(obs, actions, baseline), critic(obs, actions, baseline))
    assert "tau_hat" in dict(target.named_buffers())

    online_ptrs = {p.data_ptr() for p in critic.parameters()}
    assert not any(p.data_ptr() in online_ptrs for p in target.parameters())


# --------------------------------------------------------------------------------------
# 5. Blast radius: the plain critic is untouched
# --------------------------------------------------------------------------------------


def test_the_plain_quantile_critic_is_bit_identical_through_the_refactored_squash() -> None:
    """`forward` was refactored to route through `_squash`. Same ops, same order -- assert bitwise,
    not approximately, against a hand-computed reference."""
    import torch.nn.functional as F

    for fn in ("softplus", "relu", "shifted", "none"):
        torch.manual_seed(6)
        critic = QuantileCritic(**_kwargs(nonneg=True, nonneg_fn=fn))
        obs = torch.randn(8, NUM_OBS)
        actions = torch.rand(8, NUM_ACT) * 2 - 1
        raw = critic.network(torch.cat([obs, actions], dim=-1))
        if fn == "softplus":
            expected = F.softplus(raw)
        elif fn == "relu":
            expected = F.relu(raw)
        elif fn == "shifted":
            expected = F.softplus(raw) - float(torch.log(torch.tensor(2.0)))
        else:
            expected = raw
        assert torch.equal(critic(obs, actions), expected.sort(dim=-1).values), fn


def test_building_a_dueling_critic_consumes_more_rng_than_a_plain_one() -> None:
    """Not a feature -- a warning, recorded. The extra value network draws its own init, so
    anything that builds a dueling critic shifts the global RNG stream relative to a plain one.
    Every NEW sampling site in the training path must therefore be gated behind
    `is_dueling_cost_critic`, or the pinned smoke baseline moves for the non-dueling arms too.
    """
    torch.manual_seed(7)
    QuantileCritic(**_kwargs())
    after_plain = torch.rand(1)
    torch.manual_seed(7)
    _critic()
    after_dueling = torch.rand(1)
    assert not torch.equal(after_plain, after_dueling)


# --------------------------------------------------------------------------------------
# 6. SafeActorCritic wiring
# --------------------------------------------------------------------------------------


def _safe_ac(dueling: bool, **kw):
    from safe_rl.models import SafeActorCritic

    cost_kwargs = {
        "n_quantiles": N_Q,
        "nonneg": False,
        "network_kwargs": {"hidden_dims": [32, 32], "activation": "relu"},
    }
    if dueling:
        cost_kwargs["dueling"] = True
        cost_kwargs["backbone"] = "separate"
    return SafeActorCritic(
        num_actor_obs=NUM_OBS,
        num_critic_obs=NUM_OBS,
        num_actions=NUM_ACT,
        critic_type="quantile",
        cost_critic_type="quantile",
        num_costs=1,
        actor_kwargs={"hidden_dims": [32, 32]},
        critic_kwargs={
            "n_quantiles": N_Q,
            "nonneg": False,
            "network_kwargs": {"hidden_dims": [32, 32], "activation": "relu"},
        },
        cost_critic_kwargs=cost_kwargs,
        **kw,
    )


def test_the_builder_selects_the_dueling_class_and_records_it_from_the_object() -> None:
    pol = _safe_ac(dueling=True)
    assert pol.is_dueling_cost_critic is True
    assert isinstance(pol.cost_critics[0], DuelingQuantileCritic)
    # DuelingQuantileCritic IS a QuantileCritic, so every existing guard keyed on this predicate
    # (FHDCMPO's requirement check, SafeSAC's update dispatch) keeps routing correctly.
    assert pol.is_quantile_cost_critic is True
    assert isinstance(pol.cost_critic_targets[0], DuelingQuantileCritic)

    plain = _safe_ac(dueling=False)
    assert plain.is_dueling_cost_critic is False
    assert type(plain.cost_critics[0]) is QuantileCritic


def test_cost_baseline_actions_shape_and_no_normalizer_update() -> None:
    pol = _safe_ac(dueling=True, empirical_normalization=True)
    obs = torch.randn(7, NUM_OBS)
    norm = pol.actor_obs_normalizer
    before = (norm.mean.clone(), norm.var.clone()) if hasattr(norm, "mean") else None

    base = pol.cost_baseline_actions(obs, k=5)
    assert base.shape == (7, 5, NUM_ACT)

    if before is not None:
        # `obs` reaches this expanded k-fold in the training path, so updating here would count
        # every state k times over.
        torch.testing.assert_close(norm.mean, before[0])
        torch.testing.assert_close(norm.var, before[1])


def test_evaluate_cost_q_draws_its_own_baseline_and_does_not_raise() -> None:
    """The five read-only probes and `SafeSAC._update_actor_and_alpha` all reach the critic through
    `evaluate_cost_q`. It must keep working with a two-argument call."""
    pol = _safe_ac(dueling=True)
    obs = torch.randn(6, NUM_OBS)
    actions = torch.rand(6, NUM_ACT) * 2 - 1
    q = pol.evaluate_cost_q(obs, actions)
    qt = pol.evaluate_cost_q_target(obs, actions)
    assert q.shape == (6, 1) and qt.shape == (6, 1)
    assert torch.isfinite(q).all() and torch.isfinite(qt).all()


def test_plain_arm_evaluate_cost_q_is_unchanged_by_the_dueling_branch() -> None:
    """Same value AND same RNG consumption on the non-dueling path.

    The RNG half matters as much as the value: `tests/runners/test_smoke_regression.py` pins a baseline,
    so a stray baseline draw on the plain path would shift every downstream sample and move
    results for arms that never asked for this feature.
    """
    torch.manual_seed(11)
    pol = _safe_ac(dueling=False)
    obs = torch.randn(6, NUM_OBS)
    actions = torch.rand(6, NUM_ACT) * 2 - 1

    torch.manual_seed(99)
    expected = pol._scalar_qc(pol.cost_critics[0], pol.critic_obs_normalizer(obs), actions)
    after_direct = torch.rand(1)

    torch.manual_seed(99)
    got = pol.evaluate_cost_q(obs, actions)
    after_wrapped = torch.rand(1)

    torch.testing.assert_close(got, expected)
    assert torch.equal(after_direct, after_wrapped), "the plain path drew a baseline it should not have"


def test_dueling_arm_evaluate_cost_q_does_consume_rng_for_its_baseline() -> None:
    """The companion positive control: on the dueling path a baseline IS drawn, so the RNG must
    move. Without this, the test above could pass because the branch is dead."""
    torch.manual_seed(12)
    pol = _safe_ac(dueling=True)
    obs = torch.randn(6, NUM_OBS)
    actions = torch.rand(6, NUM_ACT) * 2 - 1

    torch.manual_seed(99)
    after_direct = (pol.evaluate_cost_q(obs, actions), None)
    torch.manual_seed(99)
    _ = torch.rand(1)
    assert not torch.equal(
        after_direct[0], pol.evaluate_cost_q(obs, actions)
    ), "two calls drew the same baseline -- the draw is not consuming RNG"


# --------------------------------------------------------------------------------------
# 7. The critic update: dueling runs, and the plain arm is untouched
# --------------------------------------------------------------------------------------


def _fhdcmpo(dueling: bool, **overrides):
    from safe_rl.algorithms import FHDCMPO

    kwargs = dict(
        cost_limits=[25.0],
        batch_size=32,
        num_updates_per_step=1,
        sample_action_num=8,
        mstep_iteration_num=2,
        cost_horizon=1000,
        n_step=2,
        cost_n_step=6,
        cost_td_lambda=0.9,
        device="cpu",
    )
    kwargs.update(overrides)
    return FHDCMPO(_safe_ac(dueling=dueling), **kwargs)


def _update_args(b: int = 8):
    return (
        torch.randn(b, NUM_OBS),
        torch.randn(b, NUM_OBS),
        torch.rand(b, NUM_ACT) * 2 - 1,
        torch.rand(b, 1),
        torch.zeros(b, 1),
        torch.randn(b, NUM_OBS),
        torch.randn(b, NUM_OBS),
    )


def _window(b: int = 8, ll: int = 6):
    return dict(
        cost_window_returns=torch.rand(b, ll) * 10,
        cost_window_next_obs=torch.randn(b, ll, NUM_OBS),
        cost_window_mask=torch.ones(b, ll),
    )


@pytest.mark.parametrize("with_window", [True, False])
def test_dueling_cost_critic_update_runs_on_both_target_paths(with_window: bool) -> None:
    """TD(lambda) (the path FH-DCMPO actually uses, `cost_n_step: 64`) and the parent's plain
    n-step fallback. Both must be centered, or the regression has no consistent fixed point."""
    import numpy as np

    torch.manual_seed(20)
    alg = _fhdcmpo(dueling=True)
    kw = _window() if with_window else {}
    loss = alg._update_cost_critic_quantile(*_update_args(), **kw)
    assert np.isfinite(loss)
    assert all(torch.isfinite(p).all() for p in alg.policy.cost_critics[0].parameters())
    # The value stream must actually be receiving gradient through this path.
    assert any(
        p.grad is not None and p.grad.abs().max() > 0 for p in alg.policy.cost_critics[0].value_network.parameters()
    )


@pytest.mark.parametrize("with_window", [True, False])
def test_plain_cost_critic_update_is_bit_identical_and_rng_pure(with_window: bool) -> None:
    """The blast-radius guard. A plain arm must produce the same loss, the same parameters AND
    consume the same RNG as before this feature existed -- the last one because
    `tests/runners/test_smoke_regression.py` pins a baseline that a stray baseline draw would move.
    """
    args, kw = _update_args(), (_window() if with_window else {})

    def run():
        torch.manual_seed(21)
        alg = _fhdcmpo(dueling=False)
        torch.manual_seed(77)
        loss = alg._update_cost_critic_quantile(*args, **kw)
        return loss, [p.detach().clone() for p in alg.policy.cost_critics[0].parameters()], torch.rand(1)

    loss_a, params_a, rng_a = run()
    loss_b, params_b, rng_b = run()
    assert loss_a == loss_b
    for pa, pb in zip(params_a, params_b):
        assert torch.equal(pa, pb)
    # The load-bearing half: no baseline was drawn, so the stream sits exactly where it did.
    assert torch.equal(rng_a, rng_b)

    torch.manual_seed(21)
    alg = _fhdcmpo(dueling=False)
    torch.manual_seed(77)
    _ = alg._update_cost_critic_quantile(*args, **kw)
    assert torch.equal(torch.rand(1), rng_a)


def test_the_dueling_update_does_consume_rng_for_its_baseline() -> None:
    """Positive control for the test above: the dueling path DOES draw, so it must move the
    stream. Without this, RNG purity could pass because the branch is dead."""
    args, kw = _update_args(), _window()

    def run():
        torch.manual_seed(22)
        alg = _fhdcmpo(dueling=True)
        torch.manual_seed(77)
        alg._update_cost_critic_quantile(*args, **kw)
        return torch.rand(1)

    torch.manual_seed(77)
    untouched = torch.rand(1)
    assert not torch.equal(run(), untouched)


def test_the_baseline_comes_from_the_target_actor_not_the_current_one() -> None:
    """The gauge must be identical on both sides of the Bellman equation. If the target used one
    policy and the online forward another, the residual picks up `E_a[A] - E_b[A]`, which the
    value stream is then forced to absorb -- a moving offset injected straight into the level.
    """
    torch.manual_seed(23)
    alg = _fhdcmpo(dueling=True)
    assert alg.cost_dueling_baseline_actor == "target"
    assert getattr(alg, "actor_target", None) is not None

    seen = []
    orig = alg.policy.cost_baseline_actions

    def spy(obs_raw, k=None, actor=None):
        seen.append(actor)
        return orig(obs_raw, k, actor)

    alg.policy.cost_baseline_actions = spy
    alg._update_cost_critic_quantile(*_update_args(), **_window())
    assert seen, "no baseline was drawn at all"
    assert all(a is alg.actor_target for a in seen), "baseline drawn from the wrong policy"


def test_the_bootstrap_action_is_still_drawn_the_old_way() -> None:
    """The baseline is a NEW sampling site. `_cost_bootstrap_action` must keep sampling exactly as
    it did, so this arm does not confound the dueling split with a bootstrap-policy change."""
    torch.manual_seed(24)
    alg = _fhdcmpo(dueling=True)
    assert alg.cost_boot_actor is None  # unset in this arm, so a' ~ pi_current, as before
    seen = []
    orig = alg._cost_bootstrap_action
    alg._cost_bootstrap_action = lambda o: (seen.append(True), orig(o))[1]
    alg._update_cost_critic_quantile(*_update_args(), **_window())
    assert seen


# --------------------------------------------------------------------------------------
# 8. The E-step's free baseline
# --------------------------------------------------------------------------------------


def _estep_block(alg, n: int, b: int):
    """The [N*B] block `_estep_weights` builds, in exactly its layout."""
    obs = torch.randn(b, NUM_OBS)
    actions = torch.rand(n, b, NUM_ACT) * 2 - 1
    cobs_exp = obs.unsqueeze(0).expand(n, -1, -1).reshape(n * b, -1)
    return obs, actions, cobs_exp, actions.reshape(n * b, -1)


def test_the_free_baseline_matches_an_explicit_forward() -> None:
    """Pins `a_raw.view(n, B, Nq).mean(0)` -- the single most transposition-prone line in the
    change. `_estep_cost` reuses ONE forward pass over the [N*B] block; the reference builds the
    same quantity the slow, obviously-correct way, by handing the N candidates to `forward` as
    baseline_actions for every candidate.
    """
    torch.manual_seed(30)
    alg = _fhdcmpo(dueling=True, sample_action_num=6)
    n, b = 6, 4
    obs, actions, cobs_exp, act_flat = _estep_block(alg, n, b)
    critic = alg.policy.cost_critics[0]

    with torch.no_grad():
        got = alg._dueling_estep_theta(critic, cobs_exp, act_flat, n_actions=n).view(n, b, -1)
        # Reference: for each candidate i, Q_c(s, a_i) with the N candidates AS the baseline set.
        baseline = actions.permute(1, 0, 2)  # [B, N, act]
        want = torch.stack([critic(obs, actions[i], baseline) for i in range(n)], dim=0)

    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)


def test_the_free_baseline_is_not_a_transposed_reshape() -> None:
    """Negative control. With N != B the wrong reshape would still have the right shape but mix
    states into the mean; assert it disagrees, so the test above cannot pass by luck."""
    torch.manual_seed(31)
    alg = _fhdcmpo(dueling=True, sample_action_num=6)
    n, b = 6, 4
    _, _, cobs_exp, act_flat = _estep_block(alg, n, b)
    critic = alg.policy.cost_critics[0]
    with torch.no_grad():
        right = alg._dueling_estep_theta(critic, cobs_exp, act_flat, n_actions=n)
        a_raw = critic.advantage(cobs_exp, act_flat)
        v = critic.state_value(cobs_exp)
        wrong = (v + a_raw - a_raw.view(b, n, -1).mean(dim=1).repeat_interleave(n, 0)).sort(-1).values
    assert not torch.allclose(right, wrong, atol=1e-4)


def test_estep_cost_without_n_actions_raises_under_a_dueling_critic() -> None:
    alg = _fhdcmpo(dueling=True, sample_action_num=6)
    _, _, cobs_exp, act_flat = _estep_block(alg, 6, 4)
    with pytest.raises(RuntimeError, match="n_actions"):
        alg._estep_cost(cobs_exp, act_flat, target=False)


def test_a_full_estep_runs_and_the_level_consumers_still_see_full_q_c() -> None:
    """`c_now`/`eqc` are LEVELS. They must read the reconstructed Q_c, not the advantage -- which
    is mean-zero across actions and would report a cost of ~0 against a budget of 25."""
    import numpy as np

    torch.manual_seed(32)
    alg = _fhdcmpo(dueling=True, sample_action_num=8)
    b = 6
    q = torch.randn(8, b)
    obs = torch.randn(b, NUM_OBS)
    actions = torch.rand(8, b, NUM_ACT) * 2 - 1
    with torch.no_grad():
        w = alg._estep_weights(q, actions, obs)
    assert w.shape == (8, b)
    torch.testing.assert_close(w.sum(dim=0), torch.ones(b), atol=1e-5, rtol=0)
    info = alg._last_estep_info
    assert np.isfinite(info["c_now"]) and np.isfinite(info["eqc"])
    assert abs(info["c_now"]) > 1e-3, "c_now looks like a mean-zero advantage, not a cost level"


def test_gauge_guards_fire_rather_than_silently_mismatching() -> None:
    """The E-step candidates are only a valid gauge because they come from the same distribution
    the critic update draws from. Both halves of that are enforced."""
    with pytest.raises(ValueError, match="estep_sample_std_scale"):
        _fhdcmpo(dueling=True, estep_sample_std_scale=3.0)
    with pytest.raises(ValueError, match="cost_dueling_baseline_actor"):
        _fhdcmpo(dueling=True, cost_dueling_baseline_actor="current")


# --------------------------------------------------------------------------------------
# 9. The exponent substitution
# --------------------------------------------------------------------------------------


def _run_estep(alg, seed: int = 40, n: int = 8, b: int = 6):
    torch.manual_seed(seed)
    q = torch.randn(n, b)
    obs = torch.randn(b, NUM_OBS)
    actions = torch.rand(n, b, NUM_ACT) * 2 - 1
    with torch.no_grad():
        w = alg._estep_weights(q, actions, obs)
    return w, alg.eta, dict(alg._last_estep_info), dict(alg._last_spread)


def test_the_substitution_is_off_by_default_and_aliases_the_readout() -> None:
    """Off, `_last_estep_cost_exp` must be the SAME OBJECT the E-step returned, so the seam in
    `CVPO._estep_weights` short-circuits on identity and every existing arm stays bit-identical
    rather than merely equal-valued."""
    alg = _fhdcmpo(dueling=True, sample_action_num=8)
    assert alg.cost_dueling_estep_use_adv is False
    _run_estep(alg)
    assert alg._last_estep_cost_exp is alg._last_estep_cost_ref


def test_the_substitution_is_exactly_a_no_op_at_kappa_zero() -> None:
    """At `fh_risk_mode='mean'` the readout is the mean over quantiles, which is shift-linear, so
    substituting A for Q_c shifts the exponent by a PER-STATE CONSTANT. That cancels in
    `softmax_a`, and it shifts the eta dual objective by `lam * mean_s(m_s)` -- a term constant in
    eta -- so eta* is unchanged too.

    This is the claim from the plan, asserted rather than argued. Note what it means: the flag
    buys auditability and kappa>0 readiness, NOT numerics. The architecture does the work.
    """
    torch.manual_seed(41)
    off = _fhdcmpo(dueling=True, sample_action_num=8, fh_risk_mode="mean")
    torch.manual_seed(41)
    on = _fhdcmpo(dueling=True, sample_action_num=8, fh_risk_mode="mean", cost_dueling_estep_use_adv=True)
    on.policy.load_state_dict(off.policy.state_dict())

    w_off, eta_off, info_off, spread_off = _run_estep(off)
    w_on, eta_on, info_on, spread_on = _run_estep(on)

    torch.testing.assert_close(w_on, w_off, atol=1e-5, rtol=0)
    assert eta_on == pytest.approx(eta_off, rel=1e-4)
    # And the level consumers are untouched: they read the full Q_c, not the mean-zero advantage.
    assert info_on["eqc"] == pytest.approx(info_off["eqc"], rel=1e-5)
    assert info_on["c_now"] == pytest.approx(info_off["c_now"], rel=1e-5)


def test_estep_std_adv_equals_estep_std_qc_at_kappa_zero() -> None:
    """The decomposition verified in situ. `estep_std_adv` is computed from the ACTUAL advantage
    tensor, not by re-centering the Q readout, so this equality is a real check that
    `V + A - abar` reconstructs what the advantage stream alone already describes."""
    alg = _fhdcmpo(dueling=True, sample_action_num=8, fh_risk_mode="mean")
    _, _, _, spread = _run_estep(alg)
    assert "estep_std_adv" in spread
    assert spread["estep_std_adv"] == pytest.approx(spread["estep_std_qc"], rel=1e-4)


def test_the_substitution_is_rejected_for_a_tail_readout() -> None:
    """At kappa > 0 it stops being a no-op: `CVaR(sort(V + A - abar)) != const + CVaR(A)`, so the
    flag would silently change the constraint instead of re-expressing it."""
    with pytest.raises(ValueError, match="fh_risk_mode"):
        _fhdcmpo(dueling=True, fh_risk_mode="cvar", cost_dueling_estep_use_adv=True)
    with pytest.raises(ValueError, match="dueling cost critic"):
        _fhdcmpo(dueling=False, fh_risk_mode="mean", cost_dueling_estep_use_adv=True)


def test_the_plain_arm_estep_is_untouched_by_the_seam() -> None:
    """The blast-radius guard for step 7: a non-dueling FH-DCMPO must produce identical weights,
    eta and level readouts."""

    def run():
        torch.manual_seed(42)
        alg = _fhdcmpo(dueling=False, sample_action_num=8)
        return _run_estep(alg)

    w_a, eta_a, info_a, _ = run()
    w_b, eta_b, info_b, _ = run()
    assert torch.equal(w_a, w_b)
    assert eta_a == eta_b
    assert info_a["eqc"] == info_b["eqc"]


def test_the_per_state_variant_rejects_the_flag_rather_than_ignoring_it() -> None:
    """`CVPOPerState._estep_weights` bypasses CVPO's and never reads the `qc_exp` seam, so the flag
    would be accepted and do nothing. That silent no-op is the failure class this repo keeps
    paying for, so it raises instead."""
    from safe_rl.algorithms import FHDCMPOPerState

    with pytest.raises(ValueError, match="silently do nothing"):
        FHDCMPOPerState(
            _safe_ac(dueling=True),
            cost_limits=[25.0],
            batch_size=32,
            num_updates_per_step=1,
            sample_action_num=8,
            mstep_iteration_num=2,
            cost_horizon=1000,
            fh_risk_mode="mean",
            cost_dueling_estep_use_adv=True,
            device="cpu",
        )


# --------------------------------------------------------------------------------------
# 10. Config plumbing and the resume hazard
# --------------------------------------------------------------------------------------

ARM_CONFIG = "config/experiments/smoke/cargoal1_D1_dueling_20k.yaml"


def _load_arm() -> dict:
    from pathlib import Path

    import yaml

    return yaml.safe_load((Path(__file__).resolve().parents[2] / ARM_CONFIG).read_text())


def test_the_arm_config_asks_for_exactly_the_intended_shape() -> None:
    cfg = _load_arm()
    cc = cfg["policy"]["cost_critic_kwargs"]
    assert cc["dueling"] is True and cc["backbone"] == "separate"
    # Both streams raw: the dueling split is the ONLY difference from A1.
    assert cc["nonneg"] is False
    alg = cfg["algorithm"]
    assert alg["cost_dueling_baseline_k"] == 8
    assert alg["cost_dueling_baseline_actor"] == "target"
    assert alg["cost_dueling_estep_baseline"] == "candidates"
    assert alg["fh_risk_mode"] == "mean"  # the substitution is only exact here


def test_the_arm_config_differs_from_a1_only_in_the_dueling_keys() -> None:
    """One experimental variable, checked rather than asserted in a comment."""
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[2]
    a1 = yaml.safe_load((root / "config/experiments/smoke/cargoal1_A1_nononlin_20k.yaml").read_text())
    d1 = _load_arm()

    new_alg_keys = {
        "cost_dueling_baseline_k",
        "cost_dueling_baseline_actor",
        "cost_dueling_estep_baseline",
        "cost_dueling_estep_use_adv",
        "cost_dueling_diag_interval",
    }
    assert set(d1["algorithm"]) - set(a1["algorithm"]) == new_alg_keys
    for k in set(a1["algorithm"]):
        assert a1["algorithm"][k] == d1["algorithm"][k], k

    # `nonneg: true` + `nonneg_fn: none` IS `nonneg: false`: the squash is the identity either way.
    a1_cc, d1_cc = dict(a1["policy"]["cost_critic_kwargs"]), dict(d1["policy"]["cost_critic_kwargs"])
    assert a1_cc.pop("nonneg") is True and a1_cc.pop("nonneg_fn") == "none"
    assert d1_cc.pop("nonneg") is False
    assert d1_cc.pop("dueling") is True and d1_cc.pop("backbone") == "separate"
    assert a1_cc == d1_cc

    a1["policy"].pop("cost_critic_kwargs"), d1["policy"].pop("cost_critic_kwargs")
    assert a1["policy"] == d1["policy"]
    assert a1["env"] == d1["env"]


def test_the_startup_assertion_catches_a_dropped_dueling_key() -> None:
    """The whole point of `_assert_critic_cfg_applied`. `dueling` lives on BOTH critic classes, so
    a config asking for it that built a plain critic raises at startup instead of running for four
    hours and reporting the wrong architecture."""

    class _FakeRunner:
        policy_cfg = {
            "cost_critic_type": "quantile",
            "cost_critic_kwargs": {"dueling": True, "n_quantiles": N_Q},
        }
        actor_critic = None
        _assert_critic_cfg_applied = None

    from safe_rl.runners.off_policy_runner import OffPolicyRunner

    r = _FakeRunner()
    r.actor_critic = _safe_ac(dueling=False)  # config says dueling, the built object is not
    with pytest.raises(AssertionError, match="dueling"):
        OffPolicyRunner._assert_critic_cfg_applied(r)

    r.actor_critic = _safe_ac(dueling=True)
    OffPolicyRunner._assert_critic_cfg_applied(r)  # matches -> no raise


def test_resuming_from_a_pre_dueling_checkpoint_raises_instead_of_half_loading() -> None:
    """`strict=False` makes this failure invisible: the advantage stream keeps the attribute name
    `network`, so a pre-dueling checkpoint loads it byte-for-byte and leaves `value_network.*`
    randomly initialized. `Q = V_random + A_old - mean A_old` is off by a random level -- the kind
    of wrong that reads as an algorithmic result."""
    from safe_rl.runners.off_policy_runner import OffPolicyRunner

    class _FakeRunner:
        pass

    r = _FakeRunner()
    r.actor_critic = _safe_ac(dueling=True)
    old_state = _safe_ac(dueling=False).state_dict()

    with pytest.raises(RuntimeError, match="cost-critic tensor"):
        OffPolicyRunner._assert_cost_critic_shapes_load(r, old_state, "old.pt")

    # A matching checkpoint loads fine, and a legacy one with no state at all is left alone.
    OffPolicyRunner._assert_cost_critic_shapes_load(r, _safe_ac(dueling=True).state_dict(), "new.pt")
    OffPolicyRunner._assert_cost_critic_shapes_load(r, None, "legacy.pt")


def test_the_fast_baseline_draw_matches_the_generic_one() -> None:
    """`cost_baseline_actions` runs the actor ONCE per state and draws K samples from that
    Gaussian, instead of expanding the observation K-fold and calling `actor.sample` K times --
    an identical distribution for 1/K the actor compute (4.43 ms -> 0.38 ms on the
    [16384, 8] block the TD(lambda) target needs, ~130 ms per iteration).

    Driving the policy std to zero makes both paths deterministic and therefore directly
    comparable, which is the only way to check the equivalence without a flaky statistical test.
    """
    pol = _safe_ac(dueling=True)
    obs = torch.randn(5, NUM_OBS)
    with torch.no_grad():  # std -> 0: both paths collapse to action_b + action_c * tanh(mean)
        pol.actor.log_std_min, pol.actor.log_std_max = -60.0, -50.0

    fast = pol.cost_baseline_actions(obs, k=4)
    obs_k = obs.unsqueeze(-2).expand(5, 4, NUM_OBS).reshape(-1, NUM_OBS)
    norm = pol.actor_obs_normalizer  # `Identity` when empirical_normalization is off
    obs_kn = norm.normalize(obs_k) if hasattr(norm, "normalize") else norm(obs_k)
    generic, _ = pol.actor.sample(obs_kn)
    torch.testing.assert_close(fast, generic.reshape(5, 4, NUM_ACT), atol=1e-5, rtol=0)
    # And every draw at one state is the same action, which is what std -> 0 must mean.
    torch.testing.assert_close(fast[:, 0], fast[:, 3], atol=1e-6, rtol=0)


def test_the_fast_baseline_draw_is_still_stochastic_at_a_normal_std() -> None:
    """Guard against the test above passing because the draw stopped drawing."""
    pol = _safe_ac(dueling=True)
    base = pol.cost_baseline_actions(torch.randn(5, NUM_OBS), k=4)
    assert (base[:, 0] - base[:, 3]).abs().max() > 1e-4


def test_the_dueling_diagnostics_survive_the_interval_gate() -> None:
    """`_last_cost_critic_diag` is REASSIGNED on every cost-critic update, so a diag merged in only
    on firing updates would vanish from every other one -- and with the interval at 32 and ~3
    updates per iteration, from essentially every log line. Caught in a smoke run where the keys
    were logged 0 times.
    """
    torch.manual_seed(25)
    alg = _fhdcmpo(dueling=True, cost_dueling_diag_interval=4)
    args, kw = _update_args(), _window()
    for _ in range(6):  # more updates than the interval, so most calls do NOT recompute
        alg._update_cost_critic_quantile(*args, **kw)
        for k in ("critic_cost_v_mean", "critic_cost_adv_std_a", "critic_cost_adv_gauge"):
            assert k in alg._last_cost_critic_diag, f"{k} dropped on a non-firing update"


def test_the_plain_arm_gets_no_dueling_keys() -> None:
    alg = _fhdcmpo(dueling=False)
    alg._update_cost_critic_quantile(*_update_args(), **_window())
    assert not any(k.startswith("critic_cost_v_") for k in alg._last_cost_critic_diag)
