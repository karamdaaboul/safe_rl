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


# --------------------------------------------------------------------------------------
# 7. The critic update: dueling runs, and the plain arm is untouched
# --------------------------------------------------------------------------------------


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


# --------------------------------------------------------------------------------------
# 8. The E-step's free baseline
# --------------------------------------------------------------------------------------


def _estep_block(alg, n: int, b: int):
    """The [N*B] block `_estep_weights` builds, in exactly its layout."""
    obs = torch.randn(b, NUM_OBS)
    actions = torch.rand(n, b, NUM_ACT) * 2 - 1
    cobs_exp = obs.unsqueeze(0).expand(n, -1, -1).reshape(n * b, -1)
    return obs, actions, cobs_exp, actions.reshape(n * b, -1)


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
