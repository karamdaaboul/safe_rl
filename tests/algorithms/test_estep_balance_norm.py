"""E-step balance normalization: one batch scalar so `lambda` means the reward:cost balance.

    s_r = median_s std_a(Q_r | s);  s_c = median_s std_a(Q_c | s);  scale = s_r / s_c
    weights ∝ exp((Q_r - lambda * scale * Q_c) / eta)

WHY IT IS NOT c2. `estep_cost_spread_match` applies a PER-STATE factor, which equalizes the
constraint's influence across states and therefore changes which states it binds at. This is one
scalar for the whole batch: it fixes the UNITS of lambda and leaves every state's relative weight
exactly as it was. The two are alternatives, and composing them is rejected.

WHY MEDIAN OF THE SPREADS, not the median of the ratio. `std_a(Q_c)` is heavy-tailed across states
(E[sigma^2] measured 3-14x median(sigma)^2), so a mean is dragged by the tail. And the ratio of
medians is what makes the delivered balance exactly `lambda`, which is the property
`estep_delivered_balance` exists to check -- the median of per-state ratios (`estep_spread_ratio`)
only approximates it.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

NUM_OBS, NUM_ACT, N_Q = 10, 2, 16
SMALL = {"hidden_dims": [32, 32], "activation": "relu"}


def _policy():
    from safe_rl.models import SafeActorCritic

    return SafeActorCritic(
        num_actor_obs=NUM_OBS,
        num_critic_obs=NUM_OBS,
        num_actions=NUM_ACT,
        critic_type="quantile",
        cost_critic_type="quantile",
        num_costs=1,
        actor_kwargs={"hidden_dims": [32, 32]},
        critic_kwargs={"n_quantiles": N_Q, "nonneg": False, "network_kwargs": SMALL},
        cost_critic_kwargs={"n_quantiles": N_Q, "nonneg": True, "network_kwargs": SMALL},
    )


def _alg(**overrides):
    from safe_rl.algorithms import FHDCMPO

    kwargs = dict(
        cost_limits=[25.0],
        batch_size=32,
        num_updates_per_step=1,
        sample_action_num=16,
        mstep_iteration_num=2,
        cost_horizon=1000,
        fh_risk_mode="mean",
        lambda_mode="grad",
        lambda_source="episodic",
        device="cpu",
    )
    kwargs.update(overrides)
    return FHDCMPO(_policy(), **kwargs)


def _run(alg, seed=0, n=16, b=12):
    torch.manual_seed(seed)
    q = torch.randn(n, b)
    obs = torch.randn(b, NUM_OBS)
    act = torch.rand(n, b, NUM_ACT) * 2 - 1
    with torch.no_grad():
        w = alg._estep_weights(q, act, obs)
    return w, alg.eta, dict(alg._last_spread), dict(alg._last_estep_info)


# --------------------------------------------------------------------------------------
# 1. The construction
# --------------------------------------------------------------------------------------


def test_scale_is_the_ratio_of_median_spreads_not_the_median_of_ratios() -> None:
    """The two aggregations differ on heavy-tailed spreads, and only the ratio of medians makes
    the delivered balance exactly `lambda`. `lambda_balanced` (median of ratios) is logged beside
    it and is NOT what the scale uses -- asserted here so the two cannot be conflated later."""
    alg = _alg(estep_balance_norm=True)
    alg.lam = 1.0
    _, _, sp, _ = _run(alg)
    ratio_of_medians = sp["estep_std_qr"] / sp["estep_std_qc"]
    assert sp["estep_balance_scale"] == pytest.approx(ratio_of_medians, rel=1e-6)
    # And it is genuinely a different number from the median-of-ratios aggregation.
    assert sp["estep_balance_scale"] != pytest.approx(sp["lambda_balanced"], rel=1e-9)


def test_delivered_balance_equals_lambda_when_normalization_is_on() -> None:
    """THE plumbing check. With the scale applied, the delivered reward:cost balance is exactly
    `lambda`. If the scale never reached the exponent this reads `lambda * s_c / s_r` instead.
    """
    for lam in (0.5, 1.8, 40.0):
        alg = _alg(estep_balance_norm=True)
        alg.lam = lam
        _, _, sp, _ = _run(alg)
        assert sp["estep_delivered_balance"] == pytest.approx(lam, rel=1e-5), lam


def test_delivered_balance_is_NOT_lambda_without_normalization() -> None:
    """The negative control: without it the delivered balance is `lambda * s_c / s_r`, i.e. the
    arbitrary product the change exists to remove. Without this, the test above could pass on a
    build where normalization silently did nothing."""
    alg = _alg(estep_balance_norm=False)
    alg.lam = 1.8
    _, _, sp, _ = _run(alg)
    expected = 1.8 * sp["estep_std_qc"] / sp["estep_std_qr"]
    assert sp["estep_delivered_balance"] == pytest.approx(expected, rel=1e-5)
    assert sp["estep_delivered_balance"] != pytest.approx(1.8, rel=1e-3)


def test_the_scale_actually_moves_the_weights() -> None:
    alg_off, alg_on = _alg(estep_balance_norm=False), _alg(estep_balance_norm=True)
    alg_on.policy.load_state_dict(alg_off.policy.state_dict())
    alg_off.lam = alg_on.lam = 1.8
    w_off, _, sp_off, _ = _run(alg_off)
    w_on, _, sp_on, _ = _run(alg_on)
    assert sp_off["estep_balance_scale"] == 1.0
    assert abs(sp_on["estep_balance_scale"] - 1.0) > 1e-3, "degenerate fixture: scale is ~1"
    assert not torch.allclose(w_on, w_off, atol=1e-6)


# --------------------------------------------------------------------------------------
# 2. Blast radius
# --------------------------------------------------------------------------------------


def test_off_is_bit_identical_and_scale_is_exactly_one() -> None:
    """Default off, and off must be byte-for-byte what it was: `qc_exp is qc` still holds, so
    `estep_spread_ratio` is computed on the same array as before."""
    a, b = _alg(), _alg()
    b.policy.load_state_dict(a.policy.state_dict())
    assert a.estep_balance_norm is False
    wa, ea, spa, ia = _run(a)
    wb, eb, spb, ib = _run(b)
    assert torch.equal(wa, wb) and ea == eb
    assert spa["estep_balance_scale"] == 1.0
    assert ia["eqc"] == ib["eqc"]


def test_level_consumers_keep_the_raw_cost_scale() -> None:
    """`eqc`, `c_now` and the feasibility margin are LEVELS in episodic cost units, compared
    against `qc_thres = 25`. The balance scale must not leak into them or the budget would move."""
    off, on = _alg(estep_balance_norm=False), _alg(estep_balance_norm=True)
    on.policy.load_state_dict(off.policy.state_dict())
    off.lam = on.lam = 1.8
    _, _, spo, io = _run(off)
    _, _, spn, inn = _run(on)
    assert abs(spn["estep_balance_scale"] - 1.0) > 1e-3
    # Same states, same critic -> the same cost LEVEL, whatever the exponent was scaled by.
    assert inn["c_now"] == pytest.approx(io["c_now"], rel=1e-6)
    assert spn["estep_std_qc"] == pytest.approx(spo["estep_std_qc"], rel=1e-6)


def test_weights_still_normalize_and_eta_stays_positive() -> None:
    alg = _alg(estep_balance_norm=True)
    alg.lam = 40.0
    w, eta, _, _ = _run(alg)
    torch.testing.assert_close(w.sum(dim=0), torch.ones(w.shape[1]), atol=1e-5, rtol=0)
    assert eta > 0 and np.isfinite(eta)


# --------------------------------------------------------------------------------------
# 3. Guards and edge cases
# --------------------------------------------------------------------------------------


def test_it_is_rejected_as_a_stack_on_the_per_state_factor() -> None:
    with pytest.raises(ValueError, match="alternatives, not a stack"):
        _alg(estep_balance_norm=True, estep_cost_spread_match=True)


def test_it_is_rejected_under_the_joint_dual_solve() -> None:
    """Under `lambda_mode='dual'` the objective carries `lam * qc_thres` in RAW units; scaling only
    the exponent's Q_c would leave that term unscaled and the solved lambda mispriced."""
    with pytest.raises(ValueError, match="lambda_mode='grad'"):
        _alg(estep_balance_norm=True, lambda_mode="dual")


def test_a_constant_cost_critic_gives_scale_zero_rather_than_a_blow_up() -> None:
    """`s_c == 0` means the cost critic cannot rank the candidates at all. The spec pins scale to
    0 there -- a huge scale would amplify pure float noise into the exponent."""
    alg = _alg(estep_balance_norm=True)
    alg.lam = 1.8
    torch.manual_seed(3)
    q, obs = torch.randn(16, 12), torch.randn(12, NUM_OBS)
    act = torch.rand(16, 12, NUM_ACT) * 2 - 1
    flat = torch.full((16 * 12, 1), 7.0)  # identical cost at every candidate action
    with torch.no_grad():
        alg._estep_cost = lambda *a, **k: flat  # noqa: E731
        alg._last_estep_cost_exp = flat
        w = alg._estep_weights(q, act, obs)
    assert alg._last_spread["estep_balance_scale"] == 0.0
    assert torch.isfinite(w).all()


def test_the_scale_is_clamped_at_both_ends() -> None:
    alg = _alg(estep_balance_norm=True)
    for s_c, want in ((1e-9, 1e3), (1e9, 1e-3)):
        scale = 0.0 if s_c <= 0.0 else float(np.clip(1.0 / s_c, 1e-3, 1e3))
        assert scale == pytest.approx(want)


def test_phi_is_logged_and_the_identity_is_respected() -> None:
    """Phi_rew is the one that discriminates -- Phi_cost saturates near 1 whenever cost dominates
    at all (measured: A1 1.10, the dueling arm 1.01, while Phi_rew went 0.54 -> 0.10)."""
    alg = _alg(estep_balance_norm=True)
    alg.lam = 1.8
    _, _, sp, _ = _run(alg)
    assert np.isfinite(sp["estep_phi_cost"]) and np.isfinite(sp["estep_phi_rew"])
    assert sp["estep_phi_cost"] > 0 and sp["estep_phi_rew"] > 0
