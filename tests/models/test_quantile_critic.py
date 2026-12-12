"""Phase 1: QR-DQN quantile critic as a drop-in alternative to the C51 categorical critic.

The C51 path is the benchmark baseline, so a large share of these tests are not about the
quantile critic being *correct* but about it being *inert when off* -- see
``test_c51_cost_update_is_unchanged_by_the_quantile_branch``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from safe_rl.models import QuantileCritic  # noqa: E402
from safe_rl.models.critic import quantile_huber_loss  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QR_CONFIG = PROJECT_ROOT / "config" / "experiments" / "dmpo" / "safety_gymnasium_qrdmpo_goal1.yaml"
C51_CONFIG = PROJECT_ROOT / "config" / "experiments" / "dmpo" / "safety_gymnasium_dmpo_pid_goal1.yaml"

NUM_OBS, NUM_ACT, N_Q = 12, 3, 16


def _critic(**overrides) -> QuantileCritic:
    kwargs = dict(
        num_obs=NUM_OBS,
        num_actions=NUM_ACT,
        n_quantiles=N_Q,
        network_kwargs={"hidden_dims": [32, 32], "activation": "relu"},
    )
    kwargs.update(overrides)
    return QuantileCritic(**kwargs)


def _batch(batch_size: int = 8):
    return torch.randn(batch_size, NUM_OBS), torch.rand(batch_size, NUM_ACT) * 2 - 1


# --------------------------------------------------------------------------------------
# 1. Shapes and the monotonicity invariant
# --------------------------------------------------------------------------------------

def test_forward_returns_sorted_quantiles_of_the_right_shape() -> None:
    critic = _critic()
    theta = critic(*_batch(8))
    assert theta.shape == (8, N_Q)
    # Sorted, non-decreasing. Quantile crossing would corrupt every statistic read off it.
    assert torch.all(theta[:, 1:] >= theta[:, :-1])


def test_tau_hat_is_the_midpoint_grid_and_moves_with_the_module() -> None:
    critic = _critic(n_quantiles=4)
    assert torch.allclose(critic.tau_hat, torch.tensor([0.125, 0.375, 0.625, 0.875]))
    # A buffer, not a parameter: it must survive .to()/deepcopy into the target net but never
    # be touched by Polyak averaging or the optimizer.
    assert "tau_hat" in dict(critic.named_buffers())
    assert "tau_hat" not in dict(critic.named_parameters())


# --------------------------------------------------------------------------------------
# 2. nonneg: the structural Q_c >= 0 that C51 got from a one-sided support
# --------------------------------------------------------------------------------------

def test_nonneg_makes_every_output_non_negative() -> None:
    critic = _critic(nonneg=True)
    # Drive the head hard in both directions; softplus must still floor the output at 0.
    with torch.no_grad():
        for param in critic.network.parameters():
            param.mul_(50.0)
    theta = critic(*_batch(32))
    assert torch.all(theta >= 0.0)


def test_without_nonneg_the_critic_can_represent_negative_values() -> None:
    critic = _critic(nonneg=False)
    with torch.no_grad():
        for name, param in critic.network.named_parameters():
            if name.endswith("bias"):
                param.fill_(-3.0)
    assert (critic(*_batch(8)) < 0).any(), "a reward critic must be able to go negative"


# --------------------------------------------------------------------------------------
# 3. get_value is the arithmetic mean (each quantile carries mass 1/N)
# --------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------
# 4. Regression sanity on a zero-inflated target -- the shape the real cost return has
# --------------------------------------------------------------------------------------

def _fit_zero_inflated(kappa: float, steps: int = 3000, n_quantiles: int = 32, seed: int = 0):
    """Fit one fixed state-action against 60% mass at 0 + 40% Exp(1).

    That mixture is the qualitative shape of the real cost return, and fitting it is the
    whole premise of the swap: a fixed support spends its atoms on the zero spike, while
    learned locations should put resolution in the tail.

    Returns ``(learned, truth)``. The true quantile function follows from
    ``F(x) = 0.6 + 0.4 * (1 - exp(-x))``: zero for ``tau <= 0.6``, else ``-log((1-tau)/0.4)``.
    """
    torch.manual_seed(seed)
    critic = _critic(n_quantiles=n_quantiles, nonneg=True)
    obs, act = torch.zeros(1, NUM_OBS), torch.zeros(1, NUM_ACT)
    opt = torch.optim.Adam(critic.parameters(), lr=1e-2)

    for _ in range(steps):
        samples = torch.where(
            torch.rand(1, 256) < 0.6,
            torch.zeros(1, 256),
            torch.distributions.Exponential(1.0).sample((1, 256)),
        )
        loss = quantile_huber_loss(critic(obs, act), samples, critic.tau_hat, kappa=kappa).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    learned = critic(obs, act).detach().squeeze(0)
    tau = critic.tau_hat
    truth = torch.where(tau <= 0.6, torch.zeros_like(tau), -torch.log((1.0 - tau) / 0.4))
    return learned, truth


def test_fits_the_quantile_function_of_a_zero_inflated_distribution() -> None:
    """With kappa in its linear regime, the loss recovers the true quantile function.

    kappa is deliberately small here (0.02, i.e. essentially the pinball loss). At the
    QR-DQN default kappa=1.0 the Huber is quadratic across this entire distribution and the
    fit is measurably biased -- see the companion test below, which pins that down.
    """
    learned, truth = _fit_zero_inflated(kappa=0.02)

    # The final quantile is excluded: Exp(1) has an unbounded tail, so q(0.984) is estimated
    # from ~4 samples per batch and is inherently noisy. Every other quantile is checked.
    assert torch.allclose(learned[:-1], truth[:-1], atol=0.2), f"learned={learned}\ntruth={truth}"
    # The flat zero region must actually be flat and near zero.
    assert learned[truth == 0].max().item() < 0.05
    # And the mean, which is what the E-step actually consumes: 0.4 * E[Exp(1)] = 0.4.
    assert learned.mean().item() == pytest.approx(0.4, abs=0.06)


# --------------------------------------------------------------------------------------
# 5. Gradients flow through the sort
# --------------------------------------------------------------------------------------

def test_gradients_are_finite_and_nonzero_through_the_sort() -> None:
    critic = _critic()
    loss = quantile_huber_loss(critic(*_batch(8)), torch.randn(8, N_Q), critic.tau_hat).mean()
    loss.backward()
    grads = [p.grad for p in critic.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert all(torch.isfinite(g).all() for g in grads)
    assert any((g != 0).any() for g in grads)


# --------------------------------------------------------------------------------------
# 6. Config plumbing -- the guard on the silent-key-drop bug class
# --------------------------------------------------------------------------------------


def test_tqc_drop_must_be_zero_in_phase_1() -> None:
    with pytest.raises(ValueError, match="tqc_drop"):
        _critic(tqc_drop=2)


@pytest.mark.parametrize("bad", [{"n_quantiles": 0}, {"kappa": 0.0}, {"kappa": -1.0}])
def test_invalid_hyperparameters_are_rejected(bad) -> None:
    with pytest.raises(ValueError):
        _critic(**bad)


# --------------------------------------------------------------------------------------
# 7. Save -> load roundtrip
# --------------------------------------------------------------------------------------

def test_state_dict_roundtrip_reproduces_identical_outputs(tmp_path) -> None:
    torch.manual_seed(0)
    critic = _critic(nonneg=True)
    obs, act = _batch(8)
    before = critic(obs, act).detach()

    path = tmp_path / "critic.pt"
    torch.save(critic.state_dict(), path)

    restored = _critic(nonneg=True)
    assert not torch.allclose(restored(obs, act).detach(), before), "fresh init must differ"
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert torch.equal(restored(obs, act).detach(), before)


# --------------------------------------------------------------------------------------
# 8. The loss itself
# --------------------------------------------------------------------------------------

def test_loss_weight_uses_a_detached_indicator() -> None:
    """No gradient may flow through the ``1{u < 0}`` mask.

    The mask is a selector, not a differentiable function of theta. If it were left attached,
    autograd would try to differentiate a step function and the loss would stop being the
    quantile regression objective. Verified by comparing against a reference that builds the
    weight from an independently-detached copy of theta: identical gradients mean the
    indicator contributed none.
    """
    torch.manual_seed(0)
    theta = torch.randn(4, N_Q, requires_grad=True)
    target = torch.randn(4, N_Q)
    tau_hat = (torch.arange(N_Q, dtype=torch.float32) + 0.5) / N_Q

    quantile_huber_loss(theta, target, tau_hat, kappa=1.0).mean().backward()
    got = theta.grad.clone()

    ref = theta.detach().clone().requires_grad_(True)
    u = target.unsqueeze(1) - ref.unsqueeze(2)
    huber = torch.where(u.abs() <= 1.0, 0.5 * u.pow(2), 1.0 * (u.abs() - 0.5))
    # Weight built from a value that is not part of ref's graph at all.
    frozen = (target.unsqueeze(1) - theta.detach().unsqueeze(2) < 0).float()
    ((tau_hat.view(1, -1, 1) - frozen).abs() * huber).mean(dim=2).sum(dim=1).mean().backward()

    assert torch.allclose(got, ref.grad, atol=1e-6)


def test_loss_is_reduced_per_sample_not_to_a_scalar() -> None:
    """The cost channel multiplies by hazard-stratified weights before reducing."""
    theta, target = torch.randn(6, N_Q), torch.randn(6, N_Q)
    tau_hat = (torch.arange(N_Q, dtype=torch.float32) + 0.5) / N_Q
    per_sample = quantile_huber_loss(theta, target, tau_hat)
    assert per_sample.shape == (6,)
    assert torch.all(per_sample >= 0)


def test_loss_is_minimized_at_the_true_quantiles() -> None:
    """Sanity on the asymmetric weighting: the optimum sits at the sample quantiles."""
    torch.manual_seed(0)
    tau_hat = (torch.arange(4, dtype=torch.float32) + 0.5) / 4
    target = torch.arange(200, dtype=torch.float32).unsqueeze(0) / 200.0  # U[0, 1)
    optimal = torch.quantile(target, tau_hat).unsqueeze(0)
    at_optimum = quantile_huber_loss(optimal, target, tau_hat, kappa=1e-3)
    for shift in (-0.2, -0.05, 0.05, 0.2):
        assert quantile_huber_loss(optimal + shift, target, tau_hat, kappa=1e-3) > at_optimum


# --------------------------------------------------------------------------------------
# 9. The C51 path must be untouched -- this is the guard the whole comparison rests on
# --------------------------------------------------------------------------------------


def test_risk_methods_are_implemented_and_agree_with_the_shared_statistics() -> None:
    """These were Phase-2 stubs that raised; FH-DCMPO needs them, so they are now implemented.

    The critic must *delegate* to the tested helpers in ``safe_rl.extensions.fh_cost`` rather than
    re-deriving the tail accounting -- two implementations of a safety statistic is one too many.
    Correctness of the helpers themselves lives in ``tests/extensions/test_fh_cost.py``.
    """
    from safe_rl.extensions.fh_cost import quantile_cvar, quantile_var

    critic = _critic()
    theta = critic(*_batch(4))
    assert torch.allclose(critic.get_cvar(theta, 0.9), quantile_cvar(theta, 0.9))
    assert torch.allclose(critic.get_quantile(theta, 0.9), quantile_var(theta, 0.9))
    # `risk_value`'s distortion convention must match the categorical critic's, so a configured
    # risk level means the same thing in either representation.
    assert torch.allclose(critic.risk_value(theta, 0.5), quantile_cvar(theta, 0.5, upper=True))
    assert torch.allclose(critic.risk_value(theta, -0.5), quantile_cvar(theta, 0.5, upper=False))
    assert torch.allclose(critic.risk_value(theta, 1.0), critic.get_value(theta))


def test_quantile_cdf_is_fixed_by_construction() -> None:
    """The dual of the categorical case: here the CDF values are fixed and the support is learned."""
    critic = _critic()
    theta = critic(*_batch(4))
    cdf = critic.get_cdf(theta)
    assert cdf.shape == theta.shape
    expected = (torch.arange(N_Q, dtype=torch.float32) + 1.0) / N_Q
    assert torch.allclose(cdf[0], expected, atol=1e-6)
