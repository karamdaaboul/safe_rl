"""REPPO kl_estimator: "analytic" uses the closed-form KL of the base Gaussians for the tanh-squashed policy. KL is
invariant under the invertible map b + c * tanh, so this is the exact KL of the squashed policies, which the
reference's 16-sample estimate ("mc", the default) only matches on average."""

from __future__ import annotations

import pytest
import torch
from torch.distributions import Normal

from safe_rl.algorithms import REPPO
from safe_rl.models import REPPOActorCritic

from tests.algorithms.test_safe_reppo import ACT, H, N, OBS, _alg_kwargs, _env_stream, _policy_kwargs, _rollout

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def _closed_form(mu_o, s_o, mu_n, s_n):
    return (torch.log(s_n / s_o) + (s_o**2 + (mu_o - mu_n) ** 2) / (2 * s_n**2) - 0.5).sum(-1)


@pytest.mark.parametrize("box", [None, [3.0, 1.0]])
def test_closed_form_is_the_kl_of_the_squashed_policies(box):
    kw = _policy_kwargs()
    if box is not None:
        kw["action_bounds"] = box
    policy = REPPOActorCritic(**kw).to(DEV)
    g = torch.Generator(device=DEV).manual_seed(0)
    mu_o = torch.randn(64, ACT, device=DEV, generator=g)
    s_o = 0.2 + torch.rand(64, ACT, device=DEV, generator=g)
    mu_n = mu_o + 0.3 * torch.randn(64, ACT, device=DEV, generator=g)
    s_n = s_o * (1 + 0.2 * torch.rand(64, ACT, device=DEV, generator=g))
    old, new = policy.squashed(Normal(mu_o, s_o)), policy.squashed(Normal(mu_n, s_n))
    a = policy._clamp_squashed(old.sample((40000,)))
    mc = (old.log_prob(a).sum(-1) - new.log_prob(a).sum(-1)).mean(0)
    exact = _closed_form(mu_o, s_o, mu_n, s_n)
    assert torch.allclose(mc, exact, rtol=0.05, atol=5e-3)
    # The reference's 16-sample estimate scatters around the exact value: that is the noise the option removes.
    a16 = policy._clamp_squashed(old.sample((16,)))
    mc16 = (old.log_prob(a16).sum(-1) - new.log_prob(a16).sum(-1)).mean(0)
    assert float((mc16 - exact).abs().mean()) > 10 * float((mc - exact).abs().mean())


def test_unknown_estimator_is_rejected_and_mc_stays_the_default():
    with pytest.raises(ValueError):
        REPPO(REPPOActorCritic(**_policy_kwargs()), kl_estimator="exact", **_alg_kwargs())
    assert REPPO(REPPOActorCritic(**_policy_kwargs()), **_alg_kwargs()).kl_estimator == "mc"


def test_analytic_estimator_trains_and_reports_the_closed_form_kl():
    torch.manual_seed(0)
    alg = REPPO(REPPOActorCritic(**_policy_kwargs()), kl_estimator="analytic", **_alg_kwargs())  # clipped gate
    alg.init_storage("rl", N, H, [OBS], [OBS], [ACT])
    for it in range(2):
        _rollout(alg, _env_stream(seed=100 + it, time_out_at=1), safe=False)
        m = alg.update()
        assert all(torch.isfinite(torch.tensor(float(v))) for v in m.values() if isinstance(v, (int, float)))
        assert m["kl"] >= 0.0
