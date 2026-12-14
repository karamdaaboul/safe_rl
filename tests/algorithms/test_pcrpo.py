"""PCRPO's Gaussian KL, used by its line search and Fisher-vector products."""

from __future__ import annotations

import torch
from torch.distributions import Normal, kl_divergence

from safe_rl.algorithms import PCRPO


def test_kl_gaussian_matches_torch_kl_old_to_new():
    torch.manual_seed(0)
    mu_old, mu_new = torch.randn(64, 3), torch.randn(64, 3)
    std_old, std_new = torch.rand(64, 3) + 0.1, torch.rand(64, 3) + 0.1
    ours = PCRPO._kl_gaussian(None, mu_new, std_new, mu_old, std_old)
    reference = kl_divergence(Normal(mu_old, std_old), Normal(mu_new, std_new)).sum(-1)
    torch.testing.assert_close(ours, reference, rtol=1e-4, atol=1e-5)


def test_kl_gaussian_penalises_a_wider_policy():
    """Only the std changes: KL must be positive in both directions (the old sign made widening look free)."""
    mu = torch.zeros(1, 2)
    std = torch.ones(1, 2)
    for scale in (0.5, 2.0):
        assert float(PCRPO._kl_gaussian(None, mu, std * scale, mu, std)) > 0.0
    assert float(PCRPO._kl_gaussian(None, mu, std, mu, std)) == 0.0
