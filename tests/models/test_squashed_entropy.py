"""Entropy of a tanh-squashed Gaussian policy (``ActorCritic(squashed_entropy=True)``)."""

import torch

from safe_rl.models import ActorCritic


def _entropy(std: float, squashed: bool) -> torch.Tensor:
    torch.manual_seed(0)
    policy = ActorCritic(
        num_actor_obs=3,
        num_critic_obs=3,
        num_actions=1,
        actor_kwargs={"hidden_dims": [8], "activation": "elu", "init_noise_std": std},
        critic_kwargs={"hidden_dims": [8], "activation": "elu"},
        squashed_entropy=squashed,
    )
    policy.update_distribution(torch.zeros(200_000, 3))
    return policy, policy.entropy.mean()


def test_squashed_entropy_matches_numerical_integration():
    policy, estimate = _entropy(0.7, squashed=True)
    mean, std = policy.action_mean[0, 0].detach(), policy.action_std[0, 0].detach()
    a = torch.linspace(-1 + 1e-6, 1 - 1e-6, 2_000_001, dtype=torch.float64)
    log_p = torch.distributions.Normal(mean.double(), std.double()).log_prob(torch.atanh(a)) - torch.log(1 - a**2)
    exact = -torch.trapezoid(log_p.exp() * log_p, a)
    assert abs(estimate.item() - exact.item()) < 0.01


def test_entropy_gradient_stops_the_noise_from_growing_only_when_squashed():
    """The plain Gaussian always rewards more noise; after the tanh, very large noise lowers the entropy."""
    for squashed, grows in ((False, True), (True, False)):
        policy, entropy = _entropy(3.0, squashed=squashed)
        entropy.backward()
        assert (policy.actor.std.grad.item() > 0) is grows
