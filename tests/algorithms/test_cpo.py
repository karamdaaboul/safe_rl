"""CPO's entropy bonus: it widens the policy, and it leaves the trust region and the zero setting alone."""

from __future__ import annotations

import torch

from safe_rl.algorithms import CPO
from safe_rl.models import ActorCriticCost


def _updated(entropy_coef: float, squashed: bool = False, updates: int = 5) -> tuple[CPO, list[dict]]:
    torch.manual_seed(0)
    small = {"hidden_dims": [16]}
    policy = ActorCriticCost(
        4,
        4,
        2,
        num_costs=1,
        actor_kwargs=small,
        critic_kwargs=small,
        cost_critic_kwargs=small,
        squashed_entropy=squashed,
    )
    alg = CPO(policy, cost_limits=[25.0], entropy_coef=entropy_coef, normalize_advantage_per_mini_batch=False)
    alg.init_storage("saferl", 32, 8, (4,), (4,), (2,))
    data = torch.Generator().manual_seed(1)
    metrics = []
    for _ in range(updates):
        for _ in range(8):
            obs = torch.randn(32, 4, generator=data)
            alg.act(obs, obs)
            alg.process_env_step(torch.randn(32, generator=data), torch.zeros(32), torch.zeros(32), {})
        last = torch.randn(32, 4, generator=data)
        alg.compute_returns(last)
        alg.compute_cost_returns(last)
        metrics.append(alg.update(current_costs=[1.0]))
    return alg, metrics


def _std(alg: CPO) -> float:
    alg.policy.update_distribution(torch.zeros(1, 4))
    return float(alg.policy.action_std.mean())


def test_entropy_bonus_widens_the_policy():
    without, _ = _updated(0.0)
    with_bonus, _ = _updated(1.0)
    assert _std(with_bonus) > _std(without) + 0.05


def test_entropy_bonus_keeps_the_trust_region():
    alg, metrics = _updated(1.0, squashed=True)
    assert any(m["acceptance_step"] > 0 for m in metrics)
    assert all(m["kl"] <= alg.target_kl for m in metrics)


def test_zero_coefficient_is_the_plain_surrogate():
    alg, _ = _updated(0.0)
    obs, actions, adv = torch.randn(16, 4), torch.randn(16, 2), torch.randn(16)
    alg.policy.update_distribution(obs)
    old_logp = alg.policy.get_actions_log_prob(actions).detach()
    # At the old policy every ratio is 1, so the loss is the mean negative advantage.
    torch.testing.assert_close(alg._loss_pi_reward(obs, actions, old_logp, adv), -adv.mean())
    alg.entropy_coef = 0.1
    expected = -adv.mean() - 0.1 * alg.policy.entropy.mean()
    torch.testing.assert_close(alg._loss_pi_reward(obs, actions, old_logp, adv), expected)
