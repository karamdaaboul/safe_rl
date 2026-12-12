from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn

from safe_rl.models.critic import DistributionalCritic, DuelingQuantileCritic, QuantileCritic
from safe_rl.models.safe_sac_actor_critic import SafeSACActorCritic


class SafeActorCritic(SafeSACActorCritic):
    """Safe actor-critic accepting either standard or distributional reward critics.

    Same interface as :class:`SafeSACActorCritic` (twin reward critics, cost critics,
    target networks, tanh-squashed Gaussian actor) with ``critic_type="distributional"``
    additionally supported, so constrained algorithms such as :class:`~safe_rl.algorithms.CVPO`
    can use the C51 critic stack that :class:`~safe_rl.algorithms.MPO` benefits from.

    Cost critics stay scalar in both modes. The constrained E-step needs ``Q_c`` as a plain
    expectation to form ``exp((Q_r - lambda Q_c)/eta)``, and the cost scale is set by the
    episodic budget rather than the reward support, so a shared categorical support would
    not fit both. ``is_distributional_critic`` therefore refers to the reward critics only.
    """

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        critic_type: str = "standard",
        critic_kwargs: dict[str, Any] | None = None,
        num_reward_critics: int = 2,
        cost_critic_type: str = "standard",
        cost_critic_kwargs: dict[str, Any] | None = None,
        num_costs: int = 1,
        num_cost_critics: int = 1,
        cost_baseline_k: int = 8,
        **kwargs: Any,
    ) -> None:
        if critic_type not in ("standard", "distributional", "quantile"):
            raise ValueError(
                f"critic_type must be 'standard', 'distributional' or 'quantile', got: {critic_type!r}"
            )
        if cost_critic_type not in ("standard", "distributional", "quantile"):
            raise ValueError(
                f"cost_critic_type must be 'standard', 'distributional' or 'quantile', "
                f"got: {cost_critic_type!r}"
            )
        if cost_critic_type in ("distributional", "quantile") and num_costs != 1:
            # One distribution head per critic; m > 1 would need m separate heads.
            raise ValueError(
                f"cost_critic_type={cost_critic_type!r} supports a single constraint, got num_costs={num_costs}."
            )
        distributional = critic_type == "distributional"
        cost_distributional = cost_critic_type == "distributional"
        quantile = critic_type == "quantile"
        cost_quantile = cost_critic_type == "quantile"

        # The base class builds standard reward critics; for the distributional case they are
        # replaced below (they are small MLPs, so the discarded build is negligible).
        super().__init__(
            num_actor_obs,
            num_critic_obs,
            num_actions,
            critic_type="standard",
            critic_kwargs=None if (distributional or quantile) else critic_kwargs,
            num_reward_critics=num_reward_critics,
            cost_critic_kwargs=None if (cost_distributional or cost_quantile) else cost_critic_kwargs,
            num_costs=num_costs,
            num_cost_critics=num_cost_critics,
            **kwargs,
        )
        self.critic_type = critic_type
        self.cost_critic_type = cost_critic_type
        self.is_distributional_cost_critic = cost_distributional
        # Separate flags, deliberately not folded into `is_distributional_*`: those select the
        # categorical cross-entropy loss, and a quantile critic routed there would be trained
        # against a projection its output does not represent.
        self.is_quantile_critic = quantile
        self.is_quantile_cost_critic = cost_quantile
        # Set from the BUILT object below, never from the config -- the repo's standing defence
        # against a key that never reached a constructor.
        self.is_dueling_cost_critic = False
        # K for the dueling critic's mean-subtraction when a caller does not supply one (eval and
        # probe paths). The training path passes its own, drawn from `actor_target`.
        self.cost_baseline_k = int(cost_baseline_k)

        if distributional:
            self._replace_reward_critics_with_distributional(
                num_critic_obs, num_actions, num_reward_critics, deepcopy(critic_kwargs) or {}
            )
        if cost_distributional:
            self._replace_cost_critics_with_distributional(
                num_critic_obs, num_actions, num_cost_critics, deepcopy(cost_critic_kwargs) or {}
            )
        if quantile:
            self._replace_reward_critics_with_quantile(
                num_critic_obs, num_actions, num_reward_critics, deepcopy(critic_kwargs) or {}
            )
        if cost_quantile:
            self._replace_cost_critics_with_quantile(
                num_critic_obs, num_actions, num_cost_critics, deepcopy(cost_critic_kwargs) or {}
            )

    def _replace_reward_critics_with_distributional(
        self, num_critic_obs: int, num_actions: int, num_reward_critics: int, critic_kwargs: dict[str, Any]
    ) -> None:
        critic_kwargs.setdefault("num_atoms", 101)
        critic_kwargs.setdefault("v_min", -10.0)
        critic_kwargs.setdefault("v_max", 10.0)

        self.reward_critics = nn.ModuleList(
            DistributionalCritic(num_obs=num_critic_obs, num_actions=num_actions, **critic_kwargs)
            for _ in range(num_reward_critics)
        )
        self.reward_critic_targets = nn.ModuleList(deepcopy(c) for c in self.reward_critics)
        for target in self.reward_critic_targets:
            for param in target.parameters():
                param.requires_grad = False

        self.critic_1 = self.reward_critics[0]
        self.critic_2 = self.reward_critics[1] if num_reward_critics > 1 else self.reward_critics[0]
        self.critic_1_target = self.reward_critic_targets[0]
        self.critic_2_target = self.reward_critic_targets[1] if num_reward_critics > 1 else self.reward_critic_targets[0]

        self.is_distributional_critic = True
        print(f"Safe Reward Critic (distributional): {self.reward_critics[0]}")

    def _replace_cost_critics_with_distributional(
        self, num_critic_obs: int, num_actions: int, num_cost_critics: int, cost_critic_kwargs: dict[str, Any]
    ) -> None:
        """Categorical (C51) cost critics.

        The support is one-sided by construction: cost is non-negative, so ``v_min`` defaults
        to 0 and the critic cannot emit a negative ``Q_c`` at all — the invariant that
        ``cost_critic_nonneg`` patches on the scalar head is structural here. ``v_max`` must
        cover the discounted cost return; on SafetyPointGoal1 the measured MC maximum is ~38.
        """
        cost_critic_kwargs.setdefault("num_atoms", 101)
        cost_critic_kwargs.setdefault("v_min", 0.0)
        cost_critic_kwargs.setdefault("v_max", 50.0)

        self.cost_critics = nn.ModuleList(
            DistributionalCritic(num_obs=num_critic_obs, num_actions=num_actions, **cost_critic_kwargs)
            for _ in range(num_cost_critics)
        )
        self.cost_critic_targets = nn.ModuleList(deepcopy(c) for c in self.cost_critics)
        for target in self.cost_critic_targets:
            for param in target.parameters():
                param.requires_grad = False
        print(f"Safe Cost Critic (distributional): {self.cost_critics[0]}")

    def _replace_reward_critics_with_quantile(
        self, num_critic_obs: int, num_actions: int, num_reward_critics: int, critic_kwargs: dict[str, Any]
    ) -> None:
        critic_kwargs.setdefault("n_quantiles", 64)
        critic_kwargs.setdefault("nonneg", False)  # reward returns are signed

        self.reward_critics = nn.ModuleList(
            QuantileCritic(num_obs=num_critic_obs, num_actions=num_actions, **critic_kwargs)
            for _ in range(num_reward_critics)
        )
        self.reward_critic_targets = nn.ModuleList(deepcopy(c) for c in self.reward_critics)
        for target in self.reward_critic_targets:
            for param in target.parameters():
                param.requires_grad = False

        self.critic_1 = self.reward_critics[0]
        self.critic_2 = self.reward_critics[1] if num_reward_critics > 1 else self.reward_critics[0]
        self.critic_1_target = self.reward_critic_targets[0]
        self.critic_2_target = self.reward_critic_targets[1] if num_reward_critics > 1 else self.reward_critic_targets[0]

        print(f"Safe Reward Critic (quantile): {self.reward_critics[0]}")

    def _replace_cost_critics_with_quantile(
        self, num_critic_obs: int, num_actions: int, num_cost_critics: int, cost_critic_kwargs: dict[str, Any]
    ) -> None:
        """Quantile (QR-DQN) cost critics.

        ``nonneg`` defaults to True here, mirroring the categorical cost critic's one-sided
        support (``v_min=0``): cost is non-negative, so a softplus head makes a negative
        ``Q_c`` structurally impossible rather than merely improbable. That property is what
        the repo credits for the constraint-satisfaction improvement, so it carries over.
        """
        cost_critic_kwargs.setdefault("n_quantiles", 64)
        cost_critic_kwargs.setdefault("nonneg", True)
        # `dueling` selects the class rather than a `cost_critic_type`, so every existing guard
        # keyed on `is_quantile_cost_critic` (FHDCMPO's requirement check, SafeSAC's update
        # dispatch) keeps working -- DuelingQuantileCritic IS a QuantileCritic.
        dueling = bool(cost_critic_kwargs.pop("dueling", False))
        cls = DuelingQuantileCritic if dueling else QuantileCritic
        if not dueling:
            cost_critic_kwargs.pop("backbone", None)

        self.cost_critics = nn.ModuleList(
            cls(num_obs=num_critic_obs, num_actions=num_actions, **cost_critic_kwargs) for _ in range(num_cost_critics)
        )
        self.cost_critic_targets = nn.ModuleList(deepcopy(c) for c in self.cost_critics)
        for target in self.cost_critic_targets:
            for param in target.parameters():
                param.requires_grad = False
        self.is_dueling_cost_critic = isinstance(self.cost_critics[0], DuelingQuantileCritic)
        print(f"Safe Cost Critic ({'dueling ' if dueling else ''}quantile): {self.cost_critics[0]}")

    @property
    def _cost_critic_has_distribution(self) -> bool:
        """True when the cost critic emits a distribution rather than a scalar.

        Both the categorical and quantile critics scalarize through the same
        ``get_value(get_dist(out))`` call -- for the quantile critic ``get_dist`` is the
        identity and ``get_value`` the mean over quantiles -- so every consumer below needs
        only this one predicate, not a per-type branch.
        """
        return self.is_distributional_cost_critic or self.is_quantile_cost_critic

    @property
    def _reward_critic_has_distribution(self) -> bool:
        """True when the reward critics emit a distribution rather than a scalar."""
        return self.is_distributional_critic or self.is_quantile_critic

    @torch.no_grad()
    def cost_baseline_actions(
        self, obs_raw: torch.Tensor, k: int | None = None, actor: nn.Module | None = None
    ) -> torch.Tensor:
        """``[..., k, act_dim]`` baseline actions defining the dueling critic's advantage gauge.

        The gauge must be the SAME on both sides of the Bellman equation. If the target used one
        policy and the online forward another, the residual would acquire a spurious
        ``E_{pi_a}[A] - E_{pi_b}[A]`` term, which the value stream would then be forced to absorb
        -- a moving offset injected straight into the level, i.e. exactly the failure this critic
        exists to prevent. The training path therefore passes ``actor_target``; ``self.actor`` is
        the fallback for eval and probe paths, where no target actor is serialized.

        Normalizes WITHOUT updating the running statistics: callers hand in ``[N*B]`` or ``[B*L]``
        expanded tensors, so updating here would count every state many times over. Same care as
        ``FHDCMPO._estep_cost`` and ``CVPO._estep_cost`` take.
        """
        actor = self.actor if actor is None else actor
        k = self.cost_baseline_k if k is None else int(k)
        if k < 1:
            raise ValueError(f"cost baseline k must be >= 1, got {k}")
        norm = self.actor_obs_normalizer
        obs_n = norm.normalize(obs_raw) if hasattr(norm, "normalize") else norm(obs_raw)

        # The actor's (mean, log_std) depend on the STATE only, so run it once per state and draw
        # `k` samples from that same Gaussian -- exactly what `MPO._estep_sample` does. Expanding
        # the observation k-fold and calling `actor.sample` instead runs the actor on `k *`` as
        # many rows for an identical distribution: measured at 4.43 ms vs 0.38 ms on the
        # [B*L, K] = [16384, 8] block the TD(lambda) target needs, i.e. ~130 ms per iteration.
        if hasattr(actor, "action_b") and hasattr(actor, "action_c"):
            mean, log_std = actor(obs_n)
            noise = torch.randn(*mean.shape[:-1], k, mean.shape[-1], device=mean.device, dtype=mean.dtype)
            x = mean.unsqueeze(-2) + log_std.exp().unsqueeze(-2) * noise
            return actor.action_b + actor.action_c * torch.tanh(x)

        # Fallback for any actor that does not expose the squashed-Gaussian parameterization.
        obs_k = obs_n.unsqueeze(-2).expand(*obs_n.shape[:-1], k, obs_n.shape[-1]).reshape(-1, obs_n.shape[-1])
        actions, _ = actor.sample(obs_k)
        return actions.reshape(*obs_n.shape[:-1], k, actions.shape[-1])

    def cost_quantiles(self, obs_raw: torch.Tensor, actions: torch.Tensor, target: bool = False) -> torch.Tensor:
        """Cost-critic quantile locations, averaged over cost critics. Shape ``[..., n_quantiles]``.

        Takes RAW observations, because it needs both normalizers: the critic's for the forward
        pass and the actor's for the dueling baseline draw. Read-only convenience for the probe and
        eval scripts, which otherwise call ``cost_critics[0](obs, actions)`` directly -- a call
        that a dueling critic refuses, by design, since ``V + A`` without the baseline is not
        ``Q_c`` (see :meth:`DuelingQuantileCritic.forward`).

        The baseline is drawn from ``self.actor``: no checkpoint serializes ``actor_target``, so
        offline this is the only gauge available. It differs from the training gauge by the Polyak
        lag, which shifts the level by an O(1/sqrt(K)) constant -- irrelevant to any across-action
        statistic, which is what these probes measure, but worth knowing before reading a level
        off it.
        """
        critics = self.cost_critic_targets if target else self.cost_critics
        baseline = self.cost_baseline_actions(obs_raw) if self.is_dueling_cost_critic else None
        obs_n = self.critic_obs_normalizer(obs_raw)
        if baseline is None:
            return torch.stack([c(obs_n, actions) for c in critics], dim=0).mean(dim=0)
        return torch.stack([c(obs_n, actions, baseline) for c in critics], dim=0).mean(dim=0)

    def _scalar_qc(
        self,
        critic: nn.Module,
        obs: torch.Tensor,
        actions: torch.Tensor,
        baseline_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Expected cost Q from a cost critic. Shape [batch, num_costs]."""
        out = critic(obs, actions) if baseline_actions is None else critic(obs, actions, baseline_actions)
        if not self._cost_critic_has_distribution:
            return self._cost_head(out)
        return critic.get_value(critic.get_dist(out)).unsqueeze(-1)

    def _cost_q(self, critics, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Shared body of ``evaluate_cost_q``/``evaluate_cost_q_target``.

        Draws the dueling baseline from the RAW obs before normalizing, because
        ``cost_baseline_actions`` needs the actor's normalizer, not the critic's.
        """
        baseline = self.cost_baseline_actions(obs) if self.is_dueling_cost_critic else None
        obs = self.critic_obs_normalizer(obs)
        if self.num_cost_critics == 1:
            return self._scalar_qc(critics[0], obs, actions, baseline)
        qs = [self._scalar_qc(c, obs, actions, baseline) for c in critics]
        return torch.stack(qs, dim=0).mean(dim=0)

    def evaluate_cost_q(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if not self._cost_critic_has_distribution:
            return super().evaluate_cost_q(obs, actions)
        return self._cost_q(self.cost_critics, obs, actions)

    def evaluate_cost_q_target(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if not self._cost_critic_has_distribution:
            return super().evaluate_cost_q_target(obs, actions)
        return self._cost_q(self.cost_critic_targets, obs, actions)

    def _scalar_q(self, critic: nn.Module, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Expected Q from a critic, for all critic types. Shape [batch, 1]."""
        out = critic(obs, actions)
        if not self._reward_critic_has_distribution:
            return out
        return critic.get_value(critic.get_dist(out)).unsqueeze(-1)

    def evaluate_q(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        obs = self.critic_obs_normalizer(obs)
        return self._scalar_q(self.critic_1, obs, actions), self._scalar_q(self.critic_2, obs, actions)

    def evaluate_q_target(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        obs = self.critic_obs_normalizer(obs)
        return (
            self._scalar_q(self.critic_1_target, obs, actions),
            self._scalar_q(self.critic_2_target, obs, actions),
        )
