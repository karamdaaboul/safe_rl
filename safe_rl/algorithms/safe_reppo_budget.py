"""Budget-paced Safe-REPPO: Safe-REPPO-PID whose cost price follows each episode's budget pace.

The env (``BudgetPlaygroundVecEnv``) appends tau = time left and b = budget left to the observation, so the
actor and both critics see how far into the episode they are and how much of its budget is spent. Every
collected sample also gets its pace error

    p_t = C_t / d - rho * t / T = (1 - b_t) - rho * (1 - tau_t)

(> 0: the episode has spent more than the pace rho * d * t / T allows; < 0: it has budget to spare), and the
actor maximises, inside REPPO's entropy term and per-state KL gate,

    (Q_r - mu_t * Q_c) / (1 + mu_t),        mu_t = clamp(lambda + eta * p_t, 0, lambda_max)

in place of Safe-REPPO-PID's ``(Q_r - lambda * Q_c) / (1 + lambda)``. lambda is the same PID multiplier,
stepped once per iteration on the measured episode cost, with target rho * d (``pid_cost_limits``). So an
episode that runs ahead of the pace pays more for cost and one with budget to spare pays less. A deployed
controller reads the same two numbers from its clock and its own cost sum and paces itself: nothing filters or
overrides its action. With ``pace_gain = 0`` the objective is Safe-REPPO-PID's with target rho * d, sample for
sample.

The price is fixed at collection from the raw observation columns and combined with the current multiplier at
update time; only the cumulative pace error enters, so budget saved early can be spent later in the episode.

Unchanged from Safe-REPPO: the cost critic, its lambda-return targets and fixed scale c~ = c (1 - gamma) T / d
(with the budget d, not the target), the reward path, KL gate, entropy and temperature updates. One cost
channel, since the env tracks one budget.
"""

from __future__ import annotations

import torch

from safe_rl.algorithms.safe_reppo import SafeREPPO


def pace_error(tau: torch.Tensor, budget_left: torch.Tensor, pace_ratio: float) -> torch.Tensor:
    """``p = (1 - b) - rho (1 - tau)``: budget spent minus the pace's share of it, as a fraction of the budget."""
    return (1.0 - budget_left) - float(pace_ratio) * (1.0 - tau)


def pace_price(lam: float, pace: torch.Tensor, pace_gain: float, price_max: float) -> torch.Tensor:
    """``mu = clamp(lambda + eta * p, 0, price_max)`` per sample."""
    return (float(lam) + float(pace_gain) * pace).clamp(0.0, float(price_max))


class SafeREPPOBudget(SafeREPPO):
    """Safe-REPPO-PID with a per-sample cost price from the episode's budget pace (see module docstring)."""

    def __init__(
        self,
        policy,
        cost_limits: list[float],
        pace_ratio: float = 0.85,
        pace_gain: float = 10.0,
        lambda_max: float = 100.0,
        pid_cost_limits: list[float] | None = None,
        **kwargs,
    ) -> None:
        if kwargs.get("constraint_mode", "none") != "lagrangian":
            raise ValueError("SafeREPPOBudget prices cost per sample: it needs constraint_mode 'lagrangian'")
        if kwargs.get("detach_actor_cost"):
            raise ValueError("SafeREPPOBudget does not take detach_actor_cost (a Safe-REPPO mechanism probe)")
        if len(cost_limits) != 1:
            raise ValueError(f"SafeREPPOBudget tracks one budget; got {len(cost_limits)} cost limits")
        if not 0.0 < float(pace_ratio) <= 1.0:
            raise ValueError(f"pace_ratio must be in (0, 1]; got {pace_ratio}")
        if float(pace_gain) < 0.0:
            raise ValueError(f"pace_gain must be non-negative; got {pace_gain}")
        target = [float(pace_ratio) * float(d) for d in cost_limits]
        if pid_cost_limits is not None and any(abs(float(a) - b) > 1e-9 for a, b in zip(pid_cost_limits, target)):
            raise ValueError(f"pid_cost_limits {pid_cost_limits} disagree with pace_ratio * cost_limits = {target}")
        super().__init__(policy, cost_limits=cost_limits, lambda_max=lambda_max, pid_cost_limits=target, **kwargs)
        self.pace_ratio = float(pace_ratio)
        self.pace_gain = float(pace_gain)
        self.price_max = float(lambda_max)
        self._pace_buf: torch.Tensor | None = None
        self._pace_flat: torch.Tensor | None = None
        self._mb_pace: torch.Tensor | None = None
        self._checked_raw_columns = False

    # ------------------------------------------------------------------
    # Collection: the pace error of every stored sample
    # ------------------------------------------------------------------

    def init_storage(
        self, training_type, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, actions_shape
    ) -> None:
        super().init_storage(
            training_type, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, actions_shape
        )
        if actor_obs_shape[0] < 3:
            raise ValueError(f"actor observation of width {actor_obs_shape[0]} cannot end in [tau, b]")
        self._pace_buf = torch.zeros(num_transitions_per_env, num_envs, device=self.device)

    def act(self, obs: torch.Tensor, critic_obs: torch.Tensor) -> torch.Tensor:
        """Reads tau and b from the RAW actor observation (its last two columns) before REPPO normalises it."""
        if self._pace_buf is None:
            raise RuntimeError("init_storage must run before act")
        tau, budget_left = obs[:, -2].to(self.device), obs[:, -1].to(self.device)
        if not self._checked_raw_columns:
            # Once: the columns must be the env's raw features, not normalised ones (empirical_normalization).
            if bool((tau < -1e-6).any() | (tau > 1.0 + 1e-6).any() | (budget_left.abs() > 1.0 + 1e-6).any()):
                raise ValueError("the last two actor observation columns are not raw [tau, b] in their ranges")
            self._checked_raw_columns = True
        self._pace_buf[self.storage.step].copy_(pace_error(tau, budget_left, self.pace_ratio))
        return super().act(obs, critic_obs)

    # ------------------------------------------------------------------
    # Update: the minibatch's pace, priced with the current multiplier
    # ------------------------------------------------------------------

    def update(self, current_costs: list[float] | None = None, iteration: int | None = None) -> dict[str, float]:
        if self.storage.step != self.storage.num_transitions_per_env:
            raise RuntimeError(f"update after {self.storage.step} of {self.storage.num_transitions_per_env} steps")
        self._pace_flat = self._pace_buf.flatten(0, 1).clone()  # same [T * N] order as REPPO's minibatches
        try:
            metrics = super().update(current_costs=current_costs, iteration=iteration)
            # The price each sample got in this update (the multiplier was stepped before the minibatch loop).
            price = pace_price(self.lambdas[0], self._pace_flat, self.pace_gain, self.price_max)
            q = torch.quantile(self._pace_flat, torch.tensor([0.05, 0.5, 0.95], device=self.device)).tolist()
            metrics.update(
                {
                    "pace_error_mean": self._pace_flat.mean().item(),
                    "pace_error_p05": q[0],
                    "pace_error_p50": q[1],
                    "pace_error_p95": q[2],
                    "price_mean": price.mean().item(),
                    "price_max_sample": price.max().item(),
                    "price_frac_zero": (price <= 0.0).float().mean().item(),
                    "price_frac_above_lambda": (price > self.lambdas[0]).float().mean().item(),
                    "pace_ratio": self.pace_ratio,
                    "pace_gain": self.pace_gain,
                }
            )
            return metrics
        finally:
            self._pace_flat = None
            self._mb_pace = None

    def _after_critic_update(
        self, idx: torch.Tensor, critic_obs: torch.Tensor, actions: torch.Tensor, truncated: torch.Tensor
    ) -> None:
        super()._after_critic_update(idx, critic_obs, actions, truncated)
        # REPPO calls this right before _update_actor on the same minibatch.
        self._mb_pace = self._pace_flat[idx]

    def _update_actor(
        self, obs: torch.Tensor, critic_obs: torch.Tensor, old_mu: torch.Tensor, old_sigma: torch.Tensor
    ) -> dict[str, float]:
        if self._mb_pace is None or self._mb_pace.shape[0] != obs.shape[0]:
            raise RuntimeError("actor update without the pace of its minibatch")
        try:
            return super()._update_actor(obs, critic_obs, old_mu, old_sigma)
        finally:
            self._mb_pace = None

    def _actor_q_objective(
        self,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        q: torch.Tensor,
        new_params: tuple[torch.Tensor, torch.Tensor],
        old_params: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        cost_q = self.policy.evaluate_cost_q(critic_obs, actions, normalized=True)[:, 0]  # [B]
        self._actor_cost_q_sum += cost_q.detach().mean().view(1)
        self._actor_cost_q_n += 1
        mu = pace_price(self.lambdas[0], self._mb_pace, self.pace_gain, self.price_max).to(q.dtype)
        return (q - mu * cost_q) / (1.0 + mu)
