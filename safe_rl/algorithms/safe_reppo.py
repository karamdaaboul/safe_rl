"""Safe-REPPO: REPPO with action-value cost critics.

``constraint_mode`` selects how the actor uses the cost critics:

- ``none``: not at all. They are trained and logged, and the actor update is exactly REPPO's.
- ``lagrangian``: the actor maximises ``(Q_r - sum_i lambda_i Q_c,i) / (1 + sum_i lambda_i)`` in
  place of ``Q_r``, inside REPPO's entropy term and per-state KL gate. The multipliers come from
  ``PIDLagrangian`` on the measured episodic cost (native units), stepped once per iteration
  before the minibatch loop. The whole Q term is divided, not just the cost part: the entropy
  temperature is learned, so this only rescales it and keeps the Q term O(1) as lambda moves.
- ``state_hinge``: the same multiplier weighs a per-state violation in place of ``Q_c``,

      P(s) = [ mean_m Q_c(s, a_m) - mean_j Q_c(s, a_old_j) - delta ]_+ ,
      delta = (1 - gamma) (1 - J_hat / d),    a_m ~ pi_theta(s),  a_old_j ~ pi_k(s),

  so an update may raise the expected cost-to-go of no state by more than the measured slack,
  spread evenly, and must lower it everywhere while J_hat > d. P uses only differences of Q_c
  within a state, so a state-dependent critic bias cancels. The condition implies the average
  constraint but forbids trading cost between states.

``detach_actor_cost`` (lagrangian only; default False) is a mechanism probe: the actor objective keeps the same value
``(Q_r - sum_i lambda_i sg[Q_c,i]) / (1 + sum_i lambda_i)``, but no gradient flows from ``Q_c`` into the actor through
the action. The live PID, the ``1 / (1 + lambda)`` scaling of ``Q_r``, cost-critic training, the KL gate, entropy and
temperature updates are unchanged.

Cost critic, per constraint i (no entropy term):

    c~_t   = c_t * (1 - gamma) * T / d_i          (fixed scale: Q_c ~ 1 for a policy on budget)
    G^c_t  = c~_t + gamma * m_t * [(1 - lambda) * Q_c(s_{t+1}, a'_{t+1}) + lambda * G^c_{t+1}]

with the SAME a' ~ pi_k(s'), bootstrap mask m_t, ``final_observation`` handling and lambda-trace
cut on truncation as the reward target (``REPPO.compute_returns``). Q_c(s', a') is evaluated at
collection time, next to the reward bootstrap. The cost critic loss is the reward critic's
HL-Gauss cross-entropy with the same truncation mask and denominator, on its own optimizer and
gradient clip, stepped after the reward critic and before the actor in every minibatch.

Nothing here draws from the global RNG, so with the constraint off a Safe-REPPO run follows the
REPPO run of the same seed step for step (the cost critics are initialised from a forked stream,
see ``SafeREPPOActorCritic``). The diagnostics that need action samples use a private generator.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from safe_rl.algorithms.reppo import REPPO
from safe_rl.models import SafeREPPOActorCritic
from safe_rl.storage import RolloutStorageWithCosts
from safe_rl.utils.pid_lagrangian import PIDLagrangian

CONSTRAINT_MODES = ("none", "lagrangian", "state_hinge")


class SafeREPPO(REPPO):
    policy: SafeREPPOActorCritic
    _policy_class: type = SafeREPPOActorCritic

    def __init__(
        self,
        policy: SafeREPPOActorCritic,
        cost_limits: list[float],
        max_episode_length: int | None = None,
        constraint_mode: str = "none",
        lagrangian_pid: tuple[float, float, float] = (0.1, 0.01, 0.01),
        pid_delta_p_ema_alpha: float = 0.95,
        pid_delta_d_ema_alpha: float = 0.95,
        pid_d_delay: int = 10,
        pid_i_max: float | None = None,
        pid_i_band: float | None = None,
        lambda_init: float | list[float] = 0.001,
        lambda_max: float = 100.0,
        hinge_num_new_actions: int = 4,
        hinge_num_old_actions: int = 16,
        hinge_shared_noise: bool = False,
        cost_critic_learning_rate: float | None = None,
        diag_num_states: int = 2048,
        diag_num_actions: int = 16,
        pid_cost_limits: list[float] | None = None,
        shadow_num_envs: int = 0,
        detach_actor_cost: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(policy, **kwargs)
        if not isinstance(policy, self._policy_class):
            raise TypeError(
                f"{type(self).__name__} needs a {self._policy_class.__name__} policy; got {type(policy).__name__}"
            )
        if constraint_mode not in CONSTRAINT_MODES:
            raise ValueError(f"constraint_mode must be one of {CONSTRAINT_MODES}; got {constraint_mode!r}")
        self.constraint_mode = constraint_mode
        if detach_actor_cost and constraint_mode != "lagrangian":
            raise ValueError(f"detach_actor_cost needs constraint_mode 'lagrangian'; got {constraint_mode!r}")
        self.detach_actor_cost = bool(detach_actor_cost)
        self.cost_limits = [float(d) for d in cost_limits]
        if len(self.cost_limits) != policy.num_costs:
            raise ValueError(f"{len(self.cost_limits)} cost_limits for a policy with {policy.num_costs} cost critics")
        if any(d <= 0.0 for d in self.cost_limits):
            raise ValueError(f"cost_limits must be positive; got {self.cost_limits}")
        if max_episode_length is None:
            raise ValueError("SafeREPPO needs max_episode_length (OnPolicyRunner injects env.max_episode_length)")
        self.num_costs = len(self.cost_limits)
        # PID setpoint, in the same units as J_hat. Defaults to cost_limits; a separate value moves only
        # the controller's target, while cost_limits keeps fixing the cost scale c~ below.
        self.pid_cost_limits = (
            list(self.cost_limits) if pid_cost_limits is None else [float(d) for d in pid_cost_limits]
        )
        # A target may be 0 (e.g. no falls at all); the cost scale above still needs a positive cost_limits.
        if len(self.pid_cost_limits) != self.num_costs or any(d < 0.0 for d in self.pid_cost_limits):
            raise ValueError(
                f"pid_cost_limits must be {self.num_costs} non-negative values; got {self.pid_cost_limits}"
            )
        self.pid: PIDLagrangian | None = None
        if constraint_mode != "none":
            self.pid = PIDLagrangian(
                self.pid_cost_limits,
                gains=lagrangian_pid,
                p_ema_alpha=pid_delta_p_ema_alpha,
                d_ema_alpha=pid_delta_d_ema_alpha,
                d_delay=pid_d_delay,
                lambda_init=lambda_init,
                lambda_max=lambda_max,
                i_max=pid_i_max,
                i_band=pid_i_band,
            )
        self.max_episode_length = int(max_episode_length)
        # c~ = c * (1 - gamma) * T / d: a constant, never running statistics (the constraint
        # is defined in absolute units). On budget the per-step rate is d/T, its discounted sum
        # (d/T)/(1-gamma), and the product with this constant is exactly 1.
        self.cost_scale = torch.tensor(
            [(1.0 - self.gamma) * self.max_episode_length / d for d in self.cost_limits], device=self.device
        )

        # Same optimizer class and settings as the reward critic.
        defaults = {k: self.critic_optimizer.defaults[k] for k in ("lr", "betas", "eps", "weight_decay")}
        if cost_critic_learning_rate is not None:
            defaults["lr"] = cost_critic_learning_rate
        self.cost_critic_optimizer = type(self.critic_optimizer)(policy.cost_critics.parameters(), **defaults)

        self.transition = RolloutStorageWithCosts.Transition()
        self._collect_next_cost_q: list[torch.Tensor] = []
        self._flat_cost_returns: torch.Tensor | None = None
        self._current_costs: list[float] | None = None
        self._cost_sums: dict[str, float] = {}
        self._actor_cost_q_sum = torch.zeros(self.num_costs, device=self.device)
        self._actor_cost_q_n = 0
        self._last_cost_critic_grad_norm = 0.0
        # Private generator for the within-state spread diagnostic, so it leaves the global stream alone.
        self.diag_num_states = int(diag_num_states)
        self.diag_num_actions = int(diag_num_actions)
        self._diag_generator = torch.Generator(device=self.device)
        self._diag_generator.manual_seed(12345)
        # state_hinge: action samples per state under the new and the collecting policy. With shared
        # noise both policies map the same hinge_num_new_actions draws, which leaves the mean of the
        # difference unchanged and makes it exactly zero for pi_theta = pi_k. Private generator: with
        # lambda = 0 the update still follows REPPO's random stream.
        self.hinge_num_new_actions = int(hinge_num_new_actions)
        self.hinge_num_old_actions = int(hinge_num_old_actions)
        self.hinge_shared_noise = bool(hinge_shared_noise)
        if min(self.hinge_num_new_actions, self.hinge_num_old_actions) < 1:
            raise ValueError("hinge_num_new_actions and hinge_num_old_actions must be at least 1")
        self._hinge_generator = torch.Generator(device=self.device)
        self._hinge_generator.manual_seed(54321)
        self._hinge_slack = torch.zeros(self.num_costs, device=self.device)
        self._hinge_sums = torch.zeros(3, self.num_costs, device=self.device)
        # Read-only diagnostic: the rollout-rate estimate on the first shadow_num_envs envs only, logged next
        # to the full estimate and never fed to the PID.
        self.shadow_num_envs = int(shadow_num_envs)
        self._shadow_cost_sum = torch.zeros(self.num_costs, device=self.device)
        self._shadow_steps = 0

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def extra_state_dict(self) -> dict:
        state = super().extra_state_dict()
        state["cost_critic_optimizer"] = self.cost_critic_optimizer.state_dict()
        if self.pid is not None:
            state["pid_lagrangian"] = self.pid.state_dict()
        return state

    def load_extra_state(self, state: dict) -> None:
        super().load_extra_state(state)
        if state and "cost_critic_optimizer" in state:
            self.cost_critic_optimizer.load_state_dict(state["cost_critic_optimizer"])
        # Absent when resuming from a constraint-off run: the multiplier then starts from lambda_init.
        if self.pid is not None and state and "pid_lagrangian" in state:
            self.pid.load_state_dict(state["pid_lagrangian"])

    # ------------------------------------------------------------------
    # Runner interface
    # ------------------------------------------------------------------

    def init_storage(
        self, training_type, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, actions_shape
    ) -> None:
        # The runner passes "saferl"; the reward-side buffers are the "rl" ones.
        self.storage = RolloutStorageWithCosts(
            "rl",
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            actions_shape,
            device=self.device,
            store_next_obs=True,
            num_costs=self.num_costs,
        )

    def act(self, obs: torch.Tensor, critic_obs: torch.Tensor) -> torch.Tensor:
        action = super().act(obs, critic_obs)
        # Q_c at the executed action, for calibration logging only (like REPPO's stored values).
        self.transition.cost_values = self.policy.evaluate_cost_q(
            self.transition.privileged_observations, action, normalized=True
        ).detach()
        return action

    def process_env_step(
        self,
        rewards: torch.Tensor,
        costs: torch.Tensor,
        dones: torch.Tensor,
        infos: dict,
        next_obs: torch.Tensor | None = None,
        next_critic_obs: torch.Tensor | None = None,
    ) -> None:
        if next_obs is None:
            raise ValueError("SafeREPPO needs next_obs: the cost bootstrap must use the reward target's a'")
        costs = costs.to(self.device).float().reshape(rewards.shape[0], -1)
        if costs.shape[1] != self.num_costs:
            raise ValueError(f"env returned {costs.shape[1]} cost channels for {self.num_costs} cost_limits")
        self.transition.costs = costs * self.cost_scale
        if self.shadow_num_envs > 0:
            self._shadow_cost_sum += costs[: self.shadow_num_envs].sum(dim=0)
            self._shadow_steps += 1
        super().process_env_step(rewards, dones, infos, next_obs=next_obs, next_critic_obs=next_critic_obs)

    def _collect_extra_bootstrap(self, next_critic_obs: torch.Tensor, next_actions: torch.Tensor) -> None:
        self._collect_next_cost_q.append(self.policy.evaluate_cost_q(next_critic_obs, next_actions, normalized=True))

    def compute_cost_returns(self, last_critic_obs: torch.Tensor) -> None:
        """Cost lambda-targets, the reward recursion of ``compute_returns`` with c~ and Q_c'.

        Must run after ``compute_returns`` (the runner's order): that is where
        ``force_last_step_truncated`` edits the shared truncation buffer.
        """
        _ = last_critic_obs
        st = self.storage
        T = st.num_transitions_per_env
        if len(self._collect_next_cost_q) != T:
            raise RuntimeError(f"{len(self._collect_next_cost_q)} cost bootstraps collected for {T} steps")
        with torch.no_grad():
            next_qc = torch.stack(self._collect_next_cost_q)  # [T, N, m]
            self._collect_next_cost_q.clear()
            done = st.dones.float()
            trunc = st.truncated
            bootstrap_mask = torch.maximum((1.0 - done).clamp_min(0.0), trunc)  # [T, N, 1]
            recurr = next_qc[-1]
            for step in reversed(range(T)):
                next_v = next_qc[step]
                blend = torch.where(trunc[step].bool(), next_v, (1.0 - self.lam) * next_v + self.lam * recurr)
                recurr = st.costs[step] + self.gamma * bootstrap_mask[step] * blend
                st.cost_returns[step] = recurr
            self._diagnostics = {**getattr(self, "_diagnostics", {}), **self._cost_diagnostics()}

    def update(self, current_costs: list[float] | None = None, iteration: int | None = None) -> dict[str, float]:
        """``current_costs`` is the runner's measured episodic cost (J_hat, native units)."""
        _ = iteration
        self._current_costs = list(current_costs) if current_costs is not None else None
        self._cost_sums = {"loss": 0.0, "grad_norm": 0.0, "clipped": 0.0, "n": 0.0}
        self._actor_cost_q_sum = torch.zeros(self.num_costs, device=self.device)
        self._actor_cost_q_n = 0
        # PID step first, then the minibatch loop. Without a measurement (the "episodes" signal
        # before any episode has ended) the multipliers hold.
        if self.pid is not None and self._current_costs is not None:
            self.pid.step(self._current_costs)
            self._hinge_slack = torch.tensor(
                [(1.0 - self.gamma) * (1.0 - j / d) for j, d in zip(self._current_costs, self.cost_limits)],
                device=self.device,
                dtype=torch.float32,
            )
        self._hinge_sums = torch.zeros(3, self.num_costs, device=self.device)
        # Flattened here, outside the runner's inference_mode (like REPPO's minibatch buffers).
        self._flat_cost_returns = self.storage.cost_returns.flatten(0, 1)
        metrics = super().update()
        n = max(self._cost_sums["n"], 1.0)
        metrics.update(
            {
                "cost_critic_loss": self._cost_sums["loss"] / n,
                "cost_critic_grad_norm": self._cost_sums["grad_norm"] / n,
                "cost_critic_clip_frac": self._cost_sums["clipped"] / n,
                "lambda_c": sum(self.lambdas),
            }
        )
        if self.pid is not None:
            # E[Q_c] under the updated policy, against cost_q_mean_<i> under the collecting one.
            actor_cost_q = (self._actor_cost_q_sum / max(self._actor_cost_q_n, 1)).tolist()
            for i, terms in enumerate(self.pid.terms):
                metrics[f"lambda_c_{i}"] = self.pid.lambdas[i]
                metrics[f"actor_cost_q_{i}"] = actor_cost_q[i]
                metrics.update({f"pid_{name}_{i}": value for name, value in terms.items()})
                metrics[f"pid_i_active_{i}"] = float(self.pid.integrating[i])
        if self.constraint_mode == "state_hinge":
            active, violation, change = (self._hinge_sums / max(self._actor_cost_q_n, 1)).tolist()
            for i in range(self.num_costs):
                metrics[f"hinge_slack_{i}"] = self._hinge_slack[i].item()
                metrics[f"hinge_active_frac_{i}"] = active[i]
                metrics[f"hinge_violation_{i}"] = violation[i]
                metrics[f"hinge_cost_change_{i}"] = change[i]  # mean over states, before slack and hinge
        for i, d in enumerate(self.cost_limits):
            if self._current_costs is not None:
                metrics[f"J_hat_{i}"] = float(self._current_costs[i])
            metrics[f"cost_limit_{i}"] = d
            metrics[f"pid_setpoint_{i}"] = self.pid_cost_limits[i]
        if self.shadow_num_envs > 0 and self._shadow_steps > 0:
            n_envs = min(self.shadow_num_envs, self.storage.num_envs)
            shadow = self._shadow_cost_sum / float(n_envs * self._shadow_steps) * float(self.max_episode_length)
            for i in range(self.num_costs):
                metrics[f"J_shadow_{i}"] = shadow[i].item()
        self._shadow_cost_sum.zero_()
        self._shadow_steps = 0
        self._flat_cost_returns = None
        self._cost_sums = {}
        return metrics

    # ------------------------------------------------------------------
    # Actor objective
    # ------------------------------------------------------------------

    @property
    def lambdas(self) -> list[float]:
        return list(self.pid.lambdas) if self.pid is not None else [0.0] * self.num_costs

    def _actor_q_objective(
        self,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        q: torch.Tensor,
        new_params: tuple[torch.Tensor, torch.Tensor],
        old_params: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        if self.constraint_mode == "none":
            return q
        if self.constraint_mode == "state_hinge":
            cost_q, change = self._state_cost_change(critic_obs, actions, new_params, old_params)
            cost_term = (change - self._hinge_slack).clamp_min(0.0)
            stats = [(cost_term > 0).float().mean(0), cost_term.detach().mean(0), change.detach().mean(0)]
            self._hinge_sums += torch.stack(stats)
        else:
            cost_q = self.policy.evaluate_cost_q(critic_obs, actions, normalized=True)  # [B, m]
            # detach_actor_cost: same value, no pathwise gradient d Q_c / d a into the actor.
            cost_term = cost_q.detach() if self.detach_actor_cost else cost_q
        self._actor_cost_q_sum += cost_q.detach().mean(dim=0)
        self._actor_cost_q_n += 1
        lam = torch.tensor(self.lambdas, device=q.device, dtype=q.dtype)
        return (q - (lam * cost_term).sum(dim=-1)) / (1.0 + lam.sum())

    def _state_cost_change(
        self,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        new_params: tuple[torch.Tensor, torch.Tensor],
        old_params: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per state [B, m]: mean Q_c under the new policy (with gradient) and its change from pi_k."""
        M, K = self.hinge_num_new_actions, self.hinge_num_old_actions
        mu, sigma = new_params
        old_mu, old_sigma = old_params

        def squash(u: torch.Tensor) -> torch.Tensor:
            return self.policy.squash_unit_action(u) if getattr(self.policy, "squash", "none") == "tanh" else u

        def noise(n: int) -> torch.Tensor:
            return torch.randn((n, *mu.shape), generator=self._hinge_generator, device=mu.device, dtype=mu.dtype)

        if self.hinge_shared_noise:
            eps = eps_old = noise(M)
            new_actions = squash(mu + sigma * eps)
        else:
            # a_1 is the sample the reward term uses.
            new_actions = torch.cat([actions.unsqueeze(0), squash(mu + sigma * noise(M - 1))])
            eps_old = noise(K)
        new_cost = self._mean_cost_q(critic_obs, new_actions)
        with torch.no_grad():
            old_cost = self._mean_cost_q(critic_obs, squash(old_mu + old_sigma * eps_old))
        return new_cost, new_cost - old_cost

    def _mean_cost_q(self, critic_obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Q_c averaged over the leading sample axis of ``actions`` [n, B, A]; returns [B, m]."""
        n, batch = actions.shape[:2]
        obs = critic_obs.unsqueeze(0).expand(n, -1, -1).reshape(n * batch, -1)
        cost_q = self.policy.evaluate_cost_q(obs, actions.reshape(n * batch, -1), normalized=True)
        return cost_q.view(n, batch, -1).mean(dim=0)

    def _set_critic_grad(self, requires_grad: bool) -> None:
        # The actor pass must not leave gradients in the cost critics either.
        super()._set_critic_grad(requires_grad)
        for param in self.policy.cost_critics.parameters():
            param.requires_grad = requires_grad

    # ------------------------------------------------------------------
    # Cost critic update
    # ------------------------------------------------------------------

    def _after_critic_update(
        self, idx: torch.Tensor, critic_obs: torch.Tensor, actions: torch.Tensor, truncated: torch.Tensor
    ) -> None:
        self._update_cost_critic(critic_obs, actions, self._flat_cost_returns[idx], truncated)

    def _update_cost_critic(
        self, critic_obs: torch.Tensor, actions: torch.Tensor, cost_returns: torch.Tensor, truncated: torch.Tensor
    ) -> float:
        """HL-Gauss cross-entropy per cost critic, masked and normalised like the reward critic."""
        mask = (1.0 - truncated.view(-1)).clamp(0.0, 1.0)
        if not self.critic_mask_truncated:
            mask = torch.ones_like(mask)
        denom = mask.sum().clamp_min(1.0) if self.critic_loss_denominator == "mask" else float(mask.numel())
        logits = self.policy.evaluate_cost_q_dist(critic_obs, actions, normalized=True)  # [B, m, atoms]
        loss = torch.zeros((), device=self.device)
        for i, critic in enumerate(self.policy.cost_critics):
            soft = self._hlgauss_embed(cost_returns[:, i], critic.v_min, critic.v_max, critic.num_atoms).detach()
            ce = -(soft * F.log_softmax(logits[:, i], dim=-1)).sum(-1)
            loss = loss + (mask * ce).sum() / denom
        self.cost_critic_optimizer.zero_grad()
        loss.backward()
        grad_norm = float(nn.utils.clip_grad_norm_(self.policy.cost_critics.parameters(), self.max_grad_norm))
        self.cost_critic_optimizer.step()
        self._last_cost_critic_grad_norm = grad_norm
        sums = self._cost_sums
        if sums:
            sums["loss"] += loss.item()
            sums["grad_norm"] += grad_norm
            sums["clipped"] += float(grad_norm > self.max_grad_norm)
            sums["n"] += 1.0
        return loss.item()

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def _cost_diagnostics(self) -> dict[str, float]:
        st = self.storage
        out: dict[str, float] = {}
        q = st.cost_values.flatten(0, 1)  # [B, m], Q_c(s_t, a_t) at collection
        g = st.cost_returns.flatten(0, 1)  # [B, m], lambda-targets
        resid = q - g
        spread = self._within_state_spread()
        for i, (critic, d) in enumerate(zip(self.policy.cost_critics, self.cost_limits)):
            out[f"cost_returns_mean_{i}"] = g[:, i].mean().item()
            out[f"cost_returns_max_{i}"] = g[:, i].max().item()
            out[f"cost_q_mean_{i}"] = q[:, i].mean().item()
            out[f"cost_q_bias_{i}"] = resid[:, i].mean().item()
            # Spread of the critic's error against its own targets: the noise floor that the
            # within-state spread below has to clear for a multiplier to have anything to act on.
            out[f"cost_q_resid_std_{i}"] = resid[:, i].std().item()
            out[f"frac_cost_targets_clipped_{i}"] = (
                ((g[:, i] > critic.v_max) | (g[:, i] < critic.v_min)).float().mean().item()
            )
            # Q_c ~ 1 on budget, so d * E[Q_c] is the critic's episodic-cost reading (native units),
            # to set against the measured J_hat.
            out[f"cost_q_implied_J_{i}"] = d * q[:, i].mean().item()
            out[f"cost_q_within_state_std_{i}"] = spread["within"][i]
            out[f"cost_q_across_state_std_{i}"] = spread["across"][i]
        # States whose mean action sits on the tanh plateau in some dimension: dQ/da vanishes there.
        if getattr(self.policy, "squash", "none") == "tanh":
            out["frac_action_saturated"] = (torch.tanh(st.mu).abs() > 0.99).any(dim=-1).float().mean().item()
        return out

    def _within_state_spread(self) -> dict[str, list[float]]:
        """Std of Q_c over K actions from pi_k at the same state, and across states of their mean.

        Uses the stored (mu, sigma) of the collecting policy and a private generator.
        """
        st = self.storage
        mu = st.mu.flatten(0, 1)
        sigma = st.sigma.flatten(0, 1)
        obs = st.privileged_observations.flatten(0, 1)
        S = min(self.diag_num_states, mu.shape[0])
        idx = torch.randperm(mu.shape[0], generator=self._diag_generator, device=self.device)[:S]
        K = self.diag_num_actions
        eps = torch.randn((K, S, mu.shape[-1]), generator=self._diag_generator, device=self.device)
        u = mu[idx].unsqueeze(0) + sigma[idx].unsqueeze(0) * eps  # [K, S, A]
        a = self.policy.squash_unit_action(u) if getattr(self.policy, "squash", "none") == "tanh" else u
        s = obs[idx].unsqueeze(0).expand(K, -1, -1)
        qc = self.policy.evaluate_cost_q(s.reshape(K * S, -1), a.reshape(K * S, -1), normalized=True).view(K, S, -1)
        within = qc.std(dim=0).mean(dim=0)  # [m]
        across = qc.mean(dim=0).std(dim=0)  # [m]
        return {"within": within.tolist(), "across": across.tolist()}
