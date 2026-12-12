from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from typing import Any

from safe_rl.algorithms.sac import SAC
from safe_rl.models.critic import DuelingQuantileCritic, quantile_huber_loss
from safe_rl.models.safe_sac_actor_critic import SafeSACActorCritic
from safe_rl.utils.torch_utils import resolve_optimizer


def _cost_theta(critic, obs_norm, actions, baseline_actions=None):
    """Quantile locations from a cost critic, passing the dueling baseline only when there is one.

    A plain :class:`QuantileCritic` forward takes two arguments; the dueling one requires three and
    refuses to invent the baseline. This shim keeps the plain call BIT-identical -- same call, same
    signature -- rather than routing it through an optional argument it would have to ignore.
    """
    if baseline_actions is None:
        return critic(obs_norm, actions)
    return critic(obs_norm, actions, baseline_actions)


@torch.no_grad()
def _dueling_cost_diag(critic, obs_norm, actions, baseline, scale=1.0, target_value=None) -> dict[str, float]:
    """Diagnostics for a dueling cost critic. ``{}`` for a plain one, so callers need no branch.

    Every scalar is packed into ONE tensor and pulled across in a single ``.tolist()``. That is not
    tidiness: each ``float(cuda_tensor)`` is a forced device sync, and this runs on every
    cost-critic update -- 32 per iteration at the shipped settings. Ten separate ``float()`` calls
    measured a 2.2x slowdown of the whole learning loop while the underlying compute was only
    +13%. `cvpo_per_state.py` packs 53 keys the same way for the same reason. Callers should also
    gate it on an interval; see ``cost_dueling_diag_interval``.

    What each key is FOR -- these are the numbers that decide whether the arm worked:

    * ``v_mean`` / ``v_std_s`` -- is the value stream actually absorbing the level? If ``v_mean``
      sits near zero while the advantage carries the cost, the mean-subtraction is not working and
      that is an implementation bug, not a result.
    * ``adv_std_a`` -- THE metric. The across-action spread of ``A_c`` on the training gauge. The
      whole arm is the question of whether this holds flat where ``estep_std_qc`` decayed 3.5x.
    * ``adv_gauge`` -- ``mean_k A``. Nothing in the loss pins it (adding a per-state constant to
      ``A`` leaves ``Q`` invariant) and ``weight_decay`` is 0, so nothing shrinks it either.
      Monotone drift here means the two streams are trading level and the split is not holding.
    * ``adv_baseline_se`` -- the Monte-Carlo error of the centering, ``std_k(A)/sqrt(K)``. It
      perturbs the target distribution's SHAPE, per quantile index, not merely its level. Compare
      against ``critic_cost_spread``: if it approaches it, K is too small.
    * ``adv_dead_frac`` -- ``A_c`` carries no squash and therefore has no floor, so the failure to
      watch for is collapse to a CONSTANT, not saturation at a bound.
    * ``adv_target_corr`` -- a BATCH correlation between ``A_c(s,a)`` and the target's advantage,
      not an across-action one. The across-action version needs one successor per candidate action,
      and replay stores exactly one successor per stored action; it is only measurable offline, by
      branching the simulator. Do not read this as if it were that.
    """
    if not isinstance(critic, DuelingQuantileCritic):
        return {}
    k = baseline.shape[-2]
    v = critic.state_value(obs_norm)  # [B, Nq]
    a_at = critic.advantage(obs_norm, actions)  # [B, Nq]
    obs_k = obs_norm.unsqueeze(-2).expand(*obs_norm.shape[:-1], k, obs_norm.shape[-1])
    a_k = critic.advantage(obs_k, baseline)  # [B, K, Nq]
    a_bar = a_k.mean(dim=-2)  # [B, Nq]
    q_k = (v.unsqueeze(-2) + a_k - a_bar.unsqueeze(-2)).sort(dim=-1).values

    floor = critic.squash_floor()
    nan = torch.tensor(float("nan"), device=v.device, dtype=v.dtype)

    x = (a_at - a_bar).mean(dim=-1).reshape(-1)
    if target_value is None:
        corr = nan
    else:
        y = target_value.reshape(-1) - critic.get_value(v).reshape(-1)
        sx, sy = x.std(unbiased=False), y.std(unbiased=False)
        corr = ((x - x.mean()) * (y - y.mean())).mean() / (sx * sy) if x.numel() > 1 else nan

    keys = (
        "critic_cost_v_mean",
        "critic_cost_v_std_s",
        "critic_cost_v_spread",
        "critic_cost_v_floor_frac",
        "critic_cost_adv_std_a",
        "critic_cost_q_std_a",
        "critic_cost_adv_gauge",
        "critic_cost_adv_baseline_se",
        "critic_cost_adv_dead_frac",
        "critic_cost_adv_target_corr",
    )
    packed = torch.stack(
        [
            v.mean(),
            critic.get_value(v).std(),
            critic.spread(v).mean(),
            nan if floor != floor else (v <= floor + 1e-3).to(v.dtype).mean(),
            a_k.mean(dim=-1).std(dim=-1).mean(),
            q_k.mean(dim=-1).std(dim=-1).mean(),
            a_bar.mean(),
            a_k.std(dim=-2).mean() / math.sqrt(k),
            ((a_at - a_bar).abs() < 1e-3 * max(scale, 1e-12)).to(v.dtype).mean(),
            corr,
        ]
    )
    return dict(zip(keys, packed.tolist()))  # ONE device sync for all ten


class SafeSAC(SAC):
    """Safe Soft Actor-Critic with PID Lagrangian constraint handling.

    Extends :class:`SAC` and inherits all non-safety mechanics verbatim — the
    replay buffer (including in-buffer n-step returns), the twin reward-critic
    update, the bootstrap channel, entropy auto-tuning and the optimizer factory
    — so the reward path cannot drift from plain SAC / MPO. On top of that it
    adds only the safety layer:

    - Cost Q-network(s) for constraint estimation (costs are n-step aggregated
      in the buffer exactly like rewards)
    - PID controller for adaptive Lagrangian multiplier updates
    - Safety-augmented actor objective: maximize ``Q_r - α·log π - λ·Q_c``

    References:
    - SAC: https://arxiv.org/abs/1801.01290
    - Safe RL with PID Lagrangian: https://arxiv.org/abs/2007.03964
    """

    policy: SafeSACActorCritic
    """The actor critic module."""

    _extra_critic_keys = ("cost_critic",)

    def __init__(
        self,
        policy: SafeSACActorCritic,
        cost_critic_lr: float = 3e-4,
        cost_limits: list[float] | None = None,
        lagrangian_pid: tuple[float, float, float] = (0.1, 0.01, 0.01),  # (Kp, Ki, Kd)
        pid_delta_p_ema_alpha: float = 0.95,
        pid_delta_d_ema_alpha: float = 0.95,
        pid_d_delay: int = 10,
        lambda_init: list[float] | None = None,
        lambda_max: float = 100.0,
        pid_i_max: float | None = None,
        sum_norm: bool = True,
        diff_norm: bool = False,
        optimizer: str = "adam",
        weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.999),
        cost_loss_scale_norm: bool = False,  # scale-free quantile cost loss (see _update_cost_critic_quantile)
        cost_loss_scale_momentum: float = 0.99,
        cost_critic_updates_per_step: int = 1,
        cost_dueling_baseline_k: int = 8,
        cost_dueling_baseline_actor: str = "target",
        cost_dueling_diag_interval: int = 32,
        device: str = "cpu",
        **kwargs,
    ):
        """Initialize Safe SAC algorithm.

        All non-safety arguments (``actor_lr``, ``critic_lr``, ``alpha_lr``,
        ``gamma``, ``tau``, ``alpha``, ``auto_entropy_tuning``, ``target_entropy``,
        ``batch_size``, ``num_updates_per_step``, ``policy_frequency``,
        ``max_grad_norm``, ``n_step``, ``multi_gpu_cfg``, ...) are forwarded to
        :class:`SAC` via ``**kwargs``.

        Args:
            policy: SafeSACActorCritic module.
            cost_critic_lr: Learning rate for the cost critics.
            cost_limits: Cost limits for each constraint (required).
            lagrangian_pid: PID gains (Kp, Ki, Kd) for Lagrangian multiplier updates.
            pid_delta_p_ema_alpha: EMA alpha for proportional term smoothing.
            pid_delta_d_ema_alpha: EMA alpha for derivative term smoothing.
            pid_d_delay: Delay steps for derivative calculation.
            lambda_init: Initial Lagrangian multipliers.
            lambda_max: Maximum Lagrangian multiplier value.
            pid_i_max: Cap on the PID integral term (anti-windup); defaults to lambda_max / 2. With
                small kp/kd the integral is lambda itself, so this default caps lambda at half its max.
            sum_norm: Divide the actor's Lagrangian ``Q_r - Σλ·Q_c`` by ``1 + Σλ`` (as PPOL_PID does).
            diff_norm: Apply diff normalization (clips to [0, 1]).
            optimizer: Optimizer name ("adam" or "adamw"), also used for the cost critics.
            weight_decay: Weight decay for the actor/critic/cost-critic optimizers.
            betas: Adam/AdamW beta coefficients.
            device: Device to run on.
        """
        if cost_limits is None:
            raise ValueError("cost_limits must be provided for Safe SAC")

        super().__init__(policy, optimizer=optimizer, weight_decay=weight_decay, betas=betas, device=device, **kwargs)

        self.cost_limits = cost_limits
        self.num_costs = len(cost_limits)
        # Hazard-stratified replay diagnostics, refreshed each cost-critic update.
        self._last_replay_info: dict[str, float] = {}
        # Cost-critic representation diagnostics (mean Q_c, zero-mass fraction, q90-q10
        # spread), refreshed each cost-critic update. Empty for a scalar cost critic, which
        # has no distribution to describe.
        self._last_cost_critic_diag: dict[str, float] = {}
        if hasattr(policy, "num_costs") and policy.num_costs != self.num_costs:
            print(f"WARNING: Policy num_costs ({policy.num_costs}) doesn't match cost_limits ({self.num_costs})")

        self.kp, self.ki, self.kd = lagrangian_pid
        self.lambda_max = lambda_max
        self.sum_norm = sum_norm
        self.diff_norm = diff_norm
        self.pid_delta_p_ema_alpha = pid_delta_p_ema_alpha
        self.pid_delta_d_ema_alpha = pid_delta_d_ema_alpha
        self.pid_d_delay = pid_d_delay
        # Anti-windup: cap the integral term (default 50% of lambda_max).
        self.pid_i_max = lambda_max * 0.5 if pid_i_max is None else float(pid_i_max)

        if lambda_init is None:
            self.lambdas = [0.001] * self.num_costs
        elif len(lambda_init) == 1 and self.num_costs > 1:
            self.lambdas = list(lambda_init) * self.num_costs
        else:
            self.lambdas = list(lambda_init)

        self.pid_i = [self.lambdas[i] for i in range(self.num_costs)]
        self.delta_p = [0.0] * self.num_costs
        self.cost_ema = [0.0] * self.num_costs
        self.cost_delay_queue: list[deque] = [deque([0.0], maxlen=pid_d_delay) for _ in range(self.num_costs)]

        print(f"Safe SAC initialized with {self.num_costs} cost constraints")
        print(f"PID gains: Kp={self.kp}, Ki={self.ki}, Kd={self.kd}")
        print(f"Cost limits: {self.cost_limits}")
        print(f"Initial lambdas: {self.lambdas}")
        print(f"Lambda max: {self.lambda_max}, sum_norm: {self.sum_norm}, diff_norm: {self.diff_norm}")

        optimizer_cls = resolve_optimizer(optimizer)
        cost_critic_params = []
        for critic in policy.cost_critics:
            cost_critic_params.extend(list(critic.parameters()))
        # Cost-critic gradient steps per actor step. 1 (default) is the historical behaviour:
        # one cost-critic update per reward-critic update per actor update. Raising it gives the
        # cost critic more gradient steps -- each on its OWN fresh batch -- against an unchanged
        # actor and reward critic, which is the only way to test critic lag without also changing
        # the policy's update rate.
        self.cost_critic_updates_per_step = max(1, int(cost_critic_updates_per_step))
        self.cost_loss_scale_norm = bool(cost_loss_scale_norm)
        self.cost_loss_scale_momentum = float(cost_loss_scale_momentum)
        self._cost_scale_ema: float | None = None  # running scale of the cost-critic targets

        # -- Dueling cost critic. Inert unless `policy.is_dueling_cost_critic`; see
        # `_cost_baseline_actions` for why the actor identity is not a free choice.
        if cost_dueling_baseline_actor not in ("target", "current"):
            raise ValueError(
                f"cost_dueling_baseline_actor must be 'target' or 'current', got {cost_dueling_baseline_actor!r}"
            )
        if int(cost_dueling_baseline_k) < 1:
            raise ValueError(f"cost_dueling_baseline_k must be >= 1, got {cost_dueling_baseline_k}")
        self.cost_dueling_baseline_k = int(cost_dueling_baseline_k)
        self.cost_dueling_baseline_actor = str(cost_dueling_baseline_actor)
        # The dueling diagnostics cost an extra advantage-net pass AND a device sync, on a method
        # that runs `cost_critic_updates_per_step * num_updates_per_step * num_steps_per_env`
        # times per iteration (32 at the shipped settings). Every-update was measured at a 2.2x
        # slowdown of the learning loop; the default here is ~once per iteration, which is already
        # far finer than the `log_interval: 100` these values are read at.
        self.cost_dueling_diag_interval = max(1, int(cost_dueling_diag_interval))
        self._cost_dueling_diag_count = 0
        # Cached, not recomputed every update: `_last_cost_critic_diag` is REASSIGNED on each
        # cost-critic update, so a merged-in dict would vanish from every non-firing update and
        # the keys would be missing from most log lines. Held separately and merged back in.
        self._last_dueling_diag: dict[str, float] = {}

        self.cost_critic_optimizer = optimizer_cls(
            cost_critic_params, lr=cost_critic_lr, weight_decay=weight_decay, betas=betas
        )

    def store_transition(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        next_obs: torch.Tensor,
        cost: torch.Tensor | None = None,
        critic_obs: torch.Tensor | None = None,
        next_critic_obs: torch.Tensor | None = None,
        bootstrap: torch.Tensor | None = None,
        behavior_log_prob: torch.Tensor | None = None,
        policy_version: torch.Tensor | None = None,
    ) -> None:
        """Store a transition in the replay buffer, including its cost.

        Args:
            obs: Current observations.
            action: Actions taken.
            reward: Rewards received.
            done: Done flags (truthful episode end when the bootstrap channel is used).
            next_obs: Next observations.
            cost: Costs received; zeros are stored when absent.
            critic_obs: Optional critic observations.
            next_critic_obs: Optional next critic observations.
            bootstrap: Optional timeout flag (1 = truncation) for the bootstrap channel.
            behavior_log_prob: Optional ``log pi_behavior(a|s)`` of the stored action at
                collection time (off-policy mismatch diagnostic; runner flag
                ``store_behavior_logprob``).
            policy_version: Optional collection-time policy stamp (learning iteration).
        """
        if self.storage is None:
            raise RuntimeError("Storage not initialized. Call init_storage() first.")

        extras = {}
        if cost is not None:
            cost = self._format_costs_tensor(cost)
        else:
            cost = torch.zeros(obs.shape[0], self.num_costs, device=self.device)
        extras["costs"] = cost
        if critic_obs is not None:
            extras["critic_observations"] = critic_obs
        if next_critic_obs is not None:
            extras["next_critic_observations"] = next_critic_obs
        if bootstrap is not None:
            extras["bootstrap"] = bootstrap.view(-1, 1) if bootstrap.dim() == 1 else bootstrap
        if behavior_log_prob is not None:
            extras["behavior_log_prob"] = behavior_log_prob.view(-1, 1)
        if policy_version is not None:
            extras["policy_version"] = policy_version.view(-1, 1)
        self.storage.add(obs, action, reward, done, next_obs, **extras)

    def _format_costs_tensor(self, costs: torch.Tensor) -> torch.Tensor:
        """Format costs tensor to have shape (batch_size, num_costs)."""
        if isinstance(costs, list):
            return torch.stack([cost.clone() for cost in costs], dim=1)

        if costs.dim() == 1:
            if self.num_costs == 1:
                return costs.unsqueeze(1).clone()
            else:
                return costs.unsqueeze(1).expand(-1, self.num_costs).clone()

        return costs.clone()

    def update_lagrangian_multipliers(self, current_costs: list[float]) -> None:
        """Update Lagrangian multipliers using PID controller.

        Based on: "Responsive Safety in Reinforcement Learning by PID Lagrangian Methods"
        https://arxiv.org/abs/2007.03964

        Args:
            current_costs: Current mean episode costs for each constraint.
        """
        for cost_idx in range(self.num_costs):
            current_cost = float(current_costs[cost_idx])
            cost_limit = self.cost_limits[cost_idx]

            # Positive delta means constraint violation.
            delta = current_cost - cost_limit

            # Integral term with anti-windup.
            self.pid_i[cost_idx] = max(0.0, self.pid_i[cost_idx] + delta * self.ki)
            if self.diff_norm:
                self.pid_i[cost_idx] = max(0.0, min(1.0, self.pid_i[cost_idx]))
            else:
                self.pid_i[cost_idx] = min(self.pid_i[cost_idx], self.pid_i_max)

            # Proportional term with EMA smoothing.
            alpha_p = self.pid_delta_p_ema_alpha
            self.delta_p[cost_idx] = alpha_p * self.delta_p[cost_idx] + (1 - alpha_p) * delta

            # Derivative term with EMA smoothing and delay.
            alpha_d = self.pid_delta_d_ema_alpha
            self.cost_ema[cost_idx] = alpha_d * self.cost_ema[cost_idx] + (1 - alpha_d) * current_cost
            if len(self.cost_delay_queue[cost_idx]) > 0:
                pid_d = max(0.0, self.cost_ema[cost_idx] - self.cost_delay_queue[cost_idx][0])
            else:
                pid_d = 0.0

            pid_output = self.kp * self.delta_p[cost_idx] + self.pid_i[cost_idx] + self.kd * pid_d
            self.lambdas[cost_idx] = max(0.0, pid_output)
            if self.diff_norm:
                self.lambdas[cost_idx] = min(1.0, self.lambdas[cost_idx])
            else:
                self.lambdas[cost_idx] = min(self.lambdas[cost_idx], self.lambda_max)

            self.cost_delay_queue[cost_idx].append(self.cost_ema[cost_idx])

    def update(
        self,
        current_costs: list[float] | None = None,
        obs_normalizer=None,
        critic_obs_normalizer=None,
        reward_normalizer=None,
    ) -> dict[str, float]:
        """Perform Safe SAC update step.

        Updates the PID Lagrangian multipliers (if ``current_costs`` is given),
        then delegates the gradient updates to :meth:`SAC.update`; the cost
        critics are trained inside that loop via :meth:`_update_extra_critics`.

        Args:
            current_costs: Current mean episode costs for the Lagrangian update.
                If None, the PID update is skipped.
            obs_normalizer: Optional normalizer for actor observations.
            critic_obs_normalizer: Optional normalizer for critic observations.
            reward_normalizer: Optional normalizer for rewards.

        Returns:
            Dictionary containing loss values for logging (includes ``cost_critic``).
        """
        if current_costs is not None:
            self.update_lagrangian_multipliers(current_costs)

        return super().update(
            obs_normalizer=obs_normalizer,
            critic_obs_normalizer=critic_obs_normalizer,
            reward_normalizer=reward_normalizer,
        )

    def _update_extra_critics(
        self,
        batch: dict[str, torch.Tensor],
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        dones: torch.Tensor,
        next_obs: torch.Tensor,
        next_critic_obs: torch.Tensor,
        bootstrap: torch.Tensor | None = None,
        effective_n_steps: torch.Tensor | None = None,
        obs_normalizer=None,
        critic_obs_normalizer=None,
    ) -> dict[str, float]:
        """Train the cost critics inside SAC's update loop (see :meth:`SAC.update`).

        With ``hazard_fraction > 0`` the cost critic trains on its OWN hazard-stratified
        batch, drawn from the same storage. The batch this hook is handed stays uniform
        and continues to feed the reward critic, the CVPO E-step, the eta dual, the
        lambda controller and the M-step -- all of which take plain means over the
        sampled states and would be biased by a stratified batch.
        """
        losses: list[float] = []
        for rep in range(self.cost_critic_updates_per_step):
            if rep > 0:
                # Every extra pass draws its own batch: the point of a higher ratio is more
                # independent data per actor step, not more passes over the same one. The reward
                # critic and the actor do NOT see these batches, so their update count is unchanged.
                batch = self.storage.sample(self.batch_size)
                obs = batch["observations"]
                critic_obs = batch.get("critic_observations", obs)
                actions = batch["actions"]
                dones = batch["dones"]
                next_obs = batch["next_observations"]
                next_critic_obs = batch.get("next_critic_observations", next_obs)
                bootstrap = batch.get("bootstrap")
                effective_n_steps = batch.get("effective_n_steps")
                obs, critic_obs, next_obs, next_critic_obs = self._normalize_obs_tensors(
                    obs, critic_obs, next_obs, next_critic_obs, obs_normalizer, critic_obs_normalizer
                )
            losses.append(
                self._one_cost_critic_update(
                    batch,
                    obs,
                    critic_obs,
                    actions,
                    dones,
                    next_obs,
                    next_critic_obs,
                    bootstrap,
                    effective_n_steps,
                    obs_normalizer,
                    critic_obs_normalizer,
                )
            )
        return {"cost_critic": sum(losses) / len(losses)}

    def _one_cost_critic_update(
        self,
        batch: dict[str, torch.Tensor],
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        dones: torch.Tensor,
        next_obs: torch.Tensor,
        next_critic_obs: torch.Tensor,
        bootstrap: torch.Tensor | None = None,
        effective_n_steps: torch.Tensor | None = None,
        obs_normalizer=None,
        critic_obs_normalizer=None,
    ) -> float:
        """One cost-critic gradient step. Split out of :meth:`_update_extra_critics` so the
        update can be repeated ``cost_critic_updates_per_step`` times without duplicating the
        hazard-stratified sampling or the TD(lambda) window plumbing."""
        cost_is_weights = None
        if self.hazard_fraction > 0.0 and self.storage is not None:
            cost_batch = self.storage.sample(self.batch_size, stratified=True)
            costs = cost_batch.get("costs")
            obs = cost_batch["observations"]
            critic_obs = cost_batch.get("critic_observations", obs)
            actions = cost_batch["actions"]
            dones = cost_batch["dones"]
            next_obs = cost_batch["next_observations"]
            next_critic_obs = cost_batch.get("next_critic_observations", next_obs)
            bootstrap = cost_batch.get("bootstrap")
            effective_n_steps = cost_batch.get("effective_n_steps")
            obs, critic_obs, next_obs, next_critic_obs = self._normalize_obs_tensors(
                obs, critic_obs, next_obs, next_critic_obs, obs_normalizer, critic_obs_normalizer
            )
            cost_is_weights = cost_batch["cost_is_weights"]
            # Exact stratum composition from the sampler itself. Recomputing it from the
            # sampled costs would be wrong under n_step > 1, where a safe-stratum start
            # can still carry a positive aggregated cost from later in its window.
            self._last_replay_info = dict(self.storage.last_stratified_info)
        else:
            costs = batch.get("costs")

        if costs is None:
            costs = torch.zeros(actions.shape[0], self.num_costs, device=self.device)
        # TD(lambda) cost window, present only when ReplayStorage was given `cost_n_step`.
        # Forwarded as **extras so no existing algorithm's signature changes.
        src = cost_batch if self.hazard_fraction > 0.0 else batch
        window_keys = (
            "cost_window_returns",
            "cost_window_next_obs",
            "cost_window_mask",
            # Diagnostic extras (present only with ReplayStorage(cost_window_extras=True)).
            "cost_window_actions",
            "cost_window_obs",
            "cost_window_alive",
            "cost_window_age",
            "cost_window_blp",
            "cost_window_version",
        )
        window = {k: src[k] for k in window_keys if k in src}
        return self._update_cost_critic(
            obs,
            critic_obs,
            actions,
            costs,
            dones,
            next_obs,
            next_critic_obs,
            bootstrap=bootstrap,
            effective_n_steps=effective_n_steps,
            cost_is_weights=cost_is_weights,
            **window,
        )

    def _update_cost_critic(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        costs: torch.Tensor,
        dones: torch.Tensor,
        next_obs: torch.Tensor,
        next_critic_obs: torch.Tensor,
        bootstrap: torch.Tensor | None = None,
        effective_n_steps: torch.Tensor | None = None,
        cost_is_weights: torch.Tensor | None = None,
        # TD(lambda) cost window (FH-DCMPO only). Accepted here so the dispatcher can forward
        # it to a subclass that wants it; the scalar and categorical paths simply ignore it.
        **window_extras: torch.Tensor,
    ) -> float:
        """Update cost Q-networks.

        Args:
            obs: Current actor observations (for sampling next actions).
            critic_obs: Current critic observations (for cost Q-value evaluation).
            actions: Actions taken.
            costs: Costs received [batch_size, num_costs] (n-step aggregated when
                sampled with n_step > 1, mirroring the reward channel).
            dones: Done flags.
            next_obs: Next actor observations.
            next_critic_obs: Next critic observations.
            bootstrap: Optional timeout flag for the bootstrap mask.
            effective_n_steps: Optional per-sample n-step horizon for the discount.
            cost_is_weights: Optional per-transition importance weights [batch_size, 1]
                from hazard-stratified replay. ``None`` reduces to the plain unweighted
                mean, which is arithmetically identical to the previous ``F.mse_loss``.
                These weights must reach NO other loss.

        Returns:
            Cost critic loss value.
        """
        if getattr(self.policy, "is_quantile_cost_critic", False):
            return self._update_cost_critic_quantile(
                obs,
                critic_obs,
                actions,
                costs,
                dones,
                next_obs,
                next_critic_obs,
                bootstrap=bootstrap,
                effective_n_steps=effective_n_steps,
                cost_is_weights=cost_is_weights,
                **window_extras,
            )

        if getattr(self.policy, "is_distributional_cost_critic", False):
            return self._update_cost_critic_distributional(
                obs,
                critic_obs,
                actions,
                costs,
                dones,
                next_obs,
                next_critic_obs,
                bootstrap=bootstrap,
                effective_n_steps=effective_n_steps,
                cost_is_weights=cost_is_weights,
            )

        with torch.no_grad():
            next_actions, _ = self.policy.sample_with_log_prob(next_obs)
            cost_q_target = self.policy.evaluate_cost_q_target(next_critic_obs, next_actions)

            # Cost Bellman backup: Q_c_target = c + γ^n * mask * Q_c_target.
            # No entropy term for cost critics.
            mask = self._cost_bootstrap_mask(dones, bootstrap)
            discount = self._cost_bootstrap_discount(effective_n_steps)
            target_cost_q = costs + discount * mask * cost_q_target

        cost_q = self.policy.evaluate_cost_q(critic_obs, actions)
        # Per-transition Bellman error so hazard-stratified replay can reweight it.
        cost_td_error = cost_q - target_cost_q  # [batch, num_costs]
        per_sample_cost_loss = cost_td_error.pow(2)
        if cost_is_weights is None:
            cost_critic_loss = per_sample_cost_loss.mean()  # == F.mse_loss, exactly
        else:
            # view(-1, 1) is the explicit guard against a [batch]-shaped weight
            # broadcasting into a [batch, batch] matrix. One weight per transition,
            # applied to every constraint before reducing.
            weights = cost_is_weights.view(-1, 1)
            cost_critic_loss = (weights * per_sample_cost_loss).mean()

        self.cost_critic_optimizer.zero_grad()
        cost_critic_loss.backward()
        cost_critic_params = []
        for critic in self.policy.cost_critics:
            cost_critic_params.extend(list(critic.parameters()))
        nn.utils.clip_grad_norm_(cost_critic_params, self.max_grad_norm)
        self.cost_critic_optimizer.step()

        return cost_critic_loss.item()

    def _update_cost_critic_distributional(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        costs: torch.Tensor,
        dones: torch.Tensor,
        next_obs: torch.Tensor,
        next_critic_obs: torch.Tensor,
        bootstrap: torch.Tensor | None = None,
        effective_n_steps: torch.Tensor | None = None,
        cost_is_weights: torch.Tensor | None = None,
    ) -> float:
        """Categorical (C51) cost-critic update.

        Mirrors :meth:`SAC._update_critic_distributional` with two differences: no entropy
        term (cost carries no entropy bonus) and no min-over-twins pessimism (understating
        cost is the unsafe direction, and the cost channel uses a single critic by default).
        """
        costs = costs.squeeze(-1)  # [batch, 1] -> [batch]; distributional cost critic is single-constraint
        bootstrap_mask = self._cost_bootstrap_mask(dones, bootstrap).squeeze(-1)
        discount = self._cost_bootstrap_discount(effective_n_steps)
        if isinstance(discount, torch.Tensor):
            discount = discount.reshape(-1)

        with torch.no_grad():
            next_actions, _ = self.policy.sample_with_log_prob(next_obs)
            next_obs_norm = self.policy.critic_obs_normalizer(next_critic_obs)
            target_dists = []
            for target in self.policy.cost_critic_targets:
                dist = target.get_dist(target(next_obs_norm, next_actions))
                target_dists.append(
                    target.project(next_dist=dist, rewards=costs, bootstrap=bootstrap_mask, discount=discount)
                )

        obs_normalized = self.policy.critic_obs_normalizer(critic_obs)
        # Per-transition weights from hazard-stratified replay; [batch] to match the
        # per-sample cross-entropy, and 1.0 when stratification is off.
        weights = 1.0 if cost_is_weights is None else cost_is_weights.view(-1)
        cost_critic_loss = 0.0
        for i, (critic, target_dist) in enumerate(zip(self.policy.cost_critics, target_dists)):
            logits = critic(obs_normalized, actions)
            per_sample_cost_loss = -torch.sum(target_dist * F.log_softmax(logits, dim=-1), dim=-1)
            cost_critic_loss = cost_critic_loss + (weights * per_sample_cost_loss).mean()
            # Same three diagnostics as the quantile path, read off the categorical
            # representation so the two arms are directly comparable. Read-only under
            # no_grad: no parameter, optimizer or RNG state is touched.
            if i == 0:
                with torch.no_grad():
                    pred_dist = critic.get_dist(logits)
                    zero_mask = (critic.q_support < 0.05).to(pred_dist.dtype)
                    self._last_cost_critic_diag = {
                        "critic_cost_mean_Q": float(critic.get_value(pred_dist).mean()),
                        "critic_cost_zero_frac": float((pred_dist * zero_mask).sum(dim=-1).mean()),
                        "critic_cost_spread": float(
                            (critic.get_quantile(pred_dist, 0.9) - critic.get_quantile(pred_dist, 0.1)).mean()
                        ),
                    }
            # Feed the CVaR recalibration buffer (CVPO item 2): the PIT of the predicted
            # distribution evaluated at the realized n-step cost target. Entirely inert
            # unless a recalibrator exists, i.e. unless recalibrate_cvar is on.
            if i == 0 and getattr(self, "_recalibrator", None) is not None:
                with torch.no_grad():
                    tgt = self.policy.cost_critic_targets[0]
                    next_q = tgt.get_value(tgt.get_dist(tgt(next_obs_norm, next_actions)))
                    realized = costs + discount * bootstrap_mask * next_q
                    self._record_pit(critic.get_dist(logits), realized, critic)

        self.cost_critic_optimizer.zero_grad()
        cost_critic_loss.backward()
        cost_critic_params = []
        for critic in self.policy.cost_critics:
            cost_critic_params.extend(list(critic.parameters()))
        nn.utils.clip_grad_norm_(cost_critic_params, self.max_grad_norm)
        self.cost_critic_optimizer.step()

        return cost_critic_loss.item()

    def _cost_loss_scale(self, target_theta: torch.Tensor) -> float:
        """Running scale of the cost-critic targets, used to make the quantile loss scale-free.

        EMA of the batch standard deviation, detached and floored. Measured offline on frozen
        checkpoints: SD of discounted cost-to-go is 4.52 (PointGoal1) / 5.11 (CarGoal1), and
        normalising by it takes the clipped-gradient fraction from 0.54-0.61 down to ~0.15.
        A float (not a tensor) so it can never carry gradient into the target.
        """
        with torch.no_grad():
            batch = float(target_theta.std().item())
        if not (batch == batch) or batch in (float("inf"), float("-inf")) or batch <= 0.0:
            return max(self._cost_scale_ema or 1.0, 1e-3)
        m = self.cost_loss_scale_momentum
        self._cost_scale_ema = batch if self._cost_scale_ema is None else m * self._cost_scale_ema + (1 - m) * batch
        return max(self._cost_scale_ema, 1e-3)

    def _cost_bootstrap_mask(self, dones: torch.Tensor, bootstrap: torch.Tensor | None) -> torch.Tensor:
        """Bootstrap mask for the **cost** channel.

        Delegates to the shared :meth:`SAC._bootstrap_mask`, so behaviour is unchanged for every
        existing algorithm. Separate hook because the two channels disagree about what an episode
        boundary *is*: for an infinite-horizon discounted objective a time-limit truncation is an
        artifact of the simulator and you should keep bootstrapping through it, whereas for a
        finite-horizon objective the boundary is real and the value past it is zero by definition.
        FH-DCMPO overrides this.
        """
        return self._bootstrap_mask(dones, bootstrap)

    def _cost_bootstrap_discount(self, effective_n_steps: torch.Tensor | None) -> torch.Tensor | float:
        """Discount at the bootstrap step for the **cost** channel.

        Delegates to the shared :meth:`SAC._bootstrap_discount`, so behaviour is unchanged for
        every existing algorithm. It exists as a separate hook because the reward and cost
        channels do not have to share a discount: FH-DCMPO's cost critic is undiscounted
        (``gamma_c = 1``) because the benchmark constrains an *undiscounted episodic* cost sum,
        while its reward critic stays at ``gamma = 0.99``. Overriding this one method is the whole
        change on the critic side.
        """
        return self._bootstrap_discount(effective_n_steps)

    @property
    def cost_critic_is_dueling(self) -> bool:
        """Whether the cost critic needs baseline actions. Every new sampling site is gated on
        this -- an unguarded draw would consume RNG on the plain arms too, shifting every
        downstream sample and moving `tests/smoke_baseline.json` for arms that never asked for
        this feature."""
        return bool(getattr(self.policy, "is_dueling_cost_critic", False))

    def _want_dueling_diag(self) -> bool:
        """Tick the dueling-diagnostic interval. See `cost_dueling_diag_interval`."""
        if not self.cost_critic_is_dueling:
            return False
        run = self._cost_dueling_diag_count % self.cost_dueling_diag_interval == 0
        self._cost_dueling_diag_count += 1
        return run

    def _cost_baseline_actions(self, raw_obs: torch.Tensor, k: int | None = None) -> torch.Tensor | None:
        """``[N, K, A]`` baseline actions defining the dueling advantage gauge, or None when off.

        Drawn from ``actor_target`` when one exists (MPO and everything above it), because the
        gauge must be the SAME on both sides of the Bellman equation. If the target used one policy
        and the online forward another, the residual would carry a spurious
        ``E_{pi_a}[A] - E_{pi_b}[A]`` term that the value stream is then forced to absorb -- a
        moving offset injected straight into the level, which is exactly the failure the dueling
        split exists to prevent. ``actor_target`` is Polyak-averaged (smooth), is already the
        E-step's trust-region anchor, and is the distribution the E-step's own candidates come
        from, so it is the only policy that is simultaneously stable, shared and consistent.

        NOT ``cost_boot_actor``: that EMA is an arm-specific choice about the bootstrap ACTION and
        keeping the gauge independent of it is what stops this arm confounding the dueling split
        with a bootstrap-policy change.
        """
        if not self.cost_critic_is_dueling:
            return None
        actor = self.policy.actor
        if self.cost_dueling_baseline_actor == "target":
            actor = getattr(self, "actor_target", None) or self.policy.actor
        return self.policy.cost_baseline_actions(raw_obs, k or self.cost_dueling_baseline_k, actor=actor)

    def _update_cost_critic_quantile(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        costs: torch.Tensor,
        dones: torch.Tensor,
        next_obs: torch.Tensor,
        next_critic_obs: torch.Tensor,
        bootstrap: torch.Tensor | None = None,
        effective_n_steps: torch.Tensor | None = None,
        cost_is_weights: torch.Tensor | None = None,
    ) -> float:
        """Quantile (QR-DQN) cost-critic update.

        Same two departures from the reward channel as the categorical version: no entropy
        term, and no min-over-twins (understating cost is the unsafe direction, and the cost
        channel runs a single critic by default).
        """
        costs = costs.squeeze(-1)  # single-constraint, as in the categorical path
        bootstrap_mask = self._cost_bootstrap_mask(dones, bootstrap).squeeze(-1)
        discount = self._cost_bootstrap_discount(effective_n_steps)
        if isinstance(discount, torch.Tensor):
            discount = discount.reshape(-1)
        disc = discount.unsqueeze(-1) if isinstance(discount, torch.Tensor) else discount

        with torch.no_grad():
            next_actions, _ = self.policy.sample_with_log_prob(next_obs)
            next_obs_norm = self.policy.critic_obs_normalizer(next_critic_obs)
            base_next = self._cost_baseline_actions(next_critic_obs)
            target_thetas = [
                costs.unsqueeze(-1)
                + disc * bootstrap_mask.unsqueeze(-1) * _cost_theta(target, next_obs_norm, next_actions, base_next)
                for target in self.policy.cost_critic_targets
            ]
            # Drawn under no_grad with the targets; the A-net EVALUATION inside the critic's
            # forward is not detached, because that subtraction is the centering itself.
            base_now = self._cost_baseline_actions(critic_obs)

        obs_normalized = self.policy.critic_obs_normalizer(critic_obs)
        # Per-transition weights from hazard-stratified replay; [batch] to match the
        # per-sample quantile loss, and 1.0 when stratification is off.
        weights = 1.0 if cost_is_weights is None else cost_is_weights.view(-1)
        cost_critic_loss = 0.0
        for i, (critic, target_theta) in enumerate(zip(self.policy.cost_critics, target_thetas)):
            theta = _cost_theta(critic, obs_normalized, actions, base_now)
            if self.cost_loss_scale_norm:
                # Scale-free quantile loss. The per-sample gradient magnitude is
                #     g(u) = w * min(|u| / kappa, 1),   u = target - theta
                # so every error larger than kappa contributes the SAME constant push.
                # Measured on both tasks: 54-61% of per-quantile errors are in that clipped
                # regime (mean g ~0.8), i.e. a state wrong by 15 pushes no harder than one
                # wrong by 1.5, and the critic has no incentive to fix the badly-wrong states
                # first. Dividing the errors by their running scale s restores proportionality
                # (clipped fraction drops to ~0.15 at s = sigma ~ 4.5-5.1).
                #
                # Raising kappa does NOT do this: it shrinks |u|/kappa but divides the slope
                # by kappa, cancelling. Tested -- kappa=5 made cost 16.2 -> 28.4.
                #
                # The loss is multiplied back by s so its magnitude (and the effective
                # learning rate) is unchanged; the ONLY thing this alters is the relative
                # weighting across samples, which is what Adam does not already normalise.
                # The critic's OUTPUT stays in raw cost-Q units, so qc_thres, the E-step and
                # every downstream statistic are untouched.
                s = self._cost_loss_scale(target_theta)
                per_sample_cost_loss = s * quantile_huber_loss(
                    theta / s, target_theta / s, critic.tau_hat, critic.kappa
                )
            else:
                per_sample_cost_loss = quantile_huber_loss(theta, target_theta, critic.tau_hat, critic.kappa)
            cost_critic_loss = cost_critic_loss + (weights * per_sample_cost_loss).mean()
            if i == 0:
                with torch.no_grad():
                    self._last_cost_critic_diag = {
                        "critic_cost_mean_Q": float(critic.get_value(theta).mean()),
                        "critic_cost_zero_frac": float(critic.zero_frac(theta).mean()),
                        "critic_cost_spread": float(critic.spread(theta).mean()),
                    }
                    if base_now is not None and self._want_dueling_diag():
                        self._last_dueling_diag = _dueling_cost_diag(
                            critic,
                            obs_normalized,
                            actions,
                            base_now,
                            scale=self._cost_scale_ema or 1.0,
                            target_value=target_theta.mean(dim=-1),
                        )
                    self._last_cost_critic_diag.update(self._last_dueling_diag)

        self.cost_critic_optimizer.zero_grad()
        cost_critic_loss.backward()
        cost_critic_params = []
        for critic in self.policy.cost_critics:
            cost_critic_params.extend(list(critic.parameters()))
        nn.utils.clip_grad_norm_(cost_critic_params, self.max_grad_norm)
        self.cost_critic_optimizer.step()

        return cost_critic_loss.item()

    def _penalized_q(self, q_reward: torch.Tensor, cost_q: torch.Tensor) -> torch.Tensor:
        """The Lagrangian the actor ascends: ``Q_r - Σλ_i·Q_ci``, divided by ``1 + Σλ_i`` under sum_norm.

        sum_norm scales the whole objective, as PPOL_PID does with its advantages and as in the
        PID-Lagrangian paper and OmniSafe: reward and cost get the weights 1/(1+λ) and λ/(1+λ), so
        a growing λ turns the update into pure cost descent. This used to divide only the cost term,
        which caps the cost weight at 1 (never above the reward's): when the two gradients conflict
        the constraint cannot be enforced. On CRAX, λ then sat at lambda_max in 84% of updates on
        PointGoal (training cost 33) and most of Reacher (cost 26-29).
        """
        lambda_tensor = torch.tensor(self.lambdas, device=cost_q.device, dtype=cost_q.dtype)
        objective = q_reward - (cost_q * lambda_tensor).sum(dim=-1, keepdim=True)
        if self.sum_norm:
            objective = objective / (1.0 + float(sum(self.lambdas)))
        return objective

    def _update_actor_and_alpha(self, obs: torch.Tensor, critic_obs: torch.Tensor | None = None) -> tuple[float, float]:
        """Update actor with the safety-augmented objective ``Q_r - α·log π - λ·Q_c``.

        Args:
            obs: Current actor observations.
            critic_obs: Current critic observations. If None, uses actor observations.

        Returns:
            Tuple of (actor_loss, alpha_loss).
        """
        actions, log_prob = self.policy.sample_with_log_prob(obs)
        critic_obs = obs if critic_obs is None else critic_obs

        q1, q2 = self.policy.evaluate_q(critic_obs, actions)
        q_min = torch.min(q1, q2)

        cost_q = self.policy.evaluate_cost_q(critic_obs, actions)  # [batch, num_costs]
        actor_loss = (self.alpha.detach() * log_prob - self._penalized_q(q_min, cost_q)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        alpha_loss_value = 0.0
        if self.auto_entropy_tuning and self.alpha_optimizer is not None:
            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()

            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

            alpha_loss_value = alpha_loss.item()

        return actor_loss.item(), alpha_loss_value

    def get_penalty_info(self) -> dict[str, Any]:
        """Get Lagrangian multiplier information for logging."""
        return {
            "lambda_mean": sum(self.lambdas) / len(self.lambdas) if self.lambdas else 0.0,
            "lambda_max": max(self.lambdas) if self.lambdas else 0.0,
            "lambda_min": min(self.lambdas) if self.lambdas else 0.0,
            "lambda_list": self.lambdas.copy(),
            "cost_limits": self.cost_limits.copy(),
            "pid_gains": (self.kp, self.ki, self.kd),
            "pid_i": self.pid_i.copy(),
            "delta_p": self.delta_p.copy(),
            "alpha": self.alpha.item(),
        }

    def get_actual_action_std(self) -> float:
        """Mean action std from the stochastic actor's log_std head (rough estimate
        from a zero observation; 1.0 when the actor has no log_std head)."""
        with torch.no_grad():
            if hasattr(self.policy, "actor") and hasattr(self.policy.actor, "log_std_head"):
                dummy_obs = torch.zeros(1, self.policy.actor.backbone[0].in_features, device=self.device)
                _, log_std = self.policy.actor(dummy_obs)
                return log_std.exp().mean().item()
        return 1.0
