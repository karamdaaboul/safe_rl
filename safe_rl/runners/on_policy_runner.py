from __future__ import annotations

import json
import numpy as np
import os
import statistics
import time
import torch
from collections import deque
from typing import Callable

import safe_rl
from safe_rl.algorithms import PPOL_PID, REPPO
from safe_rl.env import VecEnv
from safe_rl.env.wrappers.roa_obs_wrapper import ROAObsWrapper
from safe_rl.models import ActorCriticCost, SafeREPPOActorCritic
from safe_rl.modules import EmpiricalNormalization
from safe_rl.runners.registry import ON_POLICY_TRAINING_TYPES, resolve_auto_gamma, resolve_class
from safe_rl.utils import store_code_state
from safe_rl.utils.tail_eval import episode_cost_stats, format_summary


class OnPolicyRunner:
    """On-policy runner for training and evaluation."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        # ROA policies read [obs | priv | history]; other policies on the same task never see priv.
        if getattr(getattr(safe_rl.models, str(self.policy_cfg.get("class_name")), None), "requires_roa_obs", False):
            env = ROAObsWrapper(env)
        self.env = env
        self.bootstrap_final_observations = bool(self.cfg.get("bootstrap_final_observations", False))
        if self.bootstrap_final_observations:
            if self.alg_cfg["class_name"] != "PPO":
                raise ValueError("bootstrap_final_observations currently supports feed-forward PPO.")
            enable_final = getattr(self.env, "enable_final_observations", None)
            if callable(enable_final):
                enable_final()

        # check if multi-gpu is enabled
        self._configure_multi_gpu()

        # resolve training type depending on the algorithm
        try:
            self.training_type = ON_POLICY_TRAINING_TYPES[self.alg_cfg["class_name"]]
        except KeyError:
            raise ValueError(f"Training type not found for algorithm {self.alg_cfg['class_name']}.") from None

        # resolve dimensions of observations
        obs, extras = self.env.get_observations()
        num_obs = obs.shape[1]

        # resolve type of privileged observations
        if self.training_type in ("rl", "saferl"):
            if "critic" in extras["observations"]:
                self.privileged_obs_type = "critic"  # actor-critic reinforcement learnig, e.g., PPO
            else:
                self.privileged_obs_type = None
        if self.training_type == "distillation":
            if "teacher" in extras["observations"]:
                self.privileged_obs_type = "teacher"  # policy distillation
            else:
                self.privileged_obs_type = None

        # resolve dimensions of privileged observations
        if self.privileged_obs_type is not None:
            num_privileged_obs = extras["observations"][self.privileged_obs_type].shape[1]
        else:
            num_privileged_obs = num_obs

        # evaluate the policy class
        policy_class_name = self.policy_cfg.pop("class_name")

        # Safe RL algorithms: validate cost_limits and inject num_costs into policy kwargs
        # so ActorCriticCost builds a cost_critic of the right width.
        is_saferl_alg = self.training_type == "saferl"
        if is_saferl_alg:
            if "cost_limits" not in self.alg_cfg or self.alg_cfg["cost_limits"] is None:
                if hasattr(self.env, "cost_limits") and self.env.cost_limits is not None:
                    self.alg_cfg["cost_limits"] = self.env.cost_limits
                else:
                    raise ValueError(
                        f"cost_limits must be specified for safe RL algorithm {self.alg_cfg['class_name']}. "
                        "Please specify cost_limits in the config file under 'algorithm.cost_limits' or "
                        "pass --cost_limits argument to the training script."
                    )
            self.policy_cfg["num_costs"] = len(self.alg_cfg["cost_limits"])
            # Safe-REPPO scales costs by (1 - gamma) * T / d, so it needs the episode length T.
            if self.alg_cfg["class_name"] in ("SafeREPPO", "SafeREPPOBudget"):
                self.alg_cfg.setdefault("max_episode_length", int(self.env.max_episode_length))

        policy_class = resolve_class("safe_rl.models", policy_class_name, "policy")
        if getattr(policy_class, "requires_roa_obs", False):
            self.policy_cfg.update(self.env.roa_obs_dims)

        # Safe RL needs a cost critic; plain ActorCritic is reward-only and would fail later with
        # an obscure AttributeError deep in the algorithm's update. Fail here, naming the fix.
        if is_saferl_alg and not issubclass(policy_class, (ActorCriticCost, SafeREPPOActorCritic)):
            raise ValueError(
                f"Safe RL algorithm {self.alg_cfg['class_name']} requires a policy with a cost critic, but"
                f" 'policy.class_name' is {policy_class_name!r}, which has none. Set 'policy.class_name:"
                " ActorCriticCost' (SafeREPPOActorCritic for the Safe-REPPO family) in the config."
            )

        policy = policy_class(num_obs, num_privileged_obs, self.env.num_actions, **self.policy_cfg).to(self.device)

        # resolve dimension of rnd gated state
        if "rnd_cfg" in self.alg_cfg and self.alg_cfg["rnd_cfg"] is not None:
            # check if rnd gated state is present
            rnd_state = extras["observations"].get("rnd_state")
            if rnd_state is None:
                raise ValueError("Observations for the key 'rnd_state' not found in infos['observations'].")
            # get dimension of rnd gated state
            num_rnd_state = rnd_state.shape[1]
            # add rnd gated state to config
            self.alg_cfg["rnd_cfg"]["num_states"] = num_rnd_state
            # scale down the rnd weight with timestep (similar to how rewards are scaled down in legged_gym envs)
            self.alg_cfg["rnd_cfg"]["weight"] *= env.unwrapped.step_dt

        # if using symmetry then pass the environment config object
        if "symmetry_cfg" in self.alg_cfg and self.alg_cfg["symmetry_cfg"] is not None:
            # this is used by the symmetry function for handling different observation terms
            self.alg_cfg["symmetry_cfg"]["_env"] = env

        # `gamma: auto` -> 1 - 10/T from the env's episode length (REPPO reference rule).
        if self.alg_cfg.get("gamma") == "auto":
            gamma = resolve_auto_gamma(self.alg_cfg, self.env.max_episode_length)
            print(f"[INFO] gamma = 1 - 10/T = {gamma:.4f} (T = {int(self.env.max_episode_length)})")

        # initialize algorithm
        alg_class = resolve_class("safe_rl.algorithms", self.alg_cfg.pop("class_name"), "algorithm")
        # Avoid passing multi_gpu_cfg twice (config may include it as null).
        self.alg_cfg.pop("multi_gpu_cfg", None)
        self.alg = alg_class(policy, device=self.device, **self.alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg)

        # ROA: every N-th iteration the history encoder drives the rollout and is supervised
        self._roa_interval = int(getattr(self.alg, "roa_adaptation_interval", 0))
        if getattr(policy_class, "requires_roa_obs", False) and self._roa_interval <= 0:
            raise ValueError(
                f"{policy_class_name} needs 'algorithm.roa_cfg' (PPO), otherwise its history encoder is never trained."
            )

        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        # Extra checkpoints after these iteration indices (index k = k + 1 completed updates), on top of
        # save_interval; empty by default. One JSON line of scalars per iteration in log_dir/metrics.jsonl
        # when metrics_jsonl is set (machine-readable next to the logger's own files).
        self._extra_save_iterations = {int(i) for i in (self.cfg.get("extra_save_iterations") or [])}
        self._metrics_jsonl = bool(self.cfg.get("metrics_jsonl", False))
        # Log the x-axis in ENV STEPS instead of iterations (see log()). Off by
        # default so existing runs/dashboards are untouched; enabled in the
        # ManiSkill comparison configs so our curves align with the reference's.
        self._log_env_steps = bool(self.cfg.get("log_env_steps", False))
        # Episodic cost handed to the constraint update. "episodes": mean of the last 100 finished
        # episodes. Those ran under the policies of the last ~T / num_steps_per_env updates, so the
        # signal lags and fast constraint steps (CPO-family, Lagrangians) oscillate around the limit.
        # "rollout_rate": this rollout's mean per-step cost x the episode length T, the current
        # policy's episodic cost when episode starts are spread out (random initial episode lengths)
        # and episodes run to the time limit.
        # "rollout_episodes": mean cost of every episode that finished during this rollout, for tasks
        # whose episodes end early (a goal) and are short against the rollout, where rollout_rate
        # would count a lump once per T steps and the last 100 episodes are a noisy sample.
        self.cost_signal = self.cfg.get("cost_signal", "episodes")
        if self.cost_signal not in ("episodes", "rollout_rate", "rollout_episodes"):
            raise ValueError(
                f"cost_signal must be 'episodes', 'rollout_rate' or 'rollout_episodes', got {self.cost_signal!r}"
            )
        # Optional periodic deterministic/stochastic evaluation (off unless eval_interval > 0).
        self._eval_interval = int(self.cfg.get("eval_interval", 0))
        self._eval_episodes = int(self.cfg.get("eval_episodes", 100))
        # Which eval passes to run. Default keeps both (historical behaviour). Set to
        # ["ode"] when only the deterministic number is compared: on fixed-length
        # 1000-step envs each pass costs ~num_envs * max_episode_length env steps, so
        # dropping the unused SDE pass halves a cost that is comparable to the whole
        # training budget.
        self._eval_modes = tuple(self.cfg.get("eval_modes", ("ode", "sde")))
        for _m in self._eval_modes:
            if _m not in ("ode", "sde"):
                raise ValueError(f"eval_modes entries must be 'ode' or 'sde'; got {_m!r}")
        self._pseudo_terminal_warned = False
        self.empirical_normalization = self.cfg["empirical_normalization"]
        obs_clip = self.cfg.get("obs_normalization_clip", None)
        if self.empirical_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8, clip=obs_clip).to(self.device)
            self.privileged_obs_normalizer = EmpiricalNormalization(
                shape=[num_privileged_obs], until=1.0e8, clip=obs_clip
            ).to(self.device)
        else:
            self.obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
            self.privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization

        # init storage and model
        self.alg.init_storage(
            self.training_type,
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [num_privileged_obs],
            [self.env.num_actions],
        )

        # CBF action filter (optional — enabled via cfg["cbf"]["enabled"])
        cbf_cfg = self.cfg.get("cbf", None)
        self.cbf_filter = None
        if cbf_cfg and cbf_cfg.get("enabled", False):
            from safe_rl.extensions import SafetyGymnasiumCBFFilter

            self.cbf_filter = SafetyGymnasiumCBFFilter(
                alpha=cbf_cfg.get("alpha", 0.5),
                d_min=cbf_cfg.get("d_min", 0.35),
                v_scale=cbf_cfg.get("v_scale", 1.0),
                max_iter=cbf_cfg.get("max_iter", 5),
                device=self.device,
            )

        # Decide whether to disable logging
        # We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [safe_rl.__file__]

    def _add_timeout_values(self, infos: dict) -> dict:
        """Evaluate actual timeout successors without advancing normalizer statistics."""
        timeouts = infos.get("time_outs")
        if timeouts is None or not timeouts.any():
            return infos
        key = "final_critic_observation" if self.privileged_obs_type is not None else "final_observation"
        final_obs = infos.get(key)
        if final_obs is None:
            raise RuntimeError(f"PPO timeout is missing {key}; cannot evaluate the final state.")
        mask = timeouts.to(self.device).bool().reshape(-1)
        obs = final_obs.to(self.device)[mask]
        if self.empirical_normalization:
            normalizer = self.privileged_obs_normalizer if self.privileged_obs_type is not None else self.obs_normalizer
            obs = normalizer.normalize(obs)
        policy_normalizer = self.alg.policy.critic_obs_normalizer
        was_training = policy_normalizer.training
        policy_normalizer.eval()
        try:
            with torch.no_grad():
                values = torch.zeros_like(self.alg.transition.values)
                values[mask] = self.alg.policy.evaluate(obs)
        finally:
            policy_normalizer.train(was_training)
        return {**infos, "timeout_values": values}

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        # initialize writer
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or wandb summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "wandb":
                from safe_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'wandb' or 'tensorboard'.")

        # check if teacher is loaded
        if self.training_type == "distillation" and not self.alg.policy.loaded_teacher:
            raise ValueError("Teacher model parameters not loaded. Please load a teacher model to distill.")

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # start learning
        self.train_mode()  # switch to train mode (for dropout for example)
        obs, privileged_obs = self._fetch_normalized_observations()

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Cost tracking for SafeRL
        is_saferl = self.training_type == "saferl"
        if is_saferl:
            # Initialize separate cost buffers for each constraint
            num_costs = len(self.env.cost_limits) if hasattr(self.env, "cost_limits") else 1
            if num_costs > 1:
                # Create separate buffers for each constraint
                costbuffers = [deque(maxlen=100) for _ in range(num_costs)]
                cur_cost_sum = torch.zeros(self.env.num_envs, num_costs, dtype=torch.float, device=self.device)
            else:
                costbuffers = [deque(maxlen=100)]
                cur_cost_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)
            irewbuffer = deque(maxlen=100)
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            self.alg.broadcast_parameters()
            # TODO: Do we need to synchronize empirical normalizers?
            #   Right now: No, because they all should converge to the same values "asymptotically".

        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            rollout_cost_sum = None  # per-constraint cost summed over this rollout (cost_signal)
            rollout_episode_costs: list = []  # costs of the episodes finished in this rollout
            roa_adaptation = self._roa_interval > 0 and it % self._roa_interval == 0
            if self._roa_interval > 0:
                self.alg.policy.use_history_latent = roa_adaptation
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Sample actions
                    actions = self.alg.act(obs, privileged_obs)
                    # Apply CBF action filter if enabled
                    if self.cbf_filter is not None:
                        actions = self.cbf_filter.filter(actions, self.env)
                    # Step the environment
                    obs, rewards, dones, infos = self.env.step(actions.to(self.env.device))
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))

                    # Extract costs for SafeRL (if available)
                    if is_saferl:
                        # Support both "cost" (singular) and "costs" (plural) keys
                        costs = infos.get("costs", infos.get("cost", torch.zeros_like(rewards)))
                        costs = costs.to(self.device)
                        # An env that charges extra cost to shape the cost critic (SafePlaygroundVecEnv's
                        # early_end_cost) publishes the step costs without it; the PID's rate is measured on those.
                        rate_costs = infos.get("plain_costs", costs).to(self.device)
                        step_cost = rate_costs.reshape(self.env.num_envs, -1).sum(dim=0)
                        rollout_cost_sum = step_cost if rollout_cost_sum is None else rollout_cost_sum + step_cost
                    # No pseudo-terminal channel on-policy: fail rather than silently drop it.
                    if "pseudo_terminated" in infos and not self._pseudo_terminal_warned:
                        self._pseudo_terminal_warned = True
                        raise NotImplementedError(
                            "The env publishes infos['pseudo_terminated'] (goal_pseudo_terminal is on) "
                            f"but {type(self.alg).__name__} does not consume it, so the goal-respawn "
                            "value boundary would be ignored. Use an off-policy runner, or turn "
                            "goal_pseudo_terminal off."
                        )

                    # perform normalization
                    obs = self.obs_normalizer(obs)
                    if self.privileged_obs_type is not None:
                        privileged_obs = self.privileged_obs_normalizer(
                            infos["observations"][self.privileged_obs_type].to(self.device)
                        )
                    else:
                        privileged_obs = obs

                    if self.bootstrap_final_observations:
                        infos = self._add_timeout_values(infos)

                    # process the step
                    if is_saferl and isinstance(self.alg, REPPO):
                        # Safe-REPPO bootstraps its cost critic with the reward target's a' ~ pi(s').
                        self.alg.process_env_step(
                            rewards, costs, dones, infos, next_obs=obs, next_critic_obs=privileged_obs
                        )
                    elif is_saferl:
                        self.alg.process_env_step(rewards, costs, dones, infos)
                    elif isinstance(self.alg, REPPO):
                        self.alg.process_env_step(rewards, dones, infos, next_obs=obs, next_critic_obs=privileged_obs)
                    else:
                        self.alg.process_env_step(rewards, dones, infos)

                    # Extract intrinsic rewards (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None

                    # book keeping
                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        # Update rewards
                        if self.alg.rnd:
                            cur_ereward_sum += rewards
                            cur_ireward_sum += intrinsic_rewards  # type: ignore
                            cur_reward_sum += rewards + intrinsic_rewards
                        else:
                            cur_reward_sum += rewards
                        # Update costs for SafeRL
                        if is_saferl:
                            cur_cost_sum += costs
                        # Update episode length
                        cur_episode_length += 1
                        # Clear data for completed episodes
                        # -- common
                        # An episode ends on `dones` OR on a timeout. Envs that use the
                        # partial-reset convention (e.g. ManiSkillVecEnv) report
                        # dones=False ALWAYS and signal episode ends only through
                        # infos["time_outs"], so keying purely on `dones` left the
                        # reward/length buffers permanently empty and suppressed every
                        # episode statistic (no train/return, no train/episode_len).
                        _ep_end = dones > 0
                        _touts = infos.get("time_outs") if isinstance(infos, dict) else None
                        if _touts is not None:
                            _ep_end = _ep_end | (_touts.to(_ep_end.device).view(_ep_end.shape) > 0)
                        new_ids = _ep_end.nonzero(as_tuple=False).squeeze(-1)  # Flatten to 1D
                        rewbuffer.extend(cur_reward_sum[new_ids].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        # -- costs for SafeRL
                        if is_saferl:
                            if len(new_ids) > 0:  # Only process if there are finished episodes
                                cost_tensor = cur_cost_sum[new_ids].cpu().numpy()
                                if cost_tensor.ndim == 1:
                                    cost_tensor = cost_tensor[:, None]
                                if self.cost_signal == "rollout_episodes":
                                    rollout_episode_costs.append(cost_tensor)

                                # Log each constraint separately
                                for cost_idx in range(num_costs):
                                    if cost_idx < cost_tensor.shape[1]:  # Ensure we don't exceed dimensions
                                        constraint_costs = cost_tensor[:, cost_idx]
                                        costbuffers[cost_idx].extend(constraint_costs.tolist())
                            cur_cost_sum[new_ids] = 0
                        # -- intrinsic and extrinsic rewards
                        if self.alg.rnd:
                            erewbuffer.extend(cur_ereward_sum[new_ids].cpu().numpy().tolist())
                            irewbuffer.extend(cur_ireward_sum[new_ids].cpu().numpy().tolist())
                            cur_ereward_sum[new_ids] = 0
                            cur_ireward_sum[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                # compute returns
                if self.training_type == "rl" or self.training_type == "saferl":
                    self.alg.compute_returns(privileged_obs)
                    # compute cost returns for SafeRL
                    if is_saferl:
                        self.alg.compute_cost_returns(privileged_obs)

            # update policy
            if roa_adaptation:
                self.alg.policy.use_history_latent = False
                loss_dict = self.alg.update_roa_adaptation()
            elif is_saferl:
                current_costs = None
                if self.cost_signal == "rollout_rate" and rollout_cost_sum is not None:
                    per_step = rollout_cost_sum / float(self.num_steps_per_env * self.env.num_envs)
                    current_costs = (per_step * float(self.env.max_episode_length)).tolist()
                elif self.cost_signal == "rollout_episodes":
                    if rollout_episode_costs:
                        current_costs = np.concatenate(rollout_episode_costs, axis=0).mean(axis=0).tolist()
                elif "costbuffers" in locals() and all(len(buf) > 0 for buf in costbuffers):
                    current_costs = [statistics.mean(buf) for buf in costbuffers]
                loss_dict = self.alg.update(current_costs=current_costs, iteration=it)
            else:
                loss_dict = self.alg.update()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
                # Periodic ODE/SDE evaluation (TruDi-style); no-op unless eval_interval > 0
                if self._eval_interval > 0 and it % self._eval_interval == 0:
                    _fresh = self._periodic_eval(self.tot_timesteps if self._log_env_steps else it)
                    if _fresh is not None:
                        obs, privileged_obs = _fresh
                # Save model
                if it % self.save_interval == 0 or it in self._extra_save_iterations:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # if possible store them to wandb
                if self.logger_type == "wandb" and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    @torch.inference_mode()
    def _periodic_eval(self, it: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Deterministic (ODE) and stochastic (SDE) evaluation, TruDi-style.

        The reference evaluates periodically with BOTH policies and reports
        `eval/success_ode_100` — its headline metric (0.498 on PickCube) — while its
        stochastic `train/success` stays at ~0.005. Without this hook our runs have
        no comparable number at all, which is why the ODE result had to be measured
        offline from checkpoints one at a time.

        Enabled by `eval_interval > 0` in the runner config; a no-op otherwise, so
        existing configs are unaffected.
        """
        if self.training_type == "saferl":
            self._periodic_cost_eval(it)
            return None
        policy = self.alg.policy
        was_training = policy.training
        policy.eval()
        # Prefer a dedicated eval env when the wrapper provides one. ManiSkill's
        # reference eval env is built with reconfiguration_freq=1, i.e. it resamples
        # assets/layout each reset; the TRAINING env does not. Evaluating on the
        # training env would therefore skip exactly the generalization that tasks like
        # PickSingleYCB-v1 exist to measure, and inflate our number against a reference
        # that reconfigured. Built lazily by the wrapper, so runs that never eval pay
        # nothing.
        eval_env = getattr(self.env, "eval_env", None) or self.env
        shares_train_env = eval_env is self.env
        try:
            modes = (
                [("ode", True)]
                if self._eval_modes == ("ode",)
                else [("", False)] if self._eval_modes == ("sde",) else [("ode", True), ("", False)]
            )
            for tag, deterministic in modes:
                obs, _ = eval_env.reset()
                n = eval_env.num_envs
                ret = torch.zeros(n, device=self.device)
                succ = torch.zeros(n, dtype=torch.bool, device=self.device)
                rets, lens, hits, eps = [], [], 0, 0
                steps = int(getattr(eval_env, "max_episode_length", 200))
                cur_len = torch.zeros(n, device=self.device)
                for _ in range(steps * max(1, self._eval_episodes // max(n, 1)) + steps):
                    act = policy.act_inference(obs) if deterministic else policy.act(obs)
                    obs, rew, dones, infos = eval_env.step(act)
                    # GPU env wrappers (ManiSkill) return INFERENCE tensors; any
                    # in-place accumulation onto them raises "Inplace update to
                    # inference tensor outside InferenceMode". Clone to plain
                    # tensors and accumulate out-of-place.
                    rew = rew.view(-1).clone()
                    dones = dones.view(-1).clone()
                    ret = ret + rew
                    cur_len = cur_len + 1
                    if isinstance(infos, dict) and infos.get("success_flag") is not None:
                        succ = succ | infos["success_flag"].view(-1).bool().clone()
                    fin = dones > 0
                    touts = infos.get("time_outs") if isinstance(infos, dict) else None
                    if touts is not None:
                        fin = fin | (touts.view(-1).clone() > 0)
                    if fin.any():
                        rets += ret[fin].tolist()
                        lens += cur_len[fin].tolist()
                        hits += int(succ[fin].sum())
                        eps += int(fin.sum())
                        keep = ~fin
                        ret = ret * keep
                        cur_len = cur_len * keep
                        succ = succ & keep
                    if eps >= self._eval_episodes:
                        break
                if eps == 0:
                    continue
                suffix = "_ode_100" if deterministic else ""
                self.writer.add_scalar(f"eval/success{suffix}", hits / eps, it)
                self.writer.add_scalar(f"eval/episode_return{suffix}", sum(rets) / len(rets), it)
                self.writer.add_scalar(f"eval/episode_length{suffix}", sum(lens) / len(lens), it)
                print(
                    f"  [eval{suffix or '_sde'}] episodes={eps} "
                    f"success={hits / eps:.4f} return={sum(rets) / len(rets):.3f}"
                )
        except Exception as exc:  # noqa: BLE001 — eval must never kill a training run
            print(f"[eval][FAIL] skipped ({type(exc).__name__}: {exc})")
        finally:
            if was_training:
                policy.train()

        # A dedicated eval env leaves the training env untouched, so the runner's
        # cached observation is still valid — re-fetching would only disturb it.
        if not shares_train_env:
            return None

        # Otherwise this eval ran on the TRAINING env, leaving it in a state that no
        # longer matches the runner's cached `obs`; collection would resume by stepping
        # with an action computed from a stale observation. Hand the true current
        # observation back instead.
        return self._fetch_normalized_observations()

    @torch.inference_mode()
    def _periodic_cost_eval(self, it: int) -> None:
        """Episodic return and cost under the deterministic and the stochastic policy.

        Runs only on the env's dedicated ``eval_env``, never on the training env: without one the
        pass is skipped with a warning. Every eval env contributes its first full episode, so short
        episodes are not over-represented, and the tail statistics of ``safe_rl.utils.tail_eval``
        are logged per constraint. The global torch RNG state is restored afterwards, so the
        training trajectory does not depend on ``eval_interval``.
        """
        eval_env = getattr(self.env, "eval_env", None)
        if eval_env is None:
            if not getattr(self, "_warned_no_eval_env", False):
                print("[eval] skipped: the env has no separate eval_env, and safe RL never evaluates on training envs")
                self._warned_no_eval_env = True
            return
        policy = self.alg.policy
        was_training = policy.training
        policy.eval()
        normalize = self.obs_normalizer.normalize if self.empirical_normalization else (lambda x: x)
        limits = self.alg_cfg["cost_limits"]
        means: dict[str, list[float]] = {}
        try:
            with torch.random.fork_rng(devices=[self.device] if "cuda" in str(self.device) else []):
                for mode, suffix in (("ode", "_ode_100"), ("sde", "")):
                    if mode not in self._eval_modes:
                        continue
                    rewards, costs, lengths = self._first_episodes(
                        eval_env, policy, normalize, mode == "ode", len(limits)
                    )
                    self.writer.add_scalar(f"eval/episode_return{suffix}", rewards.mean().item(), it)
                    self.writer.add_scalar(f"eval/episode_length{suffix}", lengths.mean().item(), it)
                    means[mode] = costs.mean(dim=0).tolist()
                    for i, limit in enumerate(limits):
                        stats = episode_cost_stats(costs[:, i].tolist(), float(limit), rewards.tolist())
                        for key in ("cost_mean", "cost_p90", "cost_cvar_0.9", "budget_exceedance_rate"):
                            self.writer.add_scalar(f"eval/{key}_{i}{suffix}", stats[key], it)
                        name = "deterministic" if mode == "ode" else "stochastic"
                        print(f"  [eval {name} c{i}] len {lengths.mean().item():.0f} {format_summary(stats)}")
            if len(means) == 2:
                for i, (dep, train) in enumerate(zip(means["ode"], means["sde"])):
                    self.writer.add_scalar(f"eval/cost_gap_deterministic_minus_stochastic_{i}", dep - train, it)
        except Exception as exc:  # noqa: BLE001 — eval must never kill a training run
            print(f"[eval][FAIL] skipped ({type(exc).__name__}: {exc})")
        finally:
            if was_training:
                policy.train()

    def _first_episodes(
        self, eval_env: VecEnv, policy: torch.nn.Module, normalize: Callable, deterministic: bool, num_costs: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return [N], cost [N, m] and length [N] of each eval env's first episode after a reset."""
        obs, _ = eval_env.reset()
        n = eval_env.num_envs
        rewards = torch.zeros(n, device=self.device)
        costs = torch.zeros(n, num_costs, device=self.device)
        lengths = torch.zeros(n, device=self.device)
        alive = torch.ones(n, device=self.device)
        for _ in range(int(eval_env.max_episode_length)):
            obs = normalize(obs.to(self.device))
            action = policy.act_inference(obs) if deterministic else policy.act(obs)
            obs, rew, dones, infos = eval_env.step(action)
            rewards = rewards + alive * rew.to(self.device).view(-1)
            costs = costs + alive.unsqueeze(-1) * infos["costs"].to(self.device).float().reshape(n, -1)
            lengths = lengths + alive
            ended = dones.to(self.device).view(-1) > 0
            if infos.get("time_outs") is not None:
                ended = ended | (infos["time_outs"].to(self.device).view(-1) > 0)
            alive = alive * (~ended).float()
            if not alive.any():
                break
        return rewards, costs, lengths

    def _fetch_normalized_observations(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Current observations, normalized as the rollout loop normalizes every step."""
        obs, extras = self.env.get_observations()
        obs = self.obs_normalizer(obs.to(self.device))
        if self.privileged_obs_type is None:
            return obs, obs
        privileged_obs = self.privileged_obs_normalizer(
            extras["observations"][self.privileged_obs_type].to(self.device)
        )
        return obs, privileged_obs

    def _write_metrics_line(self, locs: dict, iteration_time: float) -> None:
        """Append this iteration's scalars to ``log_dir/metrics.jsonl`` (read-only bookkeeping)."""

        def num(x):
            if isinstance(x, torch.Tensor):
                x = x.detach().float().mean().item()
            try:
                return float(x)
            except (TypeError, ValueError):
                return None

        row = {
            "iteration": int(locs["it"]),
            "completed_updates": int(locs["it"]) + 1,
            "env_steps": int(self.tot_timesteps),
            "collection_time": float(locs["collection_time"]),
            "learn_time": float(locs["learn_time"]),
            "iteration_time": float(iteration_time),
            "wall_time": float(self.tot_time),
        }
        row.update({f"loss/{k}": num(v) for k, v in locs["loss_dict"].items()})
        if len(locs.get("rewbuffer", [])) > 0:
            row["train/mean_episode_reward"] = float(statistics.mean(locs["rewbuffer"]))
        for i, buf in enumerate(locs.get("costbuffers", []) or []):
            if len(buf) > 0:
                row[f"train/mean_episode_cost_{i}"] = float(statistics.mean(buf))
        if locs.get("rollout_cost_sum") is not None:
            row["train/rollout_cost_sum"] = [float(v) for v in torch.as_tensor(locs["rollout_cost_sum"]).flatten()]
        std = self.alg.policy.action_std.detach()
        row["policy/action_std_per_dim"] = [float(v) for v in std.reshape(-1, std.shape[-1]).mean(dim=0)]
        with open(os.path.join(self.log_dir, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        # Compute the collection size
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        # Update total time-steps and time
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        # X-axis unit. Default (False) keeps the historical ITERATION index, so every
        # existing run and dashboard is unaffected. With `log_env_steps: true` the
        # x-axis becomes ENV STEPS, matching the TruDi reference (their wandb `_step`
        # is env steps: 393216, 786432, ...). Without this, our 381-iteration run
        # collapses into the first few pixels of theirs on a shared chart — the two
        # axes differ by num_envs*num_steps_per_env = 131072x.
        if self._metrics_jsonl:
            self._write_metrics_line(locs, iteration_time)
        locs["it"] = self.tot_timesteps if self._log_env_steps else locs["it"]

        # -- Episode info
        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        # -- Losses
        for key, value in locs["loss_dict"].items():
            # A key that already carries its own namespace (contains "/") is logged
            # verbatim, so an algorithm can emit metrics under its own namespace.
            # Everything else keeps the historical "Loss/" prefix.
            self.writer.add_scalar(key if "/" in key else f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])

        # -- Policy
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])

        # -- Performance
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])
        if self.cbf_filter is not None:
            self.writer.add_scalar("CBF/solve_time_ms", self.cbf_filter.last_solve_ms, locs["it"])

        # -- Training
        if len(locs["rewbuffer"]) > 0:
            # separate logging for intrinsic and extrinsic rewards
            if self.alg.rnd:
                self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(locs["erewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(locs["irewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/weight", self.alg.rnd.weight, locs["it"])
            # SafeRL cost logging - individual constraints
            is_saferl = self.training_type == "saferl"
            if is_saferl and "costbuffers" in locs:
                penalty_info = self.alg.get_penalty_info() if hasattr(self.alg, "get_penalty_info") else None

                # Log each constraint separately
                mean_costs = []
                total_violations = 0
                for cost_idx, cost_buffer in enumerate(locs["costbuffers"]):
                    if len(cost_buffer) > 0:
                        mean_cost = statistics.mean(cost_buffer)
                        mean_costs.append(mean_cost)

                        # Log individual constraint metrics
                        self.writer.add_scalar(f"SafeRL/mean_cost_constraint_{cost_idx}", mean_cost, locs["it"])
                        self.writer.add_scalar(
                            f"Train/episode_cost_{cost_idx}", mean_cost, locs["it"]
                        )  # For cross-algorithm comparison

                        if penalty_info:
                            cost_limit = penalty_info["cost_limits"][cost_idx]
                            kappa = penalty_info["kappa_list"][cost_idx]

                            # Log individual constraint parameters
                            self.writer.add_scalar(f"SafeRL/cost_limit_constraint_{cost_idx}", cost_limit, locs["it"])
                            self.writer.add_scalar(f"SafeRL/penalty_factor_constraint_{cost_idx}", kappa, locs["it"])

                            # Constraint violation for this specific constraint
                            violation = mean_cost > cost_limit
                            self.writer.add_scalar(
                                f"SafeRL/violation_constraint_{cost_idx}", float(violation), locs["it"]
                            )

                            # Normalized cost ratio (cost/limit) - more meaningful than absolute values
                            cost_ratio = mean_cost / cost_limit if cost_limit > 0 else 0
                            self.writer.add_scalar(f"SafeRL/cost_ratio_constraint_{cost_idx}", cost_ratio, locs["it"])

                            if violation:
                                total_violations += 1

                # Log overall constraint violation status
                if penalty_info:
                    self.writer.add_scalar("SafeRL/total_violations", total_violations, locs["it"])
                    self.writer.add_scalar("SafeRL/penalty_factor_avg", penalty_info["kappa"], locs["it"])

                # Log overall mean cost under Train/ (average across constraints)
                if mean_costs:
                    self.writer.add_scalar("Train/mean_cost", statistics.mean(mean_costs), locs["it"])

                    # PPOL_PID specific logging
                    if isinstance(self.alg, PPOL_PID) and "pid_gains" in penalty_info:
                        kp, ki, kd = penalty_info["pid_gains"]
                        self.writer.add_scalar("SafeRL/PID_Kp", kp, locs["it"])
                        self.writer.add_scalar("SafeRL/PID_Ki", ki, locs["it"])
                        self.writer.add_scalar("SafeRL/PID_Kd", kd, locs["it"])

                        # Log lambda statistics
                        self.writer.add_scalar("SafeRL/lambda_mean", penalty_info["lambda_mean"], locs["it"])
                        self.writer.add_scalar("SafeRL/lambda_max", penalty_info["lambda_max"], locs["it"])
                        self.writer.add_scalar("SafeRL/lambda_min", penalty_info["lambda_min"], locs["it"])

                        # Log integral errors for PID
                        for cost_idx, integral_error in enumerate(penalty_info["integral_errors"]):
                            self.writer.add_scalar(
                                f"SafeRL/integral_error_constraint_{cost_idx}", integral_error, locs["it"]
                            )
            # everything else
            self.writer.add_scalar("Train/episode_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            # -- Losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'Mean {key} loss:':>{pad}} {value:.4f}\n"""
            # -- Rewards
            if self.alg.rnd:
                log_string += (
                    f"""{'Mean extrinsic reward:':>{pad}} {statistics.mean(locs['erewbuffer']):.2f}\n"""
                    f"""{'Mean intrinsic reward:':>{pad}} {statistics.mean(locs['irewbuffer']):.2f}\n"""
                )
            log_string += f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
            # -- SafeRL costs (individual constraints)
            if is_saferl and "costbuffers" in locs:
                penalty_info = self.alg.get_penalty_info() if hasattr(self.alg, "get_penalty_info") else None

                # Display each constraint separately
                for cost_idx, cost_buffer in enumerate(locs["costbuffers"]):
                    if len(cost_buffer) > 0:
                        mean_cost = statistics.mean(cost_buffer)

                        if penalty_info:
                            cost_limit = penalty_info["cost_limits"][cost_idx]
                            kappa = penalty_info["kappa_list"][cost_idx]
                            violation_status = "VIOLATION" if mean_cost > cost_limit else "OK"
                            cost_ratio = mean_cost / cost_limit if cost_limit > 0 else 0

                            log_string += f"""{'Constraint %d cost:' % cost_idx:>{pad}} {mean_cost:.3f} (ratio: {cost_ratio:.2f})\n"""
                            log_string += f"""{'Constraint %d status:' % cost_idx:>{pad}} {violation_status} (limit: {cost_limit:.2f})\n"""

                            # Display kappa (penalty factor for P3O, lambda for PPOL_PID)
                            if isinstance(self.alg, PPOL_PID):
                                log_string += f"""{'Constraint %d λ:' % cost_idx:>{pad}} {kappa:.3f}\n"""
                            else:  # P3O
                                log_string += f"""{'Constraint %d κ:' % cost_idx:>{pad}} {kappa:.3f}\n"""
                        else:
                            log_string += f"""{'Constraint %d cost:' % cost_idx:>{pad}} {mean_cost:.3f}\n"""

                # PPOL_PID specific console logging
                if isinstance(self.alg, PPOL_PID) and penalty_info and "pid_gains" in penalty_info:
                    kp, ki, kd = penalty_info["pid_gains"]
                    log_string += f"""{'PID gains (Kp,Ki,Kd):':>{pad}} ({kp:.4f}, {ki:.6f}, {kd:.3f})\n"""
                    log_string += f"""{'Lambda (λ) stats:':>{pad}} mean={penalty_info['lambda_mean']:.3f}, max={penalty_info['lambda_max']:.3f}, min={penalty_info['lambda_min']:.3f}\n"""

                    # Show integral errors if available
                    if "integral_errors" in penalty_info and penalty_info["integral_errors"]:
                        integral_str = ", ".join([f"{err:.3f}" for err in penalty_info["integral_errors"]])
                        log_string += f"""{'Integral errors:':>{pad}} [{integral_str}]\n"""

            # -- episode info
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{'ETA:':>{pad}} {time.strftime(
                "%H:%M:%S",
                time.gmtime(
                    self.tot_time / (locs['it'] - locs['start_iter'] + 1)
                    * (locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])
                )
            )}\n"""
        )
        print(log_string)

    def save(self, path: str, infos=None):
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        # -- Algorithm-owned state the dicts above miss (REPPO: duals + critic/alpha
        # optimizers). Absent for algorithms that do not define it.
        if hasattr(self.alg, "extra_state_dict"):
            saved_dict["alg_extra_state"] = self.alg.extra_state_dict()
        # -- Save RND model if used
        if self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        # -- Save observation normalizer if used
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["privileged_obs_norm_state_dict"] = self.privileged_obs_normalizer.state_dict()

        # save model
        torch.save(saved_dict, path)

        # upload model to external logging service
        if self.logger_type == "wandb" and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True):
        loaded_dict = torch.load(path, map_location=self.device, weights_only=False)
        # -- Load model
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        # -- Load RND model if used
        if self.alg.rnd:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        # -- Load observation normalizer if used
        if self.empirical_normalization:
            if resumed_training:
                # if a previous training is resumed, the actor/student normalizer is loaded for the actor/student
                # and the critic/teacher normalizer is loaded for the critic/teacher
                self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["privileged_obs_norm_state_dict"])
            else:
                # if the training is not resumed but a model is loaded, this run must be distillation training following
                # an rl training. Thus the actor normalizer is loaded for the teacher model. The student's normalizer
                # is not loaded, as the observation space could differ from the previous rl training.
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
        # -- load optimizer if used
        if load_optimizer and resumed_training:
            # -- algorithm optimizer
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            # -- RND optimizer if used
            if self.alg.rnd:
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        # -- algorithm-owned extra state (see save)
        if resumed_training and hasattr(self.alg, "load_extra_state"):
            self.alg.load_extra_state(loaded_dict.get("alg_extra_state", {}))
        # -- load current learning iteration
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.policy.to(device)
        policy = self.alg.policy.act_inference
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x: self.alg.policy.act_inference(self.obs_normalizer(x))  # noqa: E731
        return policy

    def train_mode(self):
        # -- PPO
        self.alg.policy.train()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.train()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.train()
            self.privileged_obs_normalizer.train()

    def eval_mode(self):
        # -- PPO
        self.alg.policy.eval()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.eval()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.eval()
            self.privileged_obs_normalizer.eval()

    def add_git_repo_to_log(self, repo_file_path):
        self.git_status_repos.append(repo_file_path)

    """
    Helper functions.
    """

    def _configure_multi_gpu(self):
        """Configure multi-gpu training."""
        # check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # if not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.multi_gpu_cfg = None
            return

        # get rank and world size
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # make a configuration dictionary
        self.multi_gpu_cfg = {
            "global_rank": self.gpu_global_rank,  # rank of the main process
            "local_rank": self.gpu_local_rank,  # rank of the current process
            "world_size": self.gpu_world_size,  # total number of processes
        }

        # check if user has device specified for local rank
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        # validate multi-gpu configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(
                f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(
                f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )

        # initialize torch distributed
        torch.distributed.init_process_group(backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size)
        # set device to the local rank
        torch.cuda.set_device(self.gpu_local_rank)
