# Safe RL

A fast and simple implementation of safe reinforcement learning algorithms, designed to run fully on GPU.
This code is built on top of the [rsl_rl](https://github.com/leggedrobotics/rsl_rl) library and extends it with safe RL capabilities for constrained optimization problems.

## Implemented Algorithms

This library implements on-policy and off-policy reinforcement learning, including cost-constrained algorithms.

### Standard RL Algorithms

* **PPO** (Proximal Policy Optimization) - The foundation algorithm for policy optimization
* **REPPO**, **REPPODIME** - Replay-enhanced policy optimization with Gaussian or diffusion policies
* **SAC**, **FastSAC**, **FastTD3** - Off-policy actor-critic methods
* **Student-Teacher Distillation** - Knowledge transfer from teacher to student policies

### Safe RL Algorithms

* **P3O** (Penalized Proximal Policy Optimization) - Safe RL using adaptive penalty methods for constraint handling
* **CUP** (Constrained Update Projection) - Two-phase safe RL with Lagrangian constraint projection ([Paper](https://arxiv.org/abs/2209.07089))
* **PPOL_PID** (PPO Lagrangian with PID Controller) - Safe RL using Lagrangian multipliers updated via PID control
* **FOCOPS** (First-Order Constrained Optimization in Policy Space) - Lagrangian, first-order projection
* **CPO** (Constrained Policy Optimization) - Trust-region step with a cost constraint
* **PCRPO** (Penalized Constrained Reward Policy Optimization) - Reward/cost gradient switching
* **FPPO** (Feasibility-projected PPO) - PPO step followed by a KL-bounded feasibility projection
* **SafeSAC** (SAC with a PID-Lagrangian cost critic) - Off-policy constrained learning

The MPO/CVPO family (MPO, MPODIME, CVPO, CVPOPerState, FHDCMPO and variants), PCPO and RCPPO live
on branch `cvpo-mpo-family`.

### Algorithm Comparison

| Algorithm | Constraint Method | Key Feature |
|-----------|------------------|-------------|
| **P3O** | Adaptive penalty | Simple, single-phase update with adaptive κ |
| **CUP** | Lagrangian projection | Two-phase: PPO update → constraint projection |
| **PPOL_PID** | PID-controlled Lagrangian | Smooth constraint tracking with PID controller |
| **FOCOPS** | Lagrangian, first-order | Closed-form optimal policy, then projection |
| **CPO** | Trust region | Natural-gradient step constrained to the cost budget |
| **PCRPO** | Gradient switching | Reward/cost gradient projection with a soft region |
| **FPPO** | Feasibility projection | PPO predictor step + KL-bounded projection |
| **SafeSAC** | PID-controlled Lagrangian | Off-policy SAC with a cost critic |

### Additional Features

* [Random Network Distillation (RND)](https://proceedings.mlr.press/v229/schwarke23a.html) - Encourages exploration by adding
  a curiosity driven intrinsic reward.
* [Symmetry-based Augmentation](https://arxiv.org/abs/2403.04359) - Makes the learned behaviors more symmetrical.

Training and evaluation share algorithm routing in `safe_rl/runners/registry.py`. Safe algorithms require cost signals and cost limits; reward-only algorithms can use the same environment adapters.

We welcome contributions from the community. Please check our contribution guidelines for more
information.

**Built on**: [rsl_rl](https://github.com/leggedrobotics/rsl_rl) by Robotic Systems Lab, ETH Zurich & NVIDIA <br/>
**Extended for**: Safe Reinforcement Learning with multiple constraints handling capabilities



## Package layout

The package follows the [rsl_rl](https://github.com/leggedrobotics/rsl_rl) layout:

```
safe_rl/
├── algorithms/   # optimisation steps: PPO, P3O, CUP, PPOL_PID, FOCOPS, CPO, PCRPO, FPPO, SAC, SafeSAC
├── env/          # VecEnv interface, make_env registry, simulator adapters
│   └── wrappers/ # composable VecEnv wrappers (CLF reward, simplex RTA, horizon features, ...)
├── extensions/   # optional add-ons: RND, CBF / reachability filters, cost scaling, λ controllers
├── models/       # policies: ActorCritic, ActorCriticCost, SACActorCritic, SafeActorCritic, ...
├── modules/      # building blocks: MLP, SimbaV2, memory, normalization, DIME diffusion nets
├── runners/      # OnPolicyRunner, OffPolicyRunner, algorithm/class registry
├── storage/      # rollout and replay storage
└── utils/        # logging, seeding, evaluation statistics
```

`tests/` mirrors the package (`tests/algorithms/`, `tests/env/`, ...). Configs are grouped by
benchmark: `config/<benchmark>/<algorithm>.yaml` (`safety_gymnasium/`, `crax/`, `mjlab/`, `brax/`,
`maniskill/`); research variants live in `config/experiments/<topic>/`.

Imports from the old layout (`safe_rl.envs`, `safe_rl.networks`, `safe_rl.common`, `safe_rl.cbf`,
`safe_rl.filters`, `safe_rl.analysis`, actor-critics under `safe_rl.modules`) still work through
`safe_rl/_compat.py` and emit a `DeprecationWarning`; new code should use the paths above.

## Setup

Clone this repository and installing it with:

```bash
git clone git@git.algoryx.se:algoryx/external/xscave/safe-rl.git
cd safe_rl
pip install -e .
```

The package supports the following logging frameworks which can be configured through `logger`:

* Tensorboard: https://www.tensorflow.org/tensorboard/
* Weights & Biases: https://wandb.ai/site

For a demo configuration of PPO, please check [config/safety_gymnasium/ppo.yaml](config/safety_gymnasium/ppo.yaml).

Optional simulators are extras: `pip install -e ".[safety-gymnasium]"`, `pip install -e ".[crax]"`,
`pip install -e ".[dev]"` (tests).

## Safety-Gymnasium usage

This repo includes a minimal wrapper and scripts to train/evaluate on
[Safety-Gymnasium](https://safety-gymnasium.readthedocs.io/en/latest/).

Install Safety-Gymnasium:

```bash
pip install safety-gymnasium
```

Train PPO (standard RL):

```bash
python scripts/train/train_safety_gymnasium.py \
  --env_id SafetyCarGoal1-v0 \
  --num_envs 8 \
  --config config/safety_gymnasium/ppo.yaml
```

Train P3O (safe RL with adaptive penalty):

```bash
python scripts/train/train_safety_gymnasium.py \
  --env_id SafetyCarGoal1-v0 \
  --num_envs 36 \
  --config config/safety_gymnasium/p3o.yaml \
  --cost_limits 25.0
```

Train CUP (safe RL with Lagrangian constraint projection):

```bash
python scripts/train/train_safety_gymnasium.py \
  --env_id SafetyCarGoal1-v0 \
  --num_envs 36 \
  --config config/safety_gymnasium/cup.yaml \
  --cost_limits 25.0
```

Train PPOL-PID (safe RL with PID-controlled Lagrangian):

```bash
python scripts/train/train_safety_gymnasium.py \
  --env_id SafetyCarGoal1-v0 \
  --num_envs 36 \
  --config config/safety_gymnasium/ppol_pid.yaml \
  --cost_limits 25.0
```

Evaluate a trained policy (single env, rendered):

```bash
python scripts/eval/eval_safety_gymnasium.py \
  --env_id SafetyCarGoal1-v0 \
  --num_envs 1 \
  --render_mode human \
  --config config/safety_gymnasium/ppo.yaml \
  --checkpoint logs/safety_gymnasium/SafetyCarGoal1-v0/<run>/model_<iter>.pt \
  --episodes 5
```


## CRAX usage

[CRAX](https://github.com/TTomilin/CRAX) runs Safety-Gym style tasks in JAX/MJX on the GPU, so
thousands of environments step in parallel. Env ids are `Crax-<crax_env_name>[-L<level>]`, e.g.
`Crax-safe_goal_point-L1`, `Crax-safe_reacher`, `Crax-safe_velocity_ant-L2`. JAX and torch share the
GPU (memory is allocated lazily).

```bash
pip install -e ".[crax]"          # or: pip install -e /path/to/CRAX[train]

# PPO-Lagrangian (PID) with the CRAX paper's budget of 25
python scripts/train/train_safety_gymnasium.py --env_id Crax-safe_goal_point-L1 \
  --num_envs 4096 --device cuda:0 --config config/crax/ppol_pid.yaml --cost_limits 25

# deterministic evaluation over 128 episodes (CRAX protocol)
python scripts/eval/eval_safety_gymnasium.py --env_id Crax-safe_goal_point-L1 --num_envs 128 \
  --episodes 128 --device cuda:0 --config config/crax/ppol_pid.yaml --cost_limits 25 \
  --checkpoint logs/safety_gymnasium/Crax-safe_goal_point-L1/PPOL_PID/<run>/model_800.pt
```

Benchmark several methods, seeds and tasks (train, then evaluate each final checkpoint):

```bash
python scripts/bench/run_crax_bench.py --tasks safe_goal_point-L1 \
  --methods ppo ppol_pid p3o cup focops cpo pcpo pcrpo fppo --seeds 1 2 3 --parallel 3
python scripts/bench/summarize_crax_bench.py logs/crax_bench
```

The adapter staggers the first episodes (rsl_rl's `init_at_random_ep_len`) because CRAX resets all
envs together; without it every episode ends on the same step and Lagrangian controllers act on a
stale episodic cost. It also returns the true pre-reset observation in
`extras["final_observation"]` for off-policy time-out bootstrapping.

## Hyperparameter sweeps with Weights & Biases

Safety-Gymnasium PPOL-PID sweep:

```bash
wandb sweep sweeps/ppol_pid_random_sweep.yaml
wandb agent USERNAME/PROJECT/SWEEP_ID
```

Other available sweeps include `sweeps/p3o_hlgauss_sweep.yaml` for Safety-Gymnasium
and `sweeps/safe_ppo_sweep.yaml` for the optional Isaac integration.

Notes:
- Ensure you are logged in: `wandb login`
- Replace `USERNAME/PROJECT` with your W&B entity and project.
- Run multiple `wandb agent` processes (or on multiple machines) for parallel sweeps.


## Local checks

```bash
python scripts/train/train_safety_gymnasium.py --help
python scripts/eval/eval_safety_gymnasium.py --help
python -m pytest -q tests/test_imports.py tests/test_config_resolution.py tests/runners/test_runner_registry.py
python -m pytest -q            # full suite; simulator-specific tests skip when the simulator is absent
python -m pytest -q -m "not slow"
```

Environment-specific checks require their optional simulator dependencies. The core
library includes adapters for Safety-Gymnasium, CRAX, mjlab/Unitree, Brax, MuJoCo Playground,
and ManiSkill.
