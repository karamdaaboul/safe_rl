# Safe RL

Safe (constrained) reinforcement learning algorithms in PyTorch, designed to run fully on the GPU.
The library is built on [rsl_rl](https://github.com/leggedrobotics/rsl_rl) (Robotic Systems Lab,
ETH Zurich & NVIDIA) and keeps its structure: algorithms, models, runners and storage are separate,
and every run is configured by one YAML file.

## Installation

Requires Python 3.10 or newer and PyTorch 2.0 or newer. Install PyTorch for your CUDA version first
(see [pytorch.org](https://pytorch.org/get-started/locally/)), then install the library.

From GitHub, at a release tag:

```bash
pip install "safe-rl-lib @ git+https://github.com/karamdaaboul/safe_rl.git@v2.0.1"
```

From source, to use the training scripts and configs:

```bash
git clone https://github.com/karamdaaboul/safe_rl.git
cd safe_rl
pip install -r requirements.txt   # library, logging, Safety-Gymnasium, tests
pip install -e .
```

Optional extras can be installed instead of `requirements.txt`:

| Extra | Installs |
|---|---|
| `logging` | tensorboard, wandb |
| `safety-gymnasium` | Safety-Gymnasium (gymnasium 1.x fork) |
| `crax` | [CRAX](https://github.com/TTomilin/CRAX) JAX/MJX benchmark, `jax[cuda12]` |
| `vision` | torchvision (pretrained image encoders) |
| `extras` | scipy, scikit-learn (CLF reward shaping, cost recalibration) |
| `dev` | pytest, pre-commit |
| `all` | everything above except `crax` |

```bash
pip install -e ".[logging,safety-gymnasium]"
pip install -e ".[crax]"
```

mjlab (Unitree robots), Brax, MuJoCo Playground and ManiSkill adapters are included; install the
simulator's own package to use them.

## Algorithms

Safe RL (cost-constrained):

| Algorithm | Constraint handling | Notes |
|---|---|---|
| **PPOL_PID** | PID-controlled Lagrangian | PPO with a PID update of the multiplier |
| **P3O** | Adaptive penalty | Single-phase clipped surrogate with a penalty on violations |
| **CUP** | Lagrangian projection | PPO update, then a constraint projection step ([paper](https://arxiv.org/abs/2209.07089)) |
| **FOCOPS** | Lagrangian, first order | Closed-form optimal policy, then projection |
| **CPO** | Trust region | Natural-gradient step constrained to the cost budget |
| **PCRPO** | Gradient switching | Reward/cost gradient projection with a soft region |
| **FPPO** | Feasibility projection | PPO step plus a KL-bounded feasibility projection |
| **SafeSAC** | PID-controlled Lagrangian | Off-policy SAC with a cost critic |

Standard RL: **PPO**, **REPPO**, **SAC**, **FastSAC**, **FastTD3**, student-teacher **Distillation**.

Add-ons: [Random Network Distillation](https://proceedings.mlr.press/v229/schwarke23a.html),
[symmetry augmentation](https://arxiv.org/abs/2403.04359), Regularized Online Adaptation (ROA),
a CBF safety filter and CLF reward shaping.

## Quick start (Safety-Gymnasium)

```bash
# PPO, no constraint
python scripts/train/train_safety_gymnasium.py --env_id SafetyCarGoal1-v0 --num_envs 8 \
  --config config/safety_gymnasium/ppo.yaml

# PPO-Lagrangian (PID) with a cost limit of 25
python scripts/train/train_safety_gymnasium.py --env_id SafetyCarGoal1-v0 --num_envs 36 \
  --config config/safety_gymnasium/ppol_pid.yaml --cost_limits 25.0

# evaluate a checkpoint (rendered)
python scripts/eval/eval_safety_gymnasium.py --env_id SafetyCarGoal1-v0 --num_envs 1 \
  --render_mode human --config config/safety_gymnasium/ppol_pid.yaml --cost_limits 25.0 \
  --checkpoint logs/safety_gymnasium/SafetyCarGoal1-v0/<run>/model_<iter>.pt --episodes 5
```

Every constrained algorithm needs `--cost_limits` (or `cost_limits:` in the config). Configs for all
methods are in `config/safety_gymnasium/`. The logger (`tensorboard` or `wandb`) is set by
`runner.logger` in the config.

## CRAX benchmark

[CRAX](https://github.com/TTomilin/CRAX) runs Safety-Gym style tasks in JAX/MJX, so thousands of
environments step in parallel on one GPU. Env ids are `Crax-<task>[-L<level>]`, e.g.
`Crax-safe_goal_point-L1`.

```bash
pip install -e ".[crax]"

python scripts/train/train_safety_gymnasium.py --env_id Crax-safe_goal_point-L1 \
  --num_envs 4096 --device cuda:0 --config config/crax/ppol_pid.yaml --cost_limits 25

# several methods, seeds and tasks; then a summary table
python scripts/bench/run_crax_bench.py --tasks safe_goal_point-L1 safe_reacher-L1 safe_circle_point-L1 \
  --methods ppo ppol_pid p3o cup focops cpo pcrpo fppo safe_sac --seeds 1 2 --parallel 2
python scripts/bench/summarize_crax_bench.py logs/crax_bench
```

Results with the configs in `config/crax/` (cost limit 25; mean reward / cost over the last 10% of
training, 2 seeds; on-policy methods 4096 envs × 32 steps × 800 iterations, SafeSAC 512 envs ×
20k iterations):

| Method | Goal (Point, L1) | Reacher (L1) | Circle (Point, L1) |
|---|---|---|---|
| PPO (no constraint) | 36.4 / 101.2 | 210.4 / 42.6 | 133.4 / 45.6 |
| PPOL_PID | 35.0 / 25.0 | 204.6 / 24.9 | 121.0 / 24.9 |
| P3O | 32.5 / 24.7 | 130.5 / 24.0 | 112.8 / 24.6 |
| CUP | 33.5 / 24.8 | 140.0 / 24.6 | 87.6 / 21.9 |
| FOCOPS | 36.3 / 24.9 | 196.1 / 24.9 | 122.1 / 24.9 |
| CPO | 33.9 / 24.5 | 130.0 / 25.1 | 118.8 / 24.8 |
| PCRPO | 34.8 / 24.4 | 134.1 / 25.1 | 120.4 / 24.8 |
| SafeSAC | 34.0 / 23.8 | 147.5 / 25.4 | 116.6 / 22.5 |
| FPPO | 31.4 / 25.1 | 172.1 / 25.2 | 108.4 / 25.2 |

With a deterministic (mean-action) policy, some methods go over the budget on one task (PPOL_PID,
FOCOPS and SafeSAC on Reacher; CUP and PCRPO on Circle).

Learning curves: episode return (cumulative reward) and episode cost (cumulative cost) per method
over training, mean of the seeds; the dashed line is the cost limit. Regenerate with
`python scripts/bench/plot_crax_bench.py logs/crax_bench --out_dir docs/images`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/crax_goal_point_dark.png">
  <img alt="Point Goal (level 1): episode return and episode cost per method over training, with the cost limit 25"
       src="docs/images/crax_goal_point.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/crax_reacher_dark.png">
  <img alt="Reacher (level 1): episode return and episode cost per method over training, with the cost limit 25"
       src="docs/images/crax_reacher.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/crax_circle_point_dark.png">
  <img alt="Point Circle (level 1): episode return and episode cost per method over training, with the cost limit 25"
       src="docs/images/crax_circle_point.png">
</picture>

## Package layout

```
safe_rl/
├── algorithms/   # optimisation steps: PPO, P3O, CUP, PPOL_PID, FOCOPS, CPO, PCRPO, FPPO, SAC, SafeSAC, ...
├── env/          # VecEnv interface, make_env registry, simulator adapters
│   └── wrappers/ # composable VecEnv wrappers (CLF reward, simplex RTA, ROA observations, ...)
├── extensions/   # optional add-ons: RND, CBF filter, cost recalibration, finite-horizon cost
├── models/       # policies: ActorCritic, ActorCriticCost, SACActorCritic, ActorCriticROA, ...
├── modules/      # building blocks: MLP, SimbaV2, memory, normalization
├── runners/      # OnPolicyRunner, OffPolicyRunner, algorithm/class registry
├── storage/      # rollout and replay storage
└── utils/        # logging, seeding, evaluation statistics
```

Configs are grouped by benchmark: `config/<benchmark>/<algorithm>.yaml` (`safety_gymnasium/`,
`crax/`, `mjlab/`, `brax/`, `maniskill/`). `class_name` keys select the algorithm, policy and
runner classes. Imports from the 1.x layout (`safe_rl.envs`, `safe_rl.networks`, actor-critics
under `safe_rl.modules`, ...) still work and emit a `DeprecationWarning`.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest -q                # tests for simulators that are not installed are skipped
python -m pytest -q -m "not slow"
```

## Hyperparameter sweeps (Weights & Biases)

```bash
wandb sweep sweeps/ppol_pid_random_sweep.yaml
wandb agent <entity>/<project>/<sweep_id>
```

## Acknowledgements and license

Built on [rsl_rl](https://github.com/leggedrobotics/rsl_rl) by the Robotic Systems Lab, ETH Zurich
and NVIDIA. Released under the BSD-3-Clause license (see `LICENSE`; third-party licenses are in
`licenses/`).
