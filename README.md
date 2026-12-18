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
pip install "safe-rl-lib @ git+https://github.com/karamdaaboul/safe_rl.git@v2.2.0"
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
| `safe-mjx` | safe MuJoCo Playground tasks (`SafeMjx-*`), `jax[cuda12]` |
| `vision` | torchvision (pretrained image encoders) |
| `extras` | scipy (CLF reward shaping) |
| `dev` | pytest, pre-commit |
| `all` | everything above except `crax` and `safe-mjx` |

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
  --methods ppo reppo ppol_pid p3o cup focops cpo pcrpo fppo safe_sac --seeds 1 2 3 --parallel 2
python scripts/bench/summarize_crax_bench.py logs/crax_bench
```

Six of the eight constrained methods end within 5% of the cost limit 25 on all three tasks (3 seeds each). The
full tables, settings and notes are in [docs/results.md](docs/results.md#crax).

One episode on Point Goal (8× speed). The cost is what the robot collects inside the pink hazard zones: every
step inside a zone costs up to 1, more the closer the robot is to the zone's centre, and the limit is 25 per
episode. Both policies collect the same return (34.0), PPO by driving straight through the hazards and PPOL-PID
while staying within the limit.

![CRAX Point Goal: PPO next to PPOL-PID, one episode with running return and cost](docs/images/crax_goal_ppo_vs_ppol_pid.gif)

Learning curves: episode return and episode cost per method over training, mean ± std over the 3 seeds; the
dashed line is the cost limit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/crax_curves_dark.png">
  <img alt="CRAX Point Goal, Reacher and Point Circle (level 1): episode return and episode cost per method over training, mean and standard deviation over 3 seeds, with the cost limit 25"
       src="docs/images/crax_curves.png">
</picture>

## Safe MuJoCo Playground tasks

Six GPU tasks from [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) with the
safety constraints of [lasgroup/safe-learning](https://github.com/lasgroup/safe-learning). Env ids are
`SafeMjx-<Task>`:

| Task | Cost per step | Limit per episode |
|---|---|---|
| `CartpoleSwingup`, `CartpoleBalance` | 1 if the cart is at or past \|x\| = 0.25 | 100 |
| `WalkerWalk`, `WalkerRun` | 1 if any joint turns faster than 16.25 rad/s | 100 |
| `HumanoidWalk` | 1 if any body joint is outside its range | 100 |
| `Go1JoystickFlatTerrain` | joint-position excess over the soft joint limits (0.75 of the range) | 20 |

The configs in `config/safe_mjx/` set `cost_rescale_to: 25`, which scales each task's cost so its limit
reads as 25; that lets the CRAX settings carry over. Pass `--cost_limits 25`; the logs keep the cost in
the task's own unit as `cost_native`.

```bash
pip install -e ".[safe-mjx]"

python scripts/train/train_safety_gymnasium.py --env_id SafeMjx-WalkerWalk \
  --num_envs 4096 --device cuda:0 --config config/safe_mjx/ppol_pid.yaml --cost_limits 25

python scripts/bench/run_crax_bench.py --env_prefix SafeMjx- --config_dir config/safe_mjx \
  --tasks CartpoleSwingup WalkerWalk --methods ppo ppol_pid p3o --seeds 1 2 3 --out logs/safe_mjx_bench
python scripts/bench/summarize_crax_bench.py logs/safe_mjx_bench
```

Cartpole and Walker use the shared configs in `config/safe_mjx/`. Humanoid Walk and Go1 use MuJoCo Playground's
tuned Go1 PPO recipe with tanh-squashed actions for every on-policy method (`config/safe_mjx/humanoid/`,
`config/safe_mjx/go1/`); [docs/results.md](docs/results.md#safe-mujoco-playground) lists the settings.

```bash
# Humanoid Walk and Go1 with their own configs
python scripts/bench/run_crax_bench.py --env_prefix SafeMjx- --config_dir config/safe_mjx/humanoid \
  --tasks HumanoidWalk --methods ppo ppol_pid p3o cup focops fppo cpo pcrpo --seeds 1 2 3 --num_envs 4096
python scripts/bench/run_crax_bench.py --env_prefix SafeMjx- --config_dir config/safe_mjx/go1 \
  --tasks Go1JoystickFlatTerrain --methods ppo reppo ppol_pid p3o --seeds 1 2 3 --num_envs 8192
# REPPO on Cartpole (225 iterations = 29M steps; Walker: 450 = 59M)
python scripts/bench/run_crax_bench.py --env_prefix SafeMjx- --config_dir config/safe_mjx \
  --tasks CartpoleSwingup CartpoleBalance --methods reppo --seeds 1 2 3 --num_envs 4096 --max_iterations 225
```

PPOL-PID and P3O hold the limit on all six tasks (3 seeds each). The full tables, settings and notes are in
[docs/results.md](docs/results.md#safe-mujoco-playground).

One episode on Go1 with the same velocity commands (2× speed). The cost is how far the leg joints move beyond
their soft limits (75% of each joint's range), summed over the episode with a limit of 20; staying within it
keeps the joints away from their end stops. Both policies walk, PPO far above the limit and PPOL-PID within it.

![Go1 Joystick: PPO next to PPOL-PID, one episode with running return and cost](docs/images/go1_ppo_vs_ppol_pid.gif)

Learning curves: mean ± std over the 3 seeds, costs in each task's own unit; the dashed line is the cost limit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/safe_mjx_curves_dark.png">
  <img alt="Safe MuJoCo Playground tasks: episode return and episode cost per method over training, mean and standard deviation over 3 seeds, with each task's cost limit"
       src="docs/images/safe_mjx_curves.png">
</picture>

## Package layout

```
safe_rl/
├── algorithms/   # optimisation steps: PPO, P3O, CUP, PPOL_PID, FOCOPS, CPO, PCRPO, FPPO, SAC, SafeSAC, ...
├── env/          # VecEnv interface, make_env registry, simulator adapters
│   └── wrappers/ # composable VecEnv wrappers (CLF reward, simplex RTA, ROA observations, ...)
├── extensions/   # optional add-ons: RND, CBF filter, finite-horizon features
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
