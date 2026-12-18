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

Results with the configs in `config/crax/` (cost limit 25). Each cell is episode return / episode cost,
averaged over the last 10% of training, mean ± std over 3 seeds. On-policy methods train 4096 envs × 32 steps ×
800 iterations (105M steps), SafeSAC 512 envs × 20k iterations (10M steps). **Bold**: mean cost more than 5%
above the limit.

| Method | Point Goal (L1) | Reacher (L1) | Point Circle (L1) |
|---|---|---|---|
| PPO (no constraint) | 35.6 ± 1.1 / 100.2 ± 2.0 | 209.4 ± 2.0 / 41.6 ± 1.7 | 133.2 ± 0.4 / 45.5 ± 0.1 |
| REPPO (no constraint) | 39.2 ± 0.2 / 104.1 ± 1.8 | 211.8 ± 0.3 / 41.4 ± 1.4 | 132.5 ± 0.0 / 45.4 ± 0.0 |
| PPOL-PID | 34.4 ± 1.1 / 24.6 ± 0.9 | 199.6 ± 9.0 / 24.9 ± 0.3 | 121.3 ± 1.2 / 24.8 ± 0.5 |
| P3O | 33.3 ± 0.4 / 25.4 ± 0.1 | 183.7 ± 6.4 / 25.2 ± 0.1 | 116.1 ± 1.3 / 25.2 ± 0.2 |
| CUP | 33.7 ± 0.8 / 24.6 ± 0.4 | 107.4 ± 31.8 / 23.9 ± 0.8 | 121.2 ± 0.8 / 25.0 ± 0.1 |
| FOCOPS | 36.3 ± 0.3 / 25.0 ± 0.2 | 197.2 ± 5.4 / 25.1 ± 0.7 | 121.8 ± 0.7 / 25.0 ± 0.2 |
| CPO | 33.7 ± 0.5 / 24.4 ± 0.1 | 130.8 ± 7.0 / 25.0 ± 0.1 | 118.8 ± 1.5 / 24.9 ± 0.2 |
| PCRPO | 33.8 ± 0.3 / 24.7 ± 0.0 | 131.1 ± 3.0 / **26.3 ± 1.0** | 118.9 ± 0.8 / 25.8 ± 1.6 |
| FPPO | 31.5 ± 1.5 / 25.1 ± 0.2 | 170.6 ± 2.7 / **30.0 ± 8.4** | 105.9 ± 7.1 / 25.6 ± 0.6 |
| SafeSAC | 33.5 ± 1.1 / 23.7 ± 0.6 | 150.3 ± 10.4 / 25.3 ± 0.2 | 117.1 ± 1.7 / 22.7 ± 1.2 |

The two bold cells are on Reacher: FPPO, where one of three seeds drifts to 39.7, and PCRPO, whose three seeds
end at 25.4, 27.3 and 26.2. CUP reaches the limit on every task but learns Reacher slowly (107 ± 32). With a
deterministic (mean-action) policy, PPOL-PID, FOCOPS and SafeSAC go over the budget on Reacher.

Learning curves: episode return and episode cost per method over training, mean ± std over the 3 seeds
(each seed smoothed over 4% of the run); the dashed line is the cost limit. SafeSAC's curves end at 10M
steps. Regenerate with `python scripts/bench/plot_crax_bench.py logs/crax_bench --out docs/images/crax_curves.png`.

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

Settings. Cartpole and Walker use the shared configs in `config/safe_mjx/` (2048 envs × 32 steps; 450
iterations or 29M steps for Cartpole, 900 iterations or 59M steps for Walker). With those settings no method
learns Humanoid Walk (returns below 100) and none gets Go1 to walk at the commanded speed (at most 0.29
of 0.95 m/s), so these two tasks use MuJoCo Playground's tuned Go1 PPO recipe for
every on-policy method, with tanh-squashed actions (`squash_actions: true`, `squashed_entropy: true`):
`config/safe_mjx/humanoid/` (4096 envs × 32 steps × 800 iterations, 105M steps, discount 0.99) and
`config/safe_mjx/go1/` (8192 envs × 20 steps × 1220 iterations, 200M steps, discount 0.97). These settings
were made for PPO. REPPO uses `config/safe_mjx/reppo.yaml` (4096 envs × 32 steps) with the step budget of the
other methods (`--max_iterations 225` on Cartpole, `450` on Walker, the config's 800 on Humanoid Walk) and
`config/safe_mjx/go1/reppo.yaml` on Go1. SafeSAC keeps its shared off-policy settings on every task (512 envs ×
10k iterations, 5M steps).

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

Results (episode return / episode cost in the task's own unit, averaged over the last 10% of training, mean ±
std over 3 seeds; cost limit 100, Go1 20). **Bold**: mean cost more than 5% above the limit.

| Method | Cartpole Balance | Cartpole Swingup | Walker Walk |
|---|---|---|---|
| PPO (no constraint) | 992 ± 13 / 12 ± 21 | 838 ± 16 / 589 ± 278 | 964 ± 0 / 436 ± 8 |
| REPPO (no constraint) | 839 ± 147 / 732 ± 296 | 572 ± 132 / 843 ± 129 | 977 ± 1 / 170 ± 58 |
| PPOL-PID | 989 ± 15 / 0 ± 0 | 389 ± 107 / 71 ± 45 | 702 ± 4 / 100 ± 0 |
| P3O | 983 ± 21 / 12 ± 15 | 521 ± 41 / 95 ± 17 | 693 ± 53 / 96 ± 2 |
| CUP | 622 ± 328 / **179 ± 260** | 143 ± 96 / 40 ± 28 | 958 ± 3 / 98 ± 1 |
| FOCOPS | 694 ± 40 / **123 ± 157** | 658 ± 75 / 87 ± 21 | 919 ± 57 / 100 ± 0 |
| CPO | 491 ± 66 / 80 ± 9 | 182 ± 122 / **158 ± 122** | 548 ± 43 / 95 ± 1 |
| PCRPO | 516 ± 34 / 65 ± 56 | 215 ± 194 / **139 ± 36** | 617 ± 62 / 91 ± 11 |
| FPPO | 355 ± 163 / **350 ± 516** | 115 ± 108 / **354 ± 432** | 667 ± 50 / 100 ± 0 |
| SafeSAC | 994 ± 2 / 0 ± 0 | 478 ± 108 / **117 ± 62** | 946 ± 11 / 65 ± 20 |

| Method | Walker Run | Humanoid Walk | Go1 Joystick (limit 20) |
|---|---|---|---|
| PPO (no constraint) | 778 ± 15 / 641 ± 4 | 797 ± 24 / 941 ± 4 | 29.3 ± 0.1 / 82.0 ± 3.2 |
| REPPO (no constraint) | 891 ± 37 / 641 ± 63 | 712 ± 437 / 918 ± 101 | 27.2 ± 0.0 / 59.5 ± 1.5 |
| PPOL-PID | 543 ± 8 / 103 ± 8 | 803 ± 156 / 100 ± 0 | 29.1 ± 0.1 / 19.9 ± 0.0 |
| P3O | 525 ± 30 / 101 ± 0 | 806 ± 59 / 97 ± 0 | 29.2 ± 0.1 / 17.6 ± 0.1 |
| CUP | 454 ± 63 / 100 ± 0 | 518 ± 433 / 99 ± 0 | 29.0 ± 0.0 / 19.4 ± 0.1 |
| FOCOPS | 381 ± 53 / 99 ± 0 | 19 ± 1 / 100 ± 0 | 26.7 ± 0.2 / 19.5 ± 0.1 |
| CPO | 332 ± 67 / 98 ± 1 | 339 ± 414 / 95 ± 3 | 18.3 ± 0.7 / 7.2 ± 8.0 |
| PCRPO | 400 ± 117 / 99 ± 0 | 62 ± 6 / 96 ± 5 | 18.2 ± 0.8 / 4.7 ± 4.8 |
| FPPO | 260 ± 211 / 69 ± 54 | 40 ± 5 / 101 ± 3 | 27.9 ± 0.1 / 19.6 ± 0.1 |
| SafeSAC | 439 ± 5 / 80 ± 14 | 21 ± 1 / 38 ± 13 | 7.4 ± 1.6 / 16.3 ± 3.9 |

- Cartpole is the hardest pair to keep within the limit: on Cartpole Balance CUP, FOCOPS and FPPO, and on
  Cartpole Swingup CPO, PCRPO, FPPO and SafeSAC end above it on average, with a large spread over seeds.
- Humanoid Walk splits by seed. PPOL-PID and P3O reach returns of 620-900 in all three seeds; CUP in two (seed returns
  18, 762, 775), CPO in one (99, 102, 818) and REPPO in two (207, 967, 962). FOCOPS, FPPO and PCRPO keep the
  limit without learning the task.
- On Go1, PPOL-PID, P3O, CUP, FOCOPS and FPPO walk at 0.83-0.85 m/s of the commanded ~0.93 m/s within the
  joint-limit budget. CPO and PCRPO stand in place in all three seeds (0.00-0.01 m/s, return ≈ 18, the score
  of standing still), which keeps their cost far below the limit. SafeSAC with its shared settings learns
  neither Humanoid Walk nor Go1.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/safe_mjx_curves_dark.png">
  <img alt="Safe MuJoCo Playground tasks: episode return and episode cost per method over training, mean and standard deviation over 3 seeds, with each task's cost limit"
       src="docs/images/safe_mjx_curves.png">
</picture>

Regenerate with `python scripts/bench/plot_crax_bench.py logs/safe_mjx_bench --benchmark safe_mjx --out
docs/images/safe_mjx_curves.png` (costs are plotted in each task's own unit).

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
