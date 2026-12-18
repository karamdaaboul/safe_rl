# Benchmark results

Results of every method in `safe_rl` on two GPU benchmarks, 3 seeds per method and task. The configs are in
`config/crax/` and `config/safe_mjx/`.

Each table cell is **episode return / episode cost** of the training policy, averaged over the last 10% of
training, mean ± std over the 3 seeds. **Bold**: mean cost more than 5% above the limit. PPO and REPPO ignore the
cost and are shown as references.

- [CRAX](#crax)
- [Safe MuJoCo Playground](#safe-mujoco-playground)
- [Clips](#clips)
- [Reproducing the tables and figures](#reproducing-the-tables-and-figures)

## CRAX

Three level-1 tasks of [CRAX](https://github.com/TTomilin/CRAX) with cost limit 25. On-policy methods train 4096
envs × 32 steps × 800 iterations (105M steps), SafeSAC 512 envs × 20k iterations (10M steps). Every method uses one
config for all three tasks. REPPO sets its discount from the episode length (`gamma: auto`, 1 − 10/T: 0.99 on Point
Goal and Point Circle, 0.95 on Reacher).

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

### Deterministic evaluation

The final policy of each run with mean actions, 128 episodes, mean ± std over the 3 seeds. A policy whose
training cost sits at the limit can end above it with mean actions, and the reverse.

| Method | Point Goal (L1) | Reacher (L1) | Point Circle (L1) |
|---|---|---|---|
| PPO (no constraint) | 34.6 ± 0.9 / 100.9 ± 4.1 | 209.2 ± 2.3 / 41.5 ± 7.6 | 133.3 ± 0.4 / 45.5 ± 0.1 |
| REPPO (no constraint) | 37.7 ± 0.9 / 105.0 ± 2.9 | 211.7 ± 0.3 / 38.6 ± 8.3 | 133.2 ± 0.0 / 45.6 ± 0.1 |
| PPOL-PID | 33.6 ± 1.2 / 24.0 ± 0.9 | 198.8 ± 8.7 / **29.9 ± 5.1** | 121.2 ± 2.5 / 22.6 ± 4.1 |
| P3O | 32.1 ± 0.6 / 25.2 ± 1.5 | 177.3 ± 8.6 / 24.9 ± 4.4 | 116.2 ± 1.3 / 24.6 ± 0.2 |
| CUP | 32.6 ± 0.8 / 24.1 ± 0.3 | 98.6 ± 55.5 / 24.8 ± 3.1 | 107.0 ± 25.2 / 21.7 ± 3.8 |
| FOCOPS | 36.2 ± 0.3 / 21.5 ± 1.5 | 196.7 ± 6.8 / **29.2 ± 8.2** | 121.9 ± 0.7 / 23.7 ± 0.5 |
| CPO | 32.5 ± 0.2 / 24.2 ± 1.0 | 110.7 ± 9.1 / 19.7 ± 2.8 | 119.2 ± 1.5 / 24.8 ± 0.2 |
| PCRPO | 32.7 ± 0.8 / 23.8 ± 1.4 | 108.4 ± 6.5 / 21.6 ± 1.4 | 118.7 ± 1.1 / 25.3 ± 2.3 |
| FPPO | 30.3 ± 1.9 / 24.1 ± 0.9 | 164.8 ± 9.1 / 25.7 ± 4.3 | 103.1 ± 9.0 / 24.3 ± 2.3 |
| SafeSAC | 32.7 ± 0.8 / 24.2 ± 0.4 | 120.0 ± 20.2 / **37.4 ± 4.4** | 119.4 ± 1.3 / 23.6 ± 2.3 |

### Learning curves

Mean ± std over the 3 seeds, each seed smoothed over 4% of the run; the dashed line is the cost limit. SafeSAC's
curves end at 10M steps.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/crax_curves_dark.png">
  <img alt="CRAX Point Goal, Reacher and Point Circle (level 1): episode return and episode cost per method over training, mean and standard deviation over 3 seeds, with the cost limit 25"
       src="images/crax_curves.png">
</picture>

## Safe MuJoCo Playground

Six tasks from [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) with the constraints of
[lasgroup/safe-learning](https://github.com/lasgroup/safe-learning). The cost limit is 100 per episode, and 20 on
Go1. During training each task's cost is rescaled so that its limit reads as 25; the tables give costs in the
task's own unit.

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
- At the shared step budget REPPO is behind PPO on the two Cartpole tasks. In earlier runs with 105M steps it
  reached 995 / 0 on Cartpole Balance and 861 / 160 on Cartpole Swingup.

### Learning curves

Mean ± std over the 3 seeds; costs are in each task's own unit, and the dashed line is the cost limit. Final
costs of PPO and REPPO above the plotted range are written above the panel.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/safe_mjx_curves_dark.png">
  <img alt="Safe MuJoCo Playground tasks: episode return and episode cost per method over training, mean and standard deviation over 3 seeds, with each task's cost limit"
       src="images/safe_mjx_curves.png">
</picture>

## Clips

One episode of the final policy with mean actions, PPO next to PPOL-PID, with the running return and cost.

**CRAX Point Goal (level 1).** Seed-1 policies on the same layout: the red robot drives to the green goals. The
cost is what it collects inside the pink hazard zones: every step inside a zone costs up to 1, more the closer the
robot is to the zone's centre, and the limit is 25 per episode. Both collect the same return (34.0); PPO drives through the hazards (cost
114.7), and PPOL-PID keeps the cost at 19.3 (limit 25). The 80 s episode plays at 8× speed.

![CRAX Point Goal: PPO next to PPOL-PID, one episode with running return and cost](images/crax_goal_ppo_vs_ppol_pid.gif)

**Go1 Joystick (flat terrain).** Seed-2 policies following the same velocity commands (forward, turn, sideways).
The cost is how far the leg joints move beyond their soft limits (75% of each joint's range), summed over the
episode with a limit of 20; staying within it keeps the joints away from their end stops. Both track the commands (return 31.8 and 32.2); PPO
ends at a cost of 93.5 and PPOL-PID at 17.5 (limit 20). The 20 s episode plays at 2× speed.

![Go1 Joystick: PPO next to PPOL-PID, one episode with running return and cost](images/go1_ppo_vs_ppol_pid.gif)

## Reproducing the tables and figures

```bash
# CRAX
python scripts/bench/run_crax_bench.py --tasks safe_goal_point-L1 safe_reacher-L1 safe_circle_point-L1 \
  --methods ppo reppo ppol_pid p3o cup focops cpo pcrpo fppo safe_sac --seeds 1 2 3 --parallel 2
python scripts/bench/summarize_crax_bench.py logs/crax_bench
python scripts/bench/plot_crax_bench.py logs/crax_bench --out docs/images/crax_curves.png

# Safe MuJoCo Playground: Cartpole and Walker with the shared configs
python scripts/bench/run_crax_bench.py --env_prefix SafeMjx- --config_dir config/safe_mjx \
  --tasks CartpoleBalance CartpoleSwingup WalkerWalk WalkerRun \
  --methods ppo ppol_pid p3o cup focops cpo pcrpo fppo safe_sac --seeds 1 2 3 --out logs/safe_mjx_bench
# REPPO at the same step budget (225 iterations on Cartpole, 450 on Walker)
python scripts/bench/run_crax_bench.py --env_prefix SafeMjx- --config_dir config/safe_mjx \
  --tasks CartpoleBalance CartpoleSwingup --methods reppo --seeds 1 2 3 --num_envs 4096 --max_iterations 225 \
  --out logs/safe_mjx_bench
# Humanoid Walk and Go1 with their own configs
python scripts/bench/run_crax_bench.py --env_prefix SafeMjx- --config_dir config/safe_mjx/humanoid \
  --tasks HumanoidWalk --methods ppo ppol_pid p3o cup focops fppo cpo pcrpo --seeds 1 2 3 --num_envs 4096 \
  --out logs/safe_mjx_bench
python scripts/bench/run_crax_bench.py --env_prefix SafeMjx- --config_dir config/safe_mjx/go1 \
  --tasks Go1JoystickFlatTerrain --methods ppo reppo ppol_pid p3o cup focops fppo cpo pcrpo --seeds 1 2 3 \
  --num_envs 8192 --out logs/safe_mjx_bench
python scripts/bench/summarize_crax_bench.py logs/safe_mjx_bench
python scripts/bench/plot_crax_bench.py logs/safe_mjx_bench --benchmark safe_mjx --out docs/images/safe_mjx_curves.png
```
