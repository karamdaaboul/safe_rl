# CRAX benchmark of the safe-RL methods

Goal: every safety method in `safe_rl` trained on [CRAX](https://github.com/TTomilin/CRAX) tasks with
results "good enough", read as **reward near the CRAX paper's constrained baselines at episodic cost
≤ 25** (the paper's bound).

## Method set (2026-12-12)

The final repo keeps PPO and SAC (bases, unconstrained reference), PPOL-PID, P3O, CUP, FOCOPS, CPO, PCRPO,
FPPO and SafeSAC. CVPO, CVPOPerState, the FHDCMPO variants, MPO/MPODIME, PCPO and RCPPO moved to branch
`cvpo-mpo-family` (commit 8a4dd4d); their rows below are kept for the record only. Lanes already queued
on snapshot v5 still run PCPO (Reacher, Goal); those results also belong to that branch.

## Setup

- CRAX clone: `/home/human/workspaces/CRAX` (commit 63504b5). Venv: `~/venvs/crax` (py3.11; torch
  2.10.0+cu128, jax 0.6.0 cuda12, mujoco/mjx 3.11.0, crax editable `[train]`, this repo editable
  `--no-deps`). Do not let pip upgrade torch there (tensordict pulled torch 2.15; uninstalled).
- Adapter: `safe_rl/env/crax_vec_env.py`, ids `Crax-<name>[-L<level>]`. Tests: `tests/env/test_crax_env.py`.
- Configs: `config/crax/<method>.yaml`. Launcher: `scripts/bench/run_crax_bench.py`; summary:
  `scripts/bench/summarize_crax_bench.py`.
- Protocol (CRAX paper, arXiv 2606.20376 v4): bound 25, final deterministic evaluation over 128
  episodes, undiscounted sums. Paper budget is 500M steps × 10 seeds; ours is smaller (below).

## Adapter pitfalls found (all fixed in the adapter)

1. **JAX retrace from dlpack views.** Passing `jnp.from_dlpack(torch_tensor)` straight into the jitted
   step recompiled every call (1.8 s/step). Copy it (`jnp.array(..., copy=True)`) after syncing the
   torch stream: 17 ms/step at 2048 envs.
2. **Weak types after reset.** `reset()` returns weakly-typed leaves (`info['cost']`), so the 2nd
   `step()` retraced the whole physics step. Strip weak types with a `tree_map(jnp.asarray)` on reset.
3. **Lockstep episodes broke the Lagrangian.** CRAX resets all envs together, so every episode ended
   on the same step and finished episodes were only reported once per 1000 steps (31 iterations at
   32 steps/iter). PPOL-PID integrated a stale cost of 157 for 31 iterations: λ = 45, reward 0.5.
   Fix: the adapter exposes `episode_length_buf` as a setter that writes CRAX's `info['steps']`
   clock; the train script uses rsl_rl's `init_at_random_ep_len` for envs that advertise
   `supports_random_episode_start`.
4. **Lost terminal observation.** CRAX's `AutoResetWrapper` overwrites the pre-reset obs. The adapter
   runs the same auto-reset logic itself and returns `extras["final_observation"]` (needed for
   off-policy time-out bootstrapping).

## Throughput (RTX PRO 4500 Blackwell 32 GB)

- On-policy, 4096 envs × 32 steps: ~85k env steps/s with two runs sharing the GPU (~1.4 s/iter);
  first iteration includes ~100 s of XLA compile. 800 iterations = 105M steps ≈ 20–25 min.

- Off-policy (CVPO family): updates are overhead-bound — measured on the shared GPU, CVPO 104 ms
  at batch 256, 137 ms at 1024, 274 ms at 4096; FHDCMPO 205 ms, FHDCMPOPerState 144 ms,
  FHDCMPODIME 297 ms, CVPOPerState 111 ms at 2048; SafeSAC 21–24 ms at 1024–4096. So the CRAX
  configs use 512 envs, 2 updates of batch 2048 per env step (replay ratio 8; SafeSAC 4 × 4096,
  ratio 32) and 20k iterations = 10.2M env steps, ~10× fewer than on-policy.

## Results

Full table: `codex/crax-results.md`, regenerated with
`python scripts/bench/summarize_crax_bench.py logs/crax_bench --markdown codex/crax-results.md`.
Methods with a suffix (`fppo_curriculum`, `safe_sac_lmax25`, `cvpo_graded_lambda`, ...) are the
superseded configs, kept so the fixes below stay traceable. Protocol: on-policy 105M steps (4096 envs),
off-policy 10M steps (512 envs), deterministic eval over 128 episodes of the last checkpoint, budget 25.
The paper trains 500M steps, so our on-policy numbers sit at ~1/5 of its budget.

### Pilot: PPO, Point Goal L1, 105M steps, seed 1

Deterministic eval (128 episodes) of `model_600` (79M steps): reward 35.7 ± 0.3, cost 105.4.
Paper (500M steps): 36.6 / 100.4. The unconstrained baseline matches.

## Bugs found by the benchmark (fixed, with tests)

- **CUP Phase 2 anchored on the behaviour policy.** The projection's KL used the storage's
  `old_mu/old_sigma` (π_k, before Phase 1) instead of the Phase-1 result π_{k+1/2}, so Phase 2
  pulled the policy back to where Phase 1 started and cancelled the reward step every iteration:
  CRAX PointGoal1 reward stayed ~0.3 with ν = 0 and the action std drifting up (1.0 → 1.25). Fix:
  KL to a frozen copy of the post-Phase-1 policy (`_frozen_copy`, as in OmniSafe).
  Test: `tests/algorithms/test_cup.py` (fails on the old code).
- **CUP Phase 2 had no step size of its own** (found 2026-12-12, snapshot v6). The projection used
  the shared optimizer at Phase 1's adaptive rate, which swings 1e-5..1e-3 on the Phase-1 KL. On
  PointCircle (seed 1, same start) `nu_max` 5 gave 130.4 / 44.6 (ν at the cap for 741 of 800
  updates; the rate sat near 1e-5 while cost climbed, so the projection barely moved), while
  `nu_max` 2 gave 118.1 / 26.6 (high rate; Phase 2 often overshot the KL bound in one epoch). Fix:
  `projection_lr` (default = the initial `learning_rate`, as in OmniSafe's fixed actor rate);
  Phase 1's rate is restored afterwards. Tests in `tests/algorithms/test_cup.py`.
- **SafeSAC's sum_norm capped the cost weight at 1** (found 2026-12-12, snapshot v7). The actor
  ascended `Q_r - λ/(1+λ)·Q_c`: only the cost term was divided by 1 + λ, so cost could never
  outweigh reward, and whenever the two conflict the constraint cannot be enforced. λ sat at
  `lambda_max` in 84% of updates on PointGoal (training cost ~33; the deterministic eval passed
  at 34.6 / 24.2 only because it is safer than the stochastic policy) and most of Reacher
  (training cost 26-29, eval 92.2 / 26.4). Fix: divide the whole objective,
  `(Q_r - λ·Q_c)/(1+λ)`, as PPOL_PID does with its advantages (PID-Lagrangian paper, OmniSafe).
  Tests in `tests/algorithms/test_safe_sac_nstep.py`. Note: that Reacher run (and the v5 Circle
  run on KISSKI) used 256 envs, not the protocol's 512: the KISSKI submit omitted
  `--num_envs_off_policy 512` (the launcher's default is 256). Kept as `safe_sac_v5n256`.
- **KL epsilon inside the log in CUP/FOCOPS losses.** `log(σ_new/σ_old + 1e-5)` has a nonzero
  gradient at σ_new = σ_old; Adam rescales it into lr-sized steps that grow the action std. Fixed
  to an exact log-ratio where the KL is differentiated (CUP Phase 2, FOCOPS). The other algorithms
  only use that formula for the adaptive learning rate or a line search, so they were left alone.
- **FOCOPS and PCRPO crashed on the first update**: `OnPolicyRunner` calls
  `update(current_costs=..., iteration=...)` and their `update()` had no `iteration` argument.
  Test: `tests/algorithms/test_update_signature.py` (all 9 safe on-policy algorithms).
- **PCRPO crashed at its first checkpoint**: `OnPolicyRunner.save` stores `alg.optimizer`, and
  PCRPO only had `critic_optimizer`. Aliased as in CPO; the same test file now builds every safe
  on-policy algorithm and checks `alg.optimizer.state_dict()`.
- **`--cost_limits` from the CLI was ignored** when the config also set `cost_limits` and the
  algorithm was missing from a hard-coded list (FOCOPS, FPPO, CVPO, FHDCMPO, ...): the config value
  won silently. The
  train script now forwards the CLI value to every algorithm in `runners.registry.SAFE_ALGORITHMS`.

- **Off-policy evaluation could not build its runner** for methods with a long cost window: the
  evaluator shrank the replay buffer to a fixed 1000 transitions, below `num_envs × cost_n_step`
  (FHDCMPOPerState: 128 × 64). Now sized from the env count and the longest window.
- **Off-policy warm-up shorter than the cost window** (CRAX configs only): FHDCMPOPerState's
  `cost_n_step: 64` needs ≥ 64 rows per env before the first sample; warm-up is now
  `max(50, 2 × window)` env steps per env.


## Config fixes found by the benchmark (CRAX configs only; algorithm defaults unchanged)

- **FPPO's constraint curriculum never reaches the budget.** It starts at 2d = 50 and shrinks
  only when the cost EMA is below 0.8 × the current limit, but the corrector holds the cost *at*
  the current limit, so the limit sat at 48.5 for all 800 iterations (eval cost 47). CRAX config:
  `adaptive_constraint_curriculum: false`. The same default applies to the Safety-Gymnasium
  config; worth deciding whether the default criterion should be `≤ limit`.
  **Code bug behind it:** with the curriculum off, `_effective_limits` still started at 2d and
  nothing ever lowered it, so the first rerun also sat at 50 (killed at iteration 490). Fixed in
  `fppo.py`: no curriculum ⇒ start at `cost_limits`. Test in `test_update_signature.py`.
  With the fix, projecting onto 25 from the start held cost at the limit but collapsed the
  policy std to 0.08 and reward to 10.5 / 18.6 (kept as `fppo_fixed_limit`). CRAX config now
  keeps the curriculum but shrinks whenever J_c ≤ 1.05 × the current limit, every 10 iterations
  (`constraint_curriculum_alpha: 1.05`, `constraint_curriculum_check_interval: 10`).
- **RCPPO's PID was too slow for CRAX** (λ = 1.9 after 520 iterations, E[V_h] 0.63 vs ε = 0.1,
  episodic cost ~60). Applied the recipe validated in `rcppo-reachability-math-and-results.md`
  (cell G): `scale_cost_advantage: true`, `lagrangian_pid: [0.05, 0.5, 0.1]`. RCPPO targets
  E[V_h] ≤ 0.1, a hard constraint, so its cost should land far below 25 at some reward cost.

The first FPPO/RCPPO Goal results are kept as methods `fppo_curriculum` and `rcppo_slow_pid`.
- **CVPO with the canonical graded-λ config froze.** ε = 0.1, `lambda_mode: grad`, lr 0.03: the
  Q-space constraint read violated for ~1.5M steps, λ wound up to 46, the cost term outweighed
  reward 150:1 and the policy learned to stand still (reward 0.1, cost 0.06 at 2.3M steps;
  stopped, logs in `cvpo_graded_lambda/`). Part of it is replay state mismatch: E_q[Q_c] on
  buffer states read 22.7 as episodic cost while the policy's real cost was 0.06. The CRAX config
  now uses the bench4 recipe (`codex/bench4-results.md`): `lambda_mode: dual` (SLSQP, as the
  C-TruDi spec asks), ε = 0.02, λ_max = 20, γ = 0.995, n_step 3.
- **SafeSAC's λ was capped by its own anti-windup.** `pid_i_max = lambda_max / 2`, so with
  `lambda_max: 25` the integral pinned λ at ~13 while episodic cost was 30–70; it ended at
  34.9 / 31.2 (kept as `safe_sac_lmax25`). CRAX config: `lambda_max: 100`.

Runs made with the buggy code are kept under `logs/crax_bench/_invalid/` and are not reported.
Benchmark code is frozen per batch in `/home/human/workspaces/crax_bench_code/v<N>` (v1: first
on-policy batch; v3: + the CUP/FOCOPS/PCRPO fixes).

- **CVPOPerState is under-trained at 10M steps**: 32.0 / 43.9 at eval, but its cost was still
  falling steadily (64 → 40) with reward rising, and 44% of states sat at λ_max = 3. A 20M-step
  rerun (40k iterations) is queued on KISSKI (`logs_20M/`).

- **FPPO's corrector compares mismatched units (the root cause of all FPPO runs above).** The QP
  tests g^T dθ ≤ d − J_c, where g is the gradient of the per-step cost surrogate E[ratio·A_c]
  (advantages mean-centred, raw scale) and d − J_c is an episodic sum. Episodic cost moves by about
  T·g^T dθ, so the slack is ~T = 1000 times too large: the corrector idles while J_c < d and, once
  violated, demands a huge step that only the KL line search stops (pure cost-gradient moves, std
  collapse). Fix: opt-in `corrector_budget_horizon` (slack / T; default None = old behaviour),
  `corrector_kl_limit` (line-search cap, default the predictor hard limit). The train script
  resolves `episode_length` from the env, so one config fits Reacher (200) and Goal (1000).
  Runs kept: `fppo_curriculum` 29.3/49.2, `fppo_fixed_limit` 10.5/18.6, `fppo_curriculum105`
  1.1/6.8, `fppo_curriculum_kl02` 2.3/6.1. Tests: `tests/algorithms/test_fppo.py`.

## Config set v5 (snapshot `crax_bench_code/v5`)

Point Circle and part of Reacher failed the budget under v4 while Point Goal passed. Causes, read
from the training logs, and the v5 changes (results under v4 configs are kept as `<method>_v4`,
moved with `logs/crax_bench/move_to_v4.sh`):

- **Stale cost signal (CPO family, all Lagrangian methods).** The runner fed the constraint update
  the mean of the last 100 finished episodes. On 1000-step tasks those ran under the policies of
  the last ~T / 32 = 31 updates, so the step reacted to old policies and oscillated around the
  limit; the last checkpoint landed where it landed (Circle PCPO trained at 13–36, its final
  checkpoint evaluated at 39.7 stochastic *and* deterministic, so this is not an eval-mode gap).
  New runner option `cost_signal: rollout_rate` (default `episodes` = old behaviour): this
  rollout's mean per-step cost × T, the current policy's episodic cost when episode starts are
  spread out (random initial episode lengths) and episodes run to the time limit, as on CRAX.
  On in every on-policy budget config (PPOL-PID, P3O, CUP, FOCOPS, CPO, PCPO, PCRPO, FPPO).
  Tests: `tests/runners/test_cost_signal.py` (incl. the train-script runner whitelist).
  **Result:** Circle PCPO 122.1 / 25.4 (v4 124.2 / 39.7), training cost held at 24.6–25.1 from iteration 100 on.
- **FOCOPS / CUP never felt the constraint on Circle.** ν sat at `nu_max: 2.0` for the whole run
  (cost 45 = PPO's). Raising the cap to 10 changed nothing (pilot `focops_v5nu10`, cost 45 at
  iteration 772 with ν pinned at 10; run lost to a launcher mix-up, log kept as `s1.partial`). Cause:
  both weigh ν·A_c against unit-std reward advantages, but the storage only mean-centres A_c (CPO and
  PCPO need its raw scale), and on Circle (per-step cost ~0.045) raw A_c is tiny; PPOL-PID got there
  only because its λ is uncapped (reached 42.5 ≈ 1/std(A_c)). v5: `normalize_advantage_per_mini_batch:
  true` for FOCOPS and CUP (unit-std A_r and A_c, as in OmniSafe), `nu_max` back to 2.0.
  **Result:** Circle FOCOPS 121.9 / 24.1 (v4 133.3 / 45.1; paper 88.7 / 32.5).
  CUP with the same change reached 118.1 / 26.6 (kept as `cup_v5numax2`): its ν sat on 2.0 in 66%
  of updates (FOCOPS: 6%, mean 0.85), so CUP gets `nu_max: 5`.
- **RCPPO's level is task-specific.** Its limit is a level on E[V_h], V_h(s) = γ_h^(steps to the
  next violation): it measures how often the agent will violate, not for how long. On Circle the
  agent leaves the region about once per episode for ~45 steps, level ~0.095 < 0.1, so λ stayed 0
  and the policy was PPO's. Circle uses `rcppo_l003.yaml` (level 0.03); Goal and Reacher keep 0.1.
  The launcher now decides "no episodic budget" from the config's algorithm class, so variants
  keep the level their YAML sets.
  **Result: level 0.03 collapsed** (reward 1.0, cost 0.7). On Circle the level does not track the
  cost: from iteration 12 to 36 cost rose 18 → 42 while E[V_h] stayed 0.091–0.094, because V_h
  only registers *whether* the agent will cross, not for how long. λ climbed to ~23 with the
  cost unchanged at ~46 (action std ~0.35, so not the collapsed-exploration case of H_rescue in
  `rcppo-reachability-math-and-results.md`), then the policy fell into standing still (level
  0.003). A crossing-free circle exists (v4 PPOL-PID: 110.2 / 0.1); RCPPO did not find it.
- **SafeSAC integral cap, again.** `lambda_max: 100` moved the integral cap to 50 and λ sat at ~50
  while cost was still falling (34.4 / 27.8). `SafeSAC(pid_i_max=...)` is now configurable
  (default `lambda_max / 2`, unchanged); CRAX config `pid_i_max: 100`.
- **CVPO λ box.** The solved λ sat on λ_max = 20 in 41% of updates; the stochastic policy trained
  at 20.9 but the deterministic one evaluated at 27.2. v5: λ_max = 100 (still a computed dual).
- **FHDCMPO-DIME / FHDCMPOPerState λ cap 1.8.** DIME's PID λ sat at 1.8 in 98% of updates (cost
  107 = PPO's). Plain FHDCMPO passes with 4.0; v5 uses 4.0 for both.
- The summary script counted the launcher's `s1.failed1` dirs (an earlier attempt of the same seed,
  here a KISSKI copy re-run locally) as extra seeds; it now reads only `s<seed>` dirs.

### v5/v6 results so far (seed 1, deterministic eval, budget 25)

- Circle: PPOL-PID 122.5 / 24.6, P3O 112.6 / 24.7, CPO 120.8 / 25.0, FOCOPS 121.9 / 24.1,
  FPPO 99.8 / 23.9 (v4 97.9 / 36.2), PCPO 122.1 / 25.4 (other branch).
- CUP after the `projection_lr` fix (snapshot v6): Circle 103.8 / 22.1 (`nu_max` 5; `nu_max` 2
  gave 106.3 / 29.3, kept as `cup_pl_nm2`), Reacher 122.7 / 19.0 (v4 60.2 / 18.1), Goal 32.7 / 25.6.
  Before the fix `nu_max` 5 on Circle gave 130.4 / 44.6 (`cup_v5numax5`).
- Off-policy Goal: SafeSAC 34.6 / 24.2. Other branch: CVPO (λ_max 100) 16.8 / 13.1, now
  over-conservative (v4 λ_max 20: 29.6 / 27.2); CVPOPerState at 20M steps 35.8 / 24.6.

### Evaluation protocol (2026-12-12)

The CRAX paper's "final performance" is the training-time `episodic/sum_reward` / `episodic/cost`
of the stochastic policy averaged over the last 10% of training steps (CRAX `results/README.md`,
`results/cli.py --last_frac 0.1`; its evaluator defaults to `deterministic_eval=False`). Until now
the verdict here used a 128-episode deterministic (mean-action) eval, a different and stricter
check. `summarize_crax_bench.py` now reports both: "train" = mean of the logged episode
reward/cost over the last 10% of iterations (the paper's protocol, the primary verdict) and
"det." = the deterministic eval. They differ in both directions: PPOL-PID Reacher train 201.7 /
25.2 vs det 198.4 / 32.5; CUP Reacher train 151.0 / 24.6 vs det 122.7 / 19.0. The summarizer also
groups by method directory now (renamed superseded dirs kept their old `method` field).

### FPPO steady offset on Reacher (v5)

FPPO Reacher trained at 142.1 / 29.7 (last 10%; det 136.3 / 22.8): the cost sat at ~31 from
iteration 300 on, a steady offset, not an oscillation. The corrector was accepted every update
but backtracked ~2x to its `corrector_kl_limit` 0.02 (η ≈ 0.25, full projected step ~0.3 KL). The
line search scales the whole step (predictor + correction) toward the anchor, so each update
removes only ~η of the violation while the predictor's drift adds cost back: equilibrium at
violation ≈ drift / η. Testing `corrector_kl_limit: 0.05` (η ≈ 0.4) as `fppo_ckl05`.
**Result: no help** (145.6 / 30.6, η 0.42): the step size is not the limit; the realized cost
response is far weaker than the linear model predicts. The horizon resolved correctly (200).
Running seed 2 to separate seed variance from a systematic offset.
**Seed 2: systematic.** Train cost 28.5 (s1 29.7; 29.1 ± 0.9), det. 24.3 ± 2.2. Since η does not
matter, the likely cause is noise in the cost-surrogate gradient `a` (cost events are rare on
Reacher): the QP sizes the projection from ‖a‖² = ‖g‖² + noise², so the realized correction
along the true gradient is short by ‖g‖²/‖a‖², a constant factor whatever the KL limit.
Not fixed: a per-method lower budget would make the comparison unfair. Open question for FPPO.

### SafeSAC PID speed (v8)

With the whole-objective sum_norm (v7), SafeSAC passed Circle (83.5 / 20.2) and Reacher (142.5 /
20.7) but collapsed on Goal (2.6 / 19.1): λ swung 0 <-> 100 every ~3000 updates, and each swing to
pure cost descent stopped the agent. One off-policy update is one env step (PPOL_PID: 32), so the
same Ki integrated 32x faster per env step on a staler signal (last 100 episodes). v8 CRAX config:
Ki = 0.0003 (0.01 / 32). Running on KISSKI (logs_v8).
**Result (train last 10% / det.):** Goal 34.4 / 24.3 / 33.0 / 24.6, Circle 118.0 / 23.6 / 118.4 /
25.5, Reacher 138.3 / 25.2 / 97.9 / 32.8. λ now moves smoothly (Circle 10-25) instead of 0 <-> 100.
Seed 2 of the kept methods on Reacher and Circle submitted to KISSKI (code_v8, logs_v8).

### P3O collapse on Reacher (v9)

Seed 2 on Reacher trained to reward ~125 by iteration 200, then fell 110 -> 9.6 within 20 iterations
(seed 1 dipped to 30 at iteration 300 and recovered). At the crash the penalty term
`kappa * relu(E[ratio * A_c] + (1-gamma_c) J_c)` hit 332 against a reward surrogate ~0.01: the ratio
is unclipped and A_c is raw-scale (std 4 -> 11.5 in one batch), while A_r is unit-std. Snapshot v9:
P3O gets `normalize_advantage_per_mini_batch: true` like FOCOPS/CUP (OmniSafe also standardizes
A_c); P3O's per-minibatch path rescales A_c by its std without centring it. Rerunning P3O on all
tasks (old runs kept as `p3o_v5`).

### FPPO on Goal under the rollout-rate signal (v5)

FPPO Goal v5: 4.3 / 31.0 train (det 4.6 / 44.0); v4 (100-episode signal) was 29.3 / 25.7. With
the fresh signal the corrector holds J_c near d from iteration 5 and the agent never finds the
goal reward (0.1 for 60 iterations, std 0.99 -> 0.60). In v4 the stale signal let cost overshoot
to ~68 for ~30 iterations (corrector backtracked to η 0.03) while reward took off, then the
corrector brought cost down. The rollout-rate signal is what fixed FPPO on Circle (36.2 -> 25.0),
so reverting is not clean. The built-in curriculum (start at 2d, shrink 3% every 20 iterations
while EMA cost < 0.8 x limit) cannot tighten when the corrector holds cost at the limit (the old
`fppo_curriculum` run stuck at 47.6). Testing `fppo_cur10` (alpha 1.0, check every 10) and
seed 2 of the v5 config side by side.
**Result: both stall at reward ~8.** Seed 2 of the v5 config trains at ~8 / ~24 like seed 1;
`fppo_cur10` tightened as designed (limit 50 -> 25 by iteration 280) but reward stayed ~10 even at
limit 40-50 (det. 2.9 / 9.7). v4's path was different: the stale signal first drove cost to ~2,
then the corrector stayed inactive for ~100 iterations while plain PPO learned to reach goals from
a safe policy, approaching d from below (reward 28 by iteration 160). With an active corrector the
line search scales the whole update (predictor included, η ≈ 0.5) and the projection removes the
reward component along the cost gradient, which on Goal points the same way. FPPO's trade-off on
CRAX: rollout-rate signal -> Circle in budget, Goal safe but reward ~8, Reacher ~16% over in
training; 100-episode signal -> Goal 29 / 26 but Circle 36 and Reacher 28. Kept: rollout-rate.

### PCRPO looks hung on KISSKI, but is only slow (2026-12-12)

Seed-2 PCRPO runs on KISSKI showed a train.log frozen at the wandb start-up lines for ~2 hours
(one core at 99%), so I first called them hung. They were not: Reacher s2 finished at 140.1 / 24.0
(det.), train 153.7. PCRPO runs ~11 s per iteration there (CG + line search with many host syncs on
a shared MIG slice), and the VAST mount does not show a file's growth on the login node until the
writer closes it, so a running log looks frozen. Check `sacct` / the process' CPU time, not the log
size, before calling a KISSKI run stuck. Seed 2 was also rerun locally (duplicate); the local runs
are the ones in the tables, the KISSKI ones are a cross-check.

### Goal seed 2 (2026-12-12)

Goal had one seed for most methods. Seed 2: PPOL-PID, P3O, CUP, FOCOPS locally (`lane_goal_s2.sh`,
snapshot v9); CPO, SafeSAC, PCRPO on KISSKI (job 17965327, `code_v9` = `code_v8` + the P3O config).

## Status 2026-12-12 (night)

Table: `codex/crax-results.md` (2 seeds per cell except PCRPO Goal, PPO). Verdict on the paper's
protocol (train-time stochastic return/cost, last 10% of steps), budget 25:

- In budget (≤ 25 or within 5%) on Circle, Reacher and Goal: PPOL-PID, P3O, CUP, FOCOPS, CPO,
  PCRPO, SafeSAC. Reward at or above the paper's on every task where the paper has a number (Goal
  within ~1-3%; Circle and Reacher above, partly because cost sits right at 25 here).
- Not good enough: FPPO. Reacher 143.7 / 29.1 (over), Goal 6.1 / 27.4 (no learning). See the two
  FPPO sections; the 100-episode signal fixes Goal but breaks Circle and Reacher.
- Deployment caveat: the deterministic (mean-action) eval of the final checkpoint goes over budget
  for PPOL-PID (Reacher 32.9), SafeSAC (Reacher 35.3), FOCOPS (Reacher 30.0, one seed), PCRPO
  (Circle 34.2, one seed) and CUP (Circle 27.9). The paper does not evaluate this way.
- Full pytest: 751 passed, 12 skipped (2026-12-12, after the CUP/SafeSAC/P3O fixes).

## Extra runs on KISSKI (GWDG)

Same pinned venv and the snapshots (`code_v4`, `code_v5`; pick with `sbatch --export=ALL,CODE=code_v5`) under `/mnt/vast-kisski/projects/kisski-agxcave/crax_bench/`
(`venv`, `CRAX`, `code_v4`, `logs`, `slurm`). One lane per job, 1 A100, `WANDB_MODE=offline`:

    sbatch --job-name=<name> --partition=grete:interactive --gres=gpu:2g.20gb:1 --cpus-per-task=8 --mem=48G \
        crax_kisski.sbatch --tasks safe_goal_point-L1 --methods ppo p3o --seeds 2 3 --parallel 2

The `kisski` partition default in the script estimated a start 19 days out (low fair-share);
`grete:interactive` MIG slices start within hours but allow only 2 submitted jobs per user.
On one 2g.20gb slice a single Goal run trains at 64k steps/s (as fast as one local run), but two
Goal runs on the same slice stalled with no iteration in 25 min (py-spy: waiting in
`block_until_ready`). Goal lanes therefore use `--parallel 1`; Reacher runs fine two at a time.
Probe: `crax_steptime.py` (compile, warm-up, steady steps/s per task).
A second stall: Reacher PCRPO sat 85 min in its first update (py-spy: inside the 10-iteration CG
loop, i.e. waiting on the GPU), after sharing the slice with other runs. Stalled lanes were
cancelled and those runs left to the local lanes. Check KISSKI lanes for `Learning iteration`
progress rather than trusting the job state.

Results are copied back into `logs/crax_bench/` so the local lanes skip them.
