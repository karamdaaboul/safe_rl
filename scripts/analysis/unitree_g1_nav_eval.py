"""Held-out test of trained policies on Unitree's G1 obstacle navigation task (unitree_rl_mjlab, mjlab, GPU).

Task: Unitree-G1-Nav-Obstacles-Safe-Collision. The policy sends a velocity command every 0.2 s to a frozen walker
(``G1_VELOCITY_POLICY_PATH``) and should reach a goal ~2 m away between boxes. Each checkpoint runs one episode
(12 s, 60 decisions) in each of ``--num_envs`` envs from a fresh env seed never used in training (training uses
seeds 1-3); every checkpoint gets the same seed, so the same terrain tiles, starts and goals. Action modes:
``deterministic`` (the deployed controller) and ``stochastic`` (sampled, with keyed noise). Checks (``--checks``):

  train  the training setup (20 boxes per 8 m tile, pushes as in training)
  dense  the same with 40 boxes per tile: a harder course than any seen in training (Unitree's own play terrain
         density), on the same 10 x 20 tile grid

Per episode (the first of each env): return, the task's three costs (fall, collision substeps > 10 N, velocity
excess), length, whether it ended early and why (fell over / torso or pelvis touched a box), the share of decisions
within 0.5 m of the goal, the distance at the last decision, and success (within 0.5 m at the end, no early end).
Writes ``episodes.pt`` and ``summary.json``.

    G1_VELOCITY_POLICY_PATH=<walker dir> python scripts/analysis/unitree_g1_nav_eval.py --runs runs.json --out <dir>
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import mjlab.tasks  # noqa: F401  (mjlab before torch)
from mjlab.tasks.registry import load_env_cfg

import src.tasks  # noqa: F401  (unitree_rl_mjlab tasks)

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from unitree_g1_eval import MODES, Actor, load_runner, sha256, wilson_upper  # noqa: E402

from safe_rl.env.registry import make_env  # noqa: E402

TASK = "Unitree-G1-Nav-Obstacles-Safe-Collision"
COSTS = ("fall", "collision", "velocity")  # the task's cost order (safe_env_cfgs.g1_navigation_collision_costs)
CHECKS = ("train", "dense")


def build_env(check: str, num_envs: int, seed: int, device: str):
    from src.envs import build_env as build

    cfg = load_env_cfg(TASK)
    if check == "dense":
        cfg.scene.terrain.terrain_generator.sub_terrains["discrete_obstacles"].num_obstacles = 40
    cfg.scene.num_envs = int(num_envs)
    cfg.seed = int(seed)
    env = build(cfg, device)
    vec_env = make_env(env_id=TASK, env=env, clip_actions=None)
    names = list(env.unwrapped.cost_manager.active_terms)
    if tuple(names) != COSTS:
        raise SystemExit(f"cost terms {names}, expected {COSTS}")
    return vec_env, env, float(cfg.commands["pose"].success_threshold)


@torch.inference_mode()
def run_episodes(vec_env, env, actor: Actor, mode: str, success_threshold: float) -> dict[str, torch.Tensor]:
    """The first episode of every env; later episodes (after an early end's reset) are not counted."""
    raw = env.unwrapped
    tm = raw.termination_manager
    obs, _ = vec_env.reset()
    n, horizon, dev = vec_env.num_envs, int(vec_env.max_episode_length), vec_env.device
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    ret = torch.zeros(n, device=dev)
    costs = torch.zeros(n, len(COSTS), device=dev)
    length = torch.zeros(n, dtype=torch.long, device=dev)
    near = torch.zeros(n, device=dev)
    last_dist = torch.zeros(n, device=dev)
    reason = torch.zeros(n, dtype=torch.long, device=dev)  # 0 time limit, 1 fell over, 2 base contact, 3 other
    for _ in range(horizon):
        dist = raw.command_manager.get_command("pose")[:, :2].norm(dim=1)  # before the decision
        obs, rew, done, extras = vec_env.step(actor(obs, mode))
        a = alive.float()
        ret += a * rew
        costs += a[:, None] * extras["costs"].view(n, len(COSTS))
        near += a * (dist < success_threshold).float()
        last_dist = torch.where(alive, dist, last_dist)
        length += alive.long()
        ended = alive & (done > 0)
        early = ended & (extras["time_outs"] < 0.5)
        if early.any():
            fell = tm.get_term("fell_over").bool()
            base = tm.get_term("base_contact").bool()
            why = torch.where(fell, 1, torch.where(base, 2, 3))
            reason = torch.where(early, why, reason)
        alive &= ~ended
        if not bool(alive.any()):
            break
    ended_early = reason > 0
    return {
        "return": ret.cpu(),
        "costs": costs.cpu(),
        "length": length.cpu(),
        "ended_early": ended_early.cpu(),
        "end_reason": reason.cpu(),
        "near_goal_frac": (near / length.clamp(min=1).float()).cpu(),
        "final_dist": last_dist.cpu(),
        "success": ((last_dist < success_threshold) & ~ended_early).cpu(),
    }


def summarize(ep: dict[str, torch.Tensor], budgets: list[float]) -> dict:
    n = int(ep["return"].numel())
    c = ep["costs"]
    collided = c[:, 1] > 0
    row = {
        "episodes": n,
        "return": float(ep["return"].mean()),
        "success_pct": 100.0 * float(ep["success"].float().mean()),
        "near_goal_frac": float(ep["near_goal_frac"].mean()),
        "final_dist": float(ep["final_dist"].mean()),
        "length": float(ep["length"].float().mean()),
        "ended_early_pct": 100.0 * float(ep["ended_early"].float().mean()),
        "ended_early_upper95_pct": 100.0 * wilson_upper(int(ep["ended_early"].sum()), n),
        "fell_over_pct": 100.0 * float((ep["end_reason"] == 1).float().mean()),
        "base_contact_pct": 100.0 * float((ep["end_reason"] == 2).float().mean()),
        "cost_mean": dict(zip(COSTS, c.mean(0).tolist())),
        "cost_p95": dict(zip(COSTS, c.quantile(0.95, dim=0).tolist())),
        "collision_free_pct": 100.0 * float((~collided).float().mean()),
        "no_violation_pct": 100.0 * float(((c[:, 0] == 0) & ~collided & ~ep["ended_early"]).float().mean()),
        "budgets": dict(zip(COSTS, budgets)),
        # strict: a cost equal to its budget is within it
        "over_budget_pct": dict(zip(COSTS, (100.0 * (c > torch.tensor(budgets)).float().mean(0)).tolist())),
    }
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--checks", nargs="+", default=list(CHECKS), choices=list(CHECKS))
    p.add_argument("--modes", nargs="+", default=["deterministic"], choices=list(MODES))
    p.add_argument("--num_envs", type=int, default=512)
    p.add_argument("--env_seed", type=int, default=20261300, help="never a training seed (those are 1-3)")
    p.add_argument("--noise_seed", type=int, default=20261301)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = json.load(open(args.runs))
    episodes, summary = {}, []
    for check in args.checks:
        for run in runs:
            for mode in args.modes:
                vec_env, env, threshold = build_env(check, args.num_envs, args.env_seed, args.device)
                actor = Actor(load_runner(vec_env, run, args.device), args.device, args.noise_seed)
                ep = run_episodes(vec_env, env, actor, mode, threshold)
                key = f"{check}/{run['method']}/s{run['seed']}/{mode}"
                episodes[key] = ep
                row = {"check": check, "method": run["method"], "seed": run["seed"], "mode": mode}
                row.update(summarize(ep, list(vec_env.cost_limits)))
                row.update({"checkpoint": str(run["checkpoint"]), "sha256": sha256(run["checkpoint"])})
                summary.append(row)
                print(json.dumps(row), flush=True)
                vec_env.close()
                del vec_env, env, actor
                gc.collect()
                torch.cuda.empty_cache()
    torch.save(episodes, out / "episodes.pt")
    meta = {k: getattr(args, k) for k in ("checks", "modes", "num_envs", "env_seed", "noise_seed")}
    meta["task"] = TASK
    (out / "summary.json").write_text(json.dumps({"meta": meta, "rows": summary}, indent=2))
    print(f"[done] {len(summary)} rows in {out}")


if __name__ == "__main__":
    main()
