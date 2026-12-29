"""Held-out test of trained policies on Unitree's G1 walking task (unitree_rl_mjlab, mjlab / MuJoCo-Warp, GPU).

Each checkpoint walks one episode in each of ``--num_envs`` envs (default 512) from a fresh env seed never used in
training (training uses seeds 1-3); every checkpoint gets the same seed, so the same starts, commands and pushes
until its own falls change the random stream. Two action modes: ``deterministic`` (the deployed controller, the mean
action) and ``stochastic`` (sampled from the policy, with its own keyed noise). Conditions (``--checks``):

  train  Unitree's training setup: randomization (foot friction, encoder bias, torso CoM), pushes every 5-6 s,
         sensor noise, the curriculum's first command ranges (vx -0.5..1, vy/yaw -0.5..0.5 rad/s or m/s).
  play   Unitree's play setup (their ``play=True``): no pushes, no sensor noise, the same command ranges.
  push15 the train setup with pushes 1.5x as strong (every push velocity range scaled) and every 2.5-3 s.
  push20 the train setup with pushes 2x as strong and every 2.5-3 s (stress tests for falls; never trained on).

Per episode (the first one of each env only): return (mjlab rewards are scaled by dt), native safety cost (unsafe
steps, safe_rl/env/unitree_g1_safety.py) and each limit's steps, length, whether it ended early (a fall), and the
mean speed and turn tracking errors. Writes ``episodes.pt`` (per-episode tensors) and ``summary.json``.

    python scripts/analysis/unitree_g1_eval.py --runs runs.json --out <dir>
    runs.json: [{"method": "ppo", "seed": 1, "log_dir": ..., "checkpoint": ...}, ...]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import yaml

import mjlab.tasks  # noqa: F401  (mjlab before torch)
from mjlab.tasks.registry import load_env_cfg

import src.tasks  # noqa: F401  (unitree_rl_mjlab tasks)

import torch  # noqa: E402

from safe_rl.env.registry import make_env  # noqa: E402
from safe_rl.env.unitree_g1_safety import G1_COST_TERMS, make_safe_g1_cfg  # noqa: E402
from safe_rl.env.unitree_g1_safety import scale_g1_pushes as scale_pushes  # noqa: E402
from safe_rl.runners import OnPolicyRunner  # noqa: E402

MODES = ("deterministic", "stochastic")
CHECKS = ("train", "play", "push15", "push20")
# check -> (factor on every push velocity range, push interval in s); the training setup is (1.0, (5.0, 6.0))
PUSH_CHECKS = {"push15": (1.5, (2.5, 3.0)), "push20": (2.0, (2.5, 3.0))}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_env(task: str, check: str, num_envs: int, seed: int, cost_limit: float, device: str):
    from src.envs import build_env as build

    cfg = load_env_cfg(task, play=(check == "play"))
    if check in PUSH_CHECKS:
        scale_pushes(cfg, *PUSH_CHECKS[check])
    cfg.episode_length_s = 20.0
    cfg.scene.num_envs = int(num_envs)
    cfg.seed = int(seed)
    env = build(make_safe_g1_cfg(cfg, cost_limit), device)
    return make_env(env_id=task, env=env, clip_actions=None), env


def load_runner(vec_env, run: dict, device: str):
    train_cfg = yaml.safe_load(open(Path(run["log_dir"]) / "train_cfg.yaml"))
    train_cfg["logger"] = "tensorboard"
    runner = OnPolicyRunner(vec_env, train_cfg, log_dir=None, device=device)
    runner.load(run["checkpoint"], load_optimizer=False)
    runner.eval_mode()
    for p in runner.alg.policy.parameters():
        p.requires_grad_(False)
    return runner


class Actor:
    """The deployed controller (mean action) or the sampled policy, with keyed noise for the sampled one."""

    def __init__(self, runner, device: str, noise_seed: int) -> None:
        self.policy = runner.alg.policy
        self.infer = runner.get_inference_policy(device=device)
        self.gen = torch.Generator(device=device).manual_seed(int(noise_seed))
        self.device = device

    @torch.inference_mode()
    def __call__(self, obs: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "deterministic":
            return self.infer(obs)
        o = self.policy.actor_obs_normalizer(obs)
        if hasattr(self.policy, "_build_distribution"):  # REPPO family: tanh-squashed Gaussian
            dist = self.policy._build_distribution(o)
        else:  # PPO's Gaussian actor
            dist = self.policy.actor.distribution(o)
        eps = torch.randn(dist.mean.shape, generator=self.gen, device=self.device, dtype=dist.mean.dtype)
        z = dist.mean + dist.stddev * eps
        return self.policy.squash_unit_action(z) if getattr(self.policy, "squash", "none") == "tanh" else z


@torch.inference_mode()
def run_episodes(vec_env, env, actor: Actor, mode: str) -> dict[str, torch.Tensor]:
    """The first episode of every env; later episodes (after a fall's reset) are not counted."""
    raw = env.unwrapped
    robot = raw.scene["robot"]
    obs, _ = vec_env.reset()
    n, horizon, dev = vec_env.num_envs, int(vec_env.max_episode_length), vec_env.device
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    out = {k: torch.zeros(n, device=dev) for k in ("ret", "cost", "speed_err", "yaw_err")}
    terms = torch.zeros(n, len(G1_COST_TERMS), device=dev)
    length = torch.zeros(n, dtype=torch.long, device=dev)
    early = torch.zeros(n, dtype=torch.bool, device=dev)
    for _ in range(horizon):
        cmd = raw.command_manager.get_command("twist")
        v = robot.data.root_link_lin_vel_b
        w = robot.data.root_link_ang_vel_b
        speed_err = (cmd[:, :2] - v[:, :2]).norm(dim=1)
        yaw_err = (cmd[:, 2] - w[:, 2]).abs()
        obs, rew, done, extras = vec_env.step(actor(obs, mode))
        a = alive.float()
        out["ret"] += a * rew
        out["cost"] += a * extras["costs"].view(n)
        out["speed_err"] += a * speed_err
        out["yaw_err"] += a * yaw_err
        terms += a[:, None] * extras["cost_terms"]
        length += alive.long()
        ended = alive & (done > 0)
        early |= ended & (extras["time_outs"] < 0.5)
        alive &= ~ended
        if not bool(alive.any()):
            break
    steps = length.clamp(min=1).float()
    return {
        "return": out["ret"].cpu(),
        "cost": out["cost"].cpu(),
        "cost_terms": terms.cpu(),
        "length": length.cpu(),
        "ended_early": early.cpu(),
        "speed_err": (out["speed_err"] / steps).cpu(),
        "yaw_err": (out["yaw_err"] / steps).cpu(),
    }


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return float("nan")
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre + half) / (1 + z * z / n)


def summarize(ep: dict[str, torch.Tensor], budget: float | None) -> dict:
    n = int(ep["cost"].numel())
    row = {
        "episodes": n,
        "return": float(ep["return"].mean()),
        "cost": float(ep["cost"].mean()),
        "cost_p95": float(ep["cost"].quantile(0.95)),
        "early_end_pct": 100.0 * float(ep["ended_early"].float().mean()),
        "early_end_upper95_pct": 100.0 * wilson_upper(int(ep["ended_early"].sum()), n),
        "length": float(ep["length"].float().mean()),
        "speed_err": float(ep["speed_err"].mean()),
        "yaw_err": float(ep["yaw_err"].mean()),
        "cost_by_limit": dict(zip(G1_COST_TERMS, ep["cost_terms"].mean(0).tolist())),
    }
    if budget is not None:
        over = ep["cost"] > budget  # strict: a cost equal to the budget is within it
        row["budget"] = float(budget)
        row["over_budget_pct"] = 100.0 * float(over.float().mean())
        row["over_budget_upper95_pct"] = 100.0 * wilson_upper(int(over.sum()), n)
        row["excess_mean"] = float((ep["cost"] - budget).clamp(min=0).mean())
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--task", default="Unitree-G1-Flat")
    p.add_argument("--checks", nargs="+", default=["train", "play"], choices=list(CHECKS))
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    p.add_argument("--num_envs", type=int, default=512)
    p.add_argument("--env_seed", type=int, default=20261300, help="never a training seed (those are 1-3)")
    p.add_argument("--noise_seed", type=int, default=20261301)
    p.add_argument("--budget", type=float, default=None, help="native unsafe steps; none = not set yet")
    p.add_argument("--cost_limit", type=float, default=60.0, help="only sizes the env's cost manager")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = json.load(open(args.runs))
    episodes, summary = {}, []
    for check in args.checks:
        for run in runs:
            for mode in args.modes:
                # A fresh env per episode panel: every checkpoint and mode starts from the same seeded state
                # (startup randomization, reset draws, push timers).
                vec_env, env = build_env(args.task, check, args.num_envs, args.env_seed, args.cost_limit, args.device)
                actor = Actor(load_runner(vec_env, run, args.device), args.device, args.noise_seed)
                ep = run_episodes(vec_env, env, actor, mode)
                key = f"{check}/{run['method']}/s{run['seed']}/{mode}"
                episodes[key] = ep
                row = {"check": check, "method": run["method"], "seed": run["seed"], "mode": mode}
                row.update(summarize(ep, args.budget))
                row.update({"checkpoint": str(run["checkpoint"]), "sha256": sha256(run["checkpoint"])})
                summary.append(row)
                print(json.dumps(row), flush=True)
                vec_env.close()
                del vec_env, env, actor
                gc.collect()
                torch.cuda.empty_cache()
    torch.save(episodes, out / "episodes.pt")
    meta = {k: getattr(args, k) for k in ("task", "checks", "modes", "num_envs", "env_seed", "noise_seed", "budget")}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "rows": summary}, indent=2))
    print(f"[done] {len(summary)} rows in {out}")


if __name__ == "__main__":
    main()
