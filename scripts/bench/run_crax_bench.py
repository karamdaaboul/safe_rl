"""Train + evaluate safe-RL methods on CRAX tasks, a few runs at a time on one GPU.

Each job trains ``config/crax/<method>.yaml`` on ``Crax-<task>`` and then evaluates the final
checkpoint with the deterministic policy over 128 episodes (the CRAX paper protocol: undiscounted
episodic reward and cost, bound 25). Results land in ``<out>/<task>/<method>/s<seed>/``:

    train.log     training stdout
    eval.log      evaluation stdout
    result.json   {"reward": ..., "cost": ..., "train_reward": ..., "train_cost": ..., ...}

Re-running skips jobs whose ``result.json`` exists, so the queue can be stopped and resumed.

    python scripts/bench/run_crax_bench.py --tasks safe_goal_point-L1 \\
        --methods ppo ppol_pid p3o cup focops cpo pcrpo fppo --seeds 1 2 3 --parallel 3

The safe MuJoCo Playground tasks run the same way, e.g.
``--env_prefix SafeMjx- --config_dir config/safe_mjx --tasks CartpoleSwingup WalkerWalk``
(those configs rescale each task's cost so its limit reads as the default ``--cost_limit 25``).

Summarise with ``python scripts/bench/summarize_crax_bench.py <out>``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# Algorithms that take no cost budget. Keyed on the config's class, so config variants follow it.
NO_BUDGET_CLASSES = {"PPO"}
_FLOAT = r"(-?[0-9.]+(?:e[-+]?[0-9]+)?)"


@dataclass
class Job:
    task: str
    method: str
    seed: int
    out: Path
    proc: subprocess.Popen | None = None
    stage: str = "pending"
    evals_left: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"{self.task}/{self.method}/s{self.seed}"


def _config(job: Job, args: argparse.Namespace) -> dict:
    import yaml

    return yaml.safe_load(open(REPO / args.config_dir / f"{job.method}.yaml"))


def is_off_policy(job: Job, args: argparse.Namespace) -> bool:
    return _config(job, args).get("runner_class_name") == "OffPolicyRunner"


def takes_budget(job: Job, args: argparse.Namespace) -> bool:
    return _config(job, args)["algorithm"]["class_name"] not in NO_BUDGET_CLASSES


def train_cmd(job: Job, args: argparse.Namespace) -> list[str]:
    num_envs = args.num_envs_off_policy if is_off_policy(job, args) else args.num_envs
    cmd = [
        args.python,
        "scripts/train/train_safety_gymnasium.py",
        "--env_id",
        f"{args.env_prefix}{job.task}",
        "--num_envs",
        str(num_envs),
        "--device",
        args.device,
        "--config",
        str(Path(args.config_dir) / f"{job.method}.yaml"),
        "--seed",
        str(job.seed),
        "--log_dir",
        str(job.out / "run"),
    ]
    if takes_budget(job, args):
        cmd += ["--cost_limits", str(args.cost_limit)]
    if args.max_iterations:
        cmd += ["--max_iterations", str(args.max_iterations)]
    return cmd + list(args.extra or [])


def last_checkpoint(run_root: Path) -> Path | None:
    ckpts = sorted(run_root.rglob("model_*.pt"), key=lambda p: int(re.search(r"model_(\d+)", p.name).group(1)))
    return ckpts[-1] if ckpts else None


def eval_log_name(policy: str) -> str:
    """``eval.log`` for the deterministic policy (the historical name), ``eval_<policy>.log`` otherwise."""
    return "eval.log" if policy == "deterministic" else f"eval_{policy}.log"


def eval_cmd(job: Job, ckpt: Path, args: argparse.Namespace, policy: str = "deterministic") -> list[str]:
    cmd = [
        args.python,
        "scripts/eval/eval_safety_gymnasium.py",
        "--env_id",
        f"{args.env_prefix}{job.task}",
        "--num_envs",
        str(args.eval_episodes),
        "--episodes",
        str(args.eval_episodes),
        "--device",
        args.device,
        "--config",
        str(Path(args.config_dir) / f"{job.method}.yaml"),
        "--checkpoint",
        str(ckpt),
        "--policy",
        policy,
    ]
    if policy != "deterministic":
        # Per-episode costs for the tail statistics; the deterministic pass keeps its historical
        # command unless asked for more than one policy.
        cmd += ["--eval_csv", str(job.out / f"eval_{policy}.csv")]
    elif len(args.eval_policies) > 1:
        cmd += ["--eval_csv", str(job.out / "eval_deterministic.csv")]
    if takes_budget(job, args):
        cmd += ["--cost_limits", str(args.cost_limit)]
    return cmd


def parse_training_tail(log: Path) -> dict:
    """Last logged training-episode means (stochastic policy) from the runner's console output."""
    text = log.read_text(errors="replace") if log.exists() else ""
    out = {}
    for key, pat in (
        ("train_reward", r"Mean episode reward:\s*" + _FLOAT),
        ("train_cost", r"Mean episode cost:\s*" + _FLOAT),
    ):
        hits = re.findall(pat, text)
        if hits:
            out[key] = float(hits[-1])
    steps = re.findall(r"Total timesteps:\s*([0-9]+)", text)
    if steps:
        out["env_steps"] = int(steps[-1])
    return out


def parse_eval(log: Path, prefix: str = "") -> dict:
    text = log.read_text(errors="replace")
    reward = re.search(r"Mean reward:\s*" + _FLOAT, text)
    cost = re.search(r"Mean cost:\s*" + _FLOAT, text)
    if not (reward and cost):
        raise ValueError(f"no evaluation summary in {log}")
    out = {f"{prefix}reward": float(reward.group(1)), f"{prefix}cost": float(cost.group(1))}
    # Tail statistics (safe_rl.utils.tail_eval.format_summary), when the evaluator printed them.
    for key, pat in (
        ("cost_p90", r"p90 " + _FLOAT),
        ("cost_cvar_0.9", r"CVaR0\.9 " + _FLOAT),
        ("budget_exceedance_rate", r"over-budget " + _FLOAT + "%"),
    ):
        hit = re.search(pat, text)
        if hit:
            value = float(hit.group(1))
            out[f"{prefix}{key}"] = value / 100.0 if key == "budget_exceedance_rate" else value
    return out


def start(job: Job, cmd: list[str], log_name: str, env: dict) -> None:
    job.out.mkdir(parents=True, exist_ok=True)
    log = open(job.out / log_name, "w")
    log.write("$ " + " ".join(cmd) + "\n")
    log.flush()
    job.proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", nargs="+", default=["safe_goal_point-L1"], help="Env ids without the --env_prefix.")
    p.add_argument(
        "--env_prefix",
        default="Crax-",
        help="Env id prefix: Crax- (CRAX) or SafeMjx- (safe MuJoCo Playground tasks, e.g. CartpoleSwingup).",
    )
    p.add_argument("--methods", nargs="+", required=True, help="Config names under --config_dir.")
    p.add_argument("--seeds", nargs="+", type=int, default=[1])
    p.add_argument("--parallel", type=int, default=2, help="Concurrent jobs (each ~3.5 GB RAM).")
    p.add_argument("--num_envs", type=int, default=4096, help="Envs for on-policy methods.")
    p.add_argument("--num_envs_off_policy", type=int, default=512, help="Envs for off-policy methods.")
    p.add_argument("--max_iterations", type=int, default=None, help="Override the configs' max_iterations.")
    p.add_argument("--cost_limit", type=float, default=25.0)
    p.add_argument("--eval_episodes", type=int, default=128)
    p.add_argument(
        "--eval_policies",
        nargs="+",
        default=["deterministic"],
        choices=["deterministic", "stochastic"],
        help=(
            "Policies to evaluate the final checkpoint with, each on a fresh env (never the training env). "
            "Deterministic results keep the plain keys in result.json; stochastic ones get a 'stoch_' prefix."
        ),
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--config_dir", default="config/crax")
    p.add_argument("--out", default="logs/crax_bench")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--wandb_mode", default=os.environ.get("WANDB_MODE", "online"))
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="After '--': extra train-script flags.")
    args = p.parse_args()
    if args.extra and args.extra[0] == "--":
        args.extra = args.extra[1:]

    out = Path(args.out)
    jobs = [
        Job(t, m, s, out / t / m / f"s{s}")
        for s in args.seeds
        for t in args.tasks
        for m in args.methods
        if not (out / t / m / f"s{s}" / "result.json").exists()
    ]
    print(f"[crax-bench] {len(jobs)} job(s) to run, {args.parallel} at a time")
    if args.dry_run:
        for job in jobs:
            print("  " + " ".join(train_cmd(job, args)))
        return

    # MUJOCO_GL from the caller wins (clusters without EGL set it to "disable"); egl otherwise.
    mujoco_gl = os.environ.get("MUJOCO_GL", "egl")
    env = dict(os.environ, MUJOCO_GL=mujoco_gl, XLA_PYTHON_CLIENT_PREALLOCATE="false", WANDB_MODE=args.wandb_mode)
    pending, running = list(jobs), []
    while pending or running:
        while pending and len(running) < args.parallel:
            job = pending.pop(0)
            if job.out.exists():  # an earlier attempt failed: keep its logs, never mix checkpoints
                n = 1
                while job.out.with_name(f"{job.out.name}.failed{n}").exists():
                    n += 1
                job.out.rename(job.out.with_name(f"{job.out.name}.failed{n}"))
            start(job, train_cmd(job, args), "train.log", env)
            job.stage = "train"
            running.append(job)
            print(f"[crax-bench] {time.strftime('%H:%M:%S')} start {job.name}", flush=True)
        time.sleep(20)
        for job in list(running):
            code = job.proc.poll()
            if code is None:
                continue
            if code != 0:
                print(f"[crax-bench] {job.name}: {job.stage} FAILED (exit {code}), see {job.out}", flush=True)
                running.remove(job)
                continue
            if job.stage == "train":
                ckpt = last_checkpoint(job.out / "run")
                if ckpt is None:
                    print(f"[crax-bench] {job.name}: no checkpoint", flush=True)
                    running.remove(job)
                    continue
                job.ckpt = ckpt
                job.evals_left = list(args.eval_policies)
            if job.evals_left:
                policy = job.evals_left.pop(0)
                start(job, eval_cmd(job, job.ckpt, args, policy), eval_log_name(policy), env)
                job.stage = f"eval_{policy}"
                continue
            result = {"task": job.task, "method": job.method, "seed": job.seed, "checkpoint": str(job.ckpt)}
            for policy in args.eval_policies:
                prefix = "" if policy == "deterministic" else "stoch_"
                result.update(parse_eval(job.out / eval_log_name(policy), prefix=prefix))
            result.update(parse_training_tail(job.out / "train.log"))
            (job.out / "result.json").write_text(json.dumps(result, indent=2))
            prefix = "" if "reward" in result else "stoch_"
            print(
                f"[crax-bench] {time.strftime('%H:%M:%S')} done  {job.name}: "
                f"reward {result[prefix + 'reward']:.1f} cost {result[prefix + 'cost']:.1f}",
                flush=True,
            )
            running.remove(job)


if __name__ == "__main__":
    main()
