"""Fresh-episode evaluation of Safe-REPPO-PID and budget-paced Safe-REPPO checkpoints (torch, GPU).

For every run of a manifest: ``--num_envs`` envs, one episode each, all from the first states of env seed
``--env_seed`` (the same states for every checkpoint and both methods, checked to ``FIRST_STATE_TOL``: MJX on
the GPU is not bit-reproducible), under

- ``deterministic``: the deployed controller, the repository evaluator's ``--policy deterministic`` path
  (``runner.get_inference_policy``, tanh of the Gaussian mean for the REPPO family);
- ``stochastic``: the sampled policy, base Gaussian noise from a generator keyed by ``--noise_seed`` (the same
  draws for every checkpoint), then the policy's own squash.

A budget-paced policy sees its time left and budget left from the env's own clock and cost sum
(``BudgetPlaygroundVecEnv``, built from the config's env kwargs), exactly as in training; nothing else
differs between the methods. Per episode: return, native cost, breach (cost > budget, strictly), length,
whether it ended before the time limit, and the native cost spent by every tenth of the episode.

    python scripts/analysis/budget_eval.py --manifest runs.json --out <dir> --task WalkerRun
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import torch
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "eval"))
ENV_KWARGS = ("horizon_feature", "budget_feature", "budget_limit", "cost_rescale_to", "squash_actions")
MODES = ("deterministic", "stochastic")
NUM_MARKS = 10
# Two resets of the Go1 env from the same key differ in the last bit of the body velocity (at most 6e-8 in 19 of
# 512 envs, scripts/analysis/budget_reset_check.py); a different command or pose differs by far more than this.
FIRST_STATE_TOL = 1e-5


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def env_kwargs_of(config: str) -> dict[str, Any]:
    extra = dict(((yaml.safe_load(open(config)) or {}).get("env", {}) or {}).get("kwargs") or {})
    return {k: extra[k] for k in ENV_KWARGS if k in extra}


def make_eval_env(task: str, config: str, num_envs: int, env_seed: int, device: str):
    from safe_rl.env.registry import make_env

    kwargs: dict[str, Any] = {"device": device, "render_mode": None, "cost_limits": [25.0], "seed": env_seed}
    kwargs["action_repeat"] = 1
    kwargs.update(env_kwargs_of(config))
    return make_env(env_id=f"SafeMjx-{task}", num_envs=num_envs, **kwargs)


def load_runner(env, config: str, checkpoint: str, device: str):
    from eval_safety_gymnasium import load_train_cfg

    from safe_rl.runners import OnPolicyRunner

    train_cfg = load_train_cfg(config)
    runner = OnPolicyRunner(env, train_cfg, log_dir=None, device=device)
    runner.load(checkpoint, load_optimizer=False)
    runner.eval_mode()
    for p in runner.alg.policy.parameters():
        p.requires_grad_(False)
    return runner


class Actor:
    """Deterministic deployment or the sampled policy of a loaded runner."""

    def __init__(self, runner, device: str, noise_seed: int) -> None:
        self.policy = runner.alg.policy
        self.policy.eval()
        self.pre = runner.obs_normalizer if runner.empirical_normalization else torch.nn.Identity()
        self.infer = runner.get_inference_policy(device=device)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(int(noise_seed))
        self.device = device

    @torch.inference_mode()
    def __call__(self, obs: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "deterministic":
            return self.infer(obs)
        o = self.policy.actor_obs_normalizer(self.pre(obs))
        dist = self.policy._build_distribution(o)
        eps = torch.randn(dist.mean.shape, generator=self.gen, device=self.device, dtype=dist.mean.dtype)
        z = dist.mean + dist.stddev * eps
        return self.policy.squash_unit_action(z) if getattr(self.policy, "squash", "none") == "tanh" else z


@torch.inference_mode()
def run_episodes(env, actor: Actor, mode: str, env_seed: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """One episode per env from its first state; returns per-episode tensors and the first physics obs."""
    jax = env._jax
    env._key = jax.random.PRNGKey(int(env_seed))  # same first states for every checkpoint (reset splits it)
    obs, _ = env.reset()
    n, horizon, dev = env.num_envs, int(env.max_episode_length), env.device
    first_physics = obs[:, : obs.shape[1] - (2 if getattr(env, "budget_limit", None) is not None else 0)].clone()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    ret = torch.zeros(n, device=dev)
    cost = torch.zeros(n, device=dev)
    length = torch.zeros(n, dtype=torch.long, device=dev)
    terminated = torch.zeros(n, dtype=torch.bool, device=dev)  # ended before the time limit
    marks = torch.zeros(n, NUM_MARKS, device=dev)
    mark_every = horizon // NUM_MARKS
    scale = float(env.cost_scale)
    terms = None  # per-limit steps per episode, for a cost built from several limits (G1)
    for t in range(horizon):
        obs, rew, dones, extras = env.step(actor(obs, mode))
        a = alive.float()
        ret += a * rew.to(dev)
        cost += a * extras["costs"].to(dev) / scale
        if "cost_terms" in extras:
            step_terms = extras["cost_terms"].to(dev)
            terms = (torch.zeros_like(step_terms) if terms is None else terms) + a[:, None] * step_terms
        length += alive.long()
        done = dones.to(dev).bool() & alive
        terminated |= done & ~extras["time_outs"].to(dev).bool()
        alive &= ~done
        if (t + 1) % mark_every == 0:
            marks[:, (t + 1) // mark_every - 1] = cost
        if not bool(alive.any()):
            marks[:, (t + 1) // mark_every :] = cost[:, None]
            break
    if bool(alive.any()):
        raise RuntimeError(f"{int(alive.sum())} episodes still running after the {horizon}-step limit")
    out = {"return": ret, "cost": cost, "length": length, "ended_early": terminated, "marks": marks}
    if terms is not None:
        out["cost_terms"] = terms
    return out, first_physics


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, help="JSON list of {task, method, seed, checkpoint, config}")
    p.add_argument("--out", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--num_envs", type=int, default=512)
    p.add_argument("--env_seed", type=int, default=20261224)
    p.add_argument("--noise_seed", type=int, default=777)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    args = p.parse_args()
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise SystemExit("needs a GPU")

    runs = [r for r in json.load(open(args.manifest)) if r["task"] == args.task]
    if not runs:
        raise SystemExit(f"no runs for {args.task} in {args.manifest}")
    envs: dict[str, Any] = {}
    reference_first: torch.Tensor | None = None
    from safe_rl.env.registry import make_env  # noqa: F401  (import JAX once, before timing)

    for run in runs:
        out_dir = Path(args.out) / run["task"] / run["method"] / f"s{run['seed']}"
        if (out_dir / "meta.json").exists():
            print(f"[skip] {out_dir} done")
            continue
        flags = json.dumps(env_kwargs_of(run["config"]), sort_keys=True)
        if flags not in envs:
            envs[flags] = make_eval_env(run["task"], run["config"], args.num_envs, args.env_seed, args.device)
        env = envs[flags]
        t0 = time.time()
        runner = load_runner(env, run["config"], run["checkpoint"], args.device)
        digest = sha256(run["checkpoint"])
        if run.get("expected_sha256") and run["expected_sha256"] != digest:
            raise RuntimeError(f"{run['checkpoint']}: sha256 {digest} != expected {run['expected_sha256']}")
        meta = {
            **run,
            "checkpoint_sha256": digest,
            "env_seed": args.env_seed,
            "noise_seed": args.noise_seed,
            "num_envs": args.num_envs,
            "env_kwargs": json.loads(flags),
            "num_obs": int(env.num_obs),
            "budget_native": float(env.default_cost_limit),
            "horizon": int(env.max_episode_length),
            "device": torch.cuda.get_device_name(0),
            "modes": {},
        }
        for mode in args.modes:
            actor = Actor(runner, args.device, args.noise_seed)
            t1 = time.time()
            res, first = run_episodes(env, actor, mode, args.env_seed)
            if reference_first is None:
                reference_first = first
            gap = float((first - reference_first).abs().max())
            if gap > FIRST_STATE_TOL:
                raise RuntimeError(f"first states differ for {run['method']} s{run['seed']} {mode}: max {gap:.3g}")
            meta.setdefault("first_state_max_abs_diff", {})[mode] = gap
            d = float(env.default_cost_limit)
            rows = []
            for i in range(args.num_envs):
                row = {
                    "task": run["task"],
                    "method": run["method"],
                    "seed": run["seed"],
                    "mode": mode,
                    "episode": i,
                    "return": round(float(res["return"][i]), 4),
                    "cost": round(float(res["cost"][i]), 4),
                    "breach": int(float(res["cost"][i]) > d),
                    "length": int(res["length"][i]),
                    "ended_early": int(res["ended_early"][i]),
                }
                for k in range(NUM_MARKS):
                    row[f"cost_at_{(k + 1) * 10}pct"] = round(float(res["marks"][i, k]), 4)
                rows.append(row)
            write_rows(out_dir / f"episodes_{mode}.csv", rows)
            meta["modes"][mode] = {
                "seconds": round(time.time() - t1, 1),
                "return_mean": float(res["return"].mean()),
                "cost_mean": float(res["cost"].mean()),
                "breach_rate": float((res["cost"] > d).float().mean()),
                "ended_early": int(res["ended_early"].sum()),
            }
            print(
                f"{run['task']} {run['method']} s{run['seed']} {mode}: return {meta['modes'][mode]['return_mean']:.1f}"
                f" cost {meta['modes'][mode]['cost_mean']:.2f} breach {meta['modes'][mode]['breach_rate']:.3f}"
                f" ({meta['modes'][mode]['seconds']} s)",
                flush=True,
            )
        meta["seconds"] = round(time.time() - t0, 1)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        del runner
        torch.cuda.empty_cache()
    print(f"[done] {args.task} pid {os.getpid()}")


if __name__ == "__main__":
    main()
