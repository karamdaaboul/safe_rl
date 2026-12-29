"""Deployment under changed physics and pushes (torch, GPU): Go1 and the safe G1 humanoid.

Trained policies, deployed (``deterministic``: tanh of the Gaussian mean, the repository evaluator's path) under four
conditions:

- ``nominal``: nominal physics, no pushes (G1 pushes by default, so they are switched off here);
- ``physics``: every env gets its own physics, drawn once from ``--physics_seed`` by MuJoCo Playground's own
  domain randomizer for the task (Go1: floor friction, joint friction and armature, link masses, torso mass, centre of
  mass, ``qpos0``), the randomizer Playground trains its real-robot policies with;
- ``pushes``: Playground's own pushes switched on with its default settings (Go1 ``pert_config``: torso velocity
  kicks of 0 to 3 m/s lasting 0.05 to 0.2 s, every 1 to 3 s; G1 ``push_config``: 0.1 to 2.0 m/s every 5 to 10 s);
- ``physics_pushes``: both.

Every policy meets the same envs: the same first states (checked to ``FIRST_STATE_TOL``), the same physics draws
and the same pushes (the push draws come from the env's own key, which no action touches), so episodes pair by
index. Per episode: return, native cost, breach (cost > budget, strictly), length, whether it ended before the
time limit, the native cost spent by every tenth of the episode and, for G1, each limit's steps. Resumable: runs
with a ``meta.json`` are skipped.

    python scripts/analysis/robust_eval.py --manifest runs.json --out <dir> --task Go1JoystickFlatTerrain
"""

from __future__ import annotations

import argparse
import json
import os
import time
import torch
from pathlib import Path
from typing import Any

from budget_eval import FIRST_STATE_TOL, NUM_MARKS, Actor, env_kwargs_of, load_runner, run_episodes, sha256, write_rows

CONDITIONS = {  # name: (random physics, pushes)
    "nominal": (False, False),
    "physics": (True, False),
    "pushes": (False, True),
    "physics_pushes": (True, True),
}


PUSH_KEYS = ("pert_config", "push_config")  # Playground's names for its pushes: Go1's, G1's


def push_key(task: str) -> str:
    from mujoco_playground import registry

    config = registry.get_default_config(task)
    for key in PUSH_KEYS:
        if key in config:
            return key
    raise ValueError(f"{task} has no {' or '.join(PUSH_KEYS)}: Playground has no pushes for it")


def push_config(task: str, enable: bool = True) -> dict[str, Any]:
    """Playground's own push settings for ``task``, switched on or off (the full dict, so no default is lost)."""
    from mujoco_playground import registry

    pushes = registry.get_default_config(task)[push_key(task)].to_dict()
    pushes["enable"] = bool(enable)
    return pushes


def push_env_config(task: str, pushes: bool) -> dict[str, Any] | None:
    """The env_config of a condition: pushes on, or off for a task that pushes by default (G1; Go1 does not)."""
    from mujoco_playground import registry

    key = push_key(task)
    if pushes or bool(registry.get_default_config(task)[key].enable):
        return {key: push_config(task, pushes)}
    return None


def make_robust_env(task: str, config: str, condition: str, num_envs: int, env_seed: int, physics_seed: int, device):
    from safe_rl.env.registry import make_env

    physics, pushes = CONDITIONS[condition]
    kwargs: dict[str, Any] = {"device": device, "render_mode": None, "cost_limits": [25.0], "seed": env_seed}
    kwargs["action_repeat"] = 1
    kwargs.update(env_kwargs_of(config))
    if physics:
        kwargs["physics_randomization_seed"] = physics_seed
    env_config = push_env_config(task, pushes)
    if env_config is not None:
        kwargs["env_config"] = env_config
    return make_env(env_id=f"SafeMjx-{task}", num_envs=num_envs, **kwargs)


def episode_rows(run: dict, res: dict[str, torch.Tensor], budget: float, term_names=()) -> list[dict]:
    rows = []
    for i in range(res["return"].numel()):
        row = {
            "task": run["task"],
            "method": run["method"],
            "seed": run["seed"],
            "mode": "deterministic",
            "episode": i,
            "return": round(float(res["return"][i]), 4),
            "cost": round(float(res["cost"][i]), 4),
            "breach": int(float(res["cost"][i]) > budget),
            "length": int(res["length"][i]),
            "ended_early": int(res["ended_early"][i]),
        }
        for k in range(NUM_MARKS):
            row[f"cost_at_{(k + 1) * 10}pct"] = round(float(res["marks"][i, k]), 4)
        for k, name in enumerate(term_names):  # steps that broke each limit (a step can break several)
            row[f"cost_term_{name}"] = round(float(res["cost_terms"][i, k]), 4)
        rows.append(row)
    return rows


def evaluate_condition(condition: str, runs: list[dict], args: argparse.Namespace) -> None:
    envs: dict[str, Any] = {}
    reference_first: torch.Tensor | None = None
    for run in runs:
        out_dir = Path(args.out) / condition / run["task"] / run["method"] / f"s{run['seed']}"
        if (out_dir / "meta.json").exists():
            print(f"[skip] {out_dir} done")
            continue
        flags = json.dumps(env_kwargs_of(run["config"]), sort_keys=True)
        if flags not in envs:
            envs[flags] = make_robust_env(
                run["task"], run["config"], condition, args.num_envs, args.env_seed, args.physics_seed, args.device
            )
        env = envs[flags]
        t0 = time.time()
        runner = load_runner(env, run["config"], run["checkpoint"], args.device)
        digest = sha256(run["checkpoint"])
        if run.get("expected_sha256") and run["expected_sha256"] != digest:
            raise RuntimeError(f"{run['checkpoint']}: sha256 {digest} != expected {run['expected_sha256']}")
        invalid_before = env.num_invalid_states
        res, first = run_episodes(env, Actor(runner, args.device, noise_seed=0), "deterministic", args.env_seed)
        if reference_first is None:
            reference_first = first
        gap = float((first - reference_first).abs().max())
        if gap > FIRST_STATE_TOL:
            raise RuntimeError(f"{condition}: first states differ for {run['method']} s{run['seed']}: max {gap:.3g}")
        budget = float(env.default_cost_limit)
        term_names = tuple(getattr(env, "cost_term_names", ()))
        write_rows(out_dir / "episodes_deterministic.csv", episode_rows(run, res, budget, term_names))
        physics, pushes = CONDITIONS[condition]
        summary = {
            "return_mean": float(res["return"].mean()),
            "cost_mean": float(res["cost"].mean()),
            "breach_rate": float((res["cost"] > budget).float().mean()),
            "ended_early": int(res["ended_early"].sum()),
        }
        for k, name in enumerate(term_names):
            summary[f"cost_term_{name}_mean"] = float(res["cost_terms"][:, k].mean())
        meta = {
            **run,
            "condition": condition,
            "random_physics": physics,
            "physics_seed": args.physics_seed if physics else None,
            "pushes": push_config(run["task"]) if pushes else None,
            "env_config": push_env_config(run["task"], pushes),
            "checkpoint_sha256": digest,
            "env_seed": args.env_seed,
            "num_envs": args.num_envs,
            "mode": "deterministic",
            "env_kwargs": json.loads(flags),
            "num_obs": int(env.num_obs),
            "budget_native": budget,
            "horizon": int(env.max_episode_length),
            "first_state_max_abs_diff": gap,
            "invalid_physics_states": int(env.num_invalid_states - invalid_before),
            "device": torch.cuda.get_device_name(0),
            "deterministic": summary,
            "seconds": round(time.time() - t0, 1),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(
            f"{condition} {run['method']} s{run['seed']}: return {summary['return_mean']:.2f} cost"
            f" {summary['cost_mean']:.2f} breach {summary['breach_rate']:.3f} fell {summary['ended_early']}"
            f" ({meta['seconds']} s)",
            flush=True,
        )
        del runner
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, help="JSON list of {task, method, seed, checkpoint, config}")
    p.add_argument("--out", required=True)
    p.add_argument("--task", default="Go1JoystickFlatTerrain")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    p.add_argument("--num_envs", type=int, default=512)
    p.add_argument("--env_seed", type=int, default=20261224)
    p.add_argument("--physics_seed", type=int, default=20261225)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise SystemExit("needs a GPU")
    runs = [r for r in json.load(open(args.manifest)) if r["task"] == args.task]
    if not runs:
        raise SystemExit(f"no runs for {args.task} in {args.manifest}")
    for condition in args.conditions:
        evaluate_condition(condition, runs, args)
    print(f"[done] {args.task} pid {os.getpid()}")


if __name__ == "__main__":
    main()
