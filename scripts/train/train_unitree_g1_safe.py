"""Train safe_rl algorithms on Unitree's G1 walking task (unitree_rl_mjlab, mjlab / MuJoCo-Warp) with the G1 safety
cost (safe_rl/env/unitree_g1_safety.py).

The env is Unitree's own (``load_env_cfg(task)`` from unitree_rl_mjlab, unchanged) plus the unsafe-step cost through
unitree_rl_mjlab's cost manager. The algorithm, policy and runner come from a safe_rl YAML config (safe_rl's PPO, not
rsl_rl's), e.g. config/unitree_g1/ppo.yaml. Checkpoints and logs go to ``--log_dir``.

    PYTHONPATH=<safe_rl>:<unitree_rl_mjlab> python scripts/train/train_unitree_g1_safe.py \
        --task Unitree-G1-Flat --config config/unitree_g1/ppo.yaml --seed 1 --num_envs 4096 --log_dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import yaml

# mjlab before torch: it loads libicui18n, which may need a newer libstdc++ than torch pins.
import mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import list_tasks, load_env_cfg

import src.tasks  # noqa: F401  (unitree_rl_mjlab: registers the Unitree-* tasks)

import torch  # noqa: E402

from safe_rl.env.registry import make_env  # noqa: E402
from safe_rl.env.unitree_g1_safety import G1_COST_TERMS, make_safe_g1_cfg, scale_g1_pushes  # noqa: E402
from safe_rl.env.wrappers.safe_budget_vec_env import SafeBudgetVecEnv  # noqa: E402
from safe_rl.runners import OnPolicyRunner  # noqa: E402


def load_config(path: str) -> tuple[dict, int, dict]:
    """safe_rl YAML -> (train_cfg for OnPolicyRunner, max_iterations, the YAML's env section)."""
    raw = yaml.safe_load(open(path))
    runner = dict(raw.get("runner", {}))
    iterations = int(runner.pop("max_iterations"))
    runner.pop("experiment_name", None)
    train_cfg = {"algorithm": dict(raw["algorithm"]), "policy": dict(raw["policy"]), **runner}
    return train_cfg, iterations, dict(raw.get("env", {}))


BUDGET_KEYS = ("cost_rescale_to", "horizon_feature", "budget_feature", "early_end_cost", "fall_cost")
PUSH_KEYS = ("push_scale", "push_interval_s")


def build_vec_env(task: str, num_envs: int, seed: int, cost_limit: float, device: str, env_section: dict | None = None):
    """Unitree's env cfg for ``task`` with the G1 safety cost, built and wrapped as a safe_rl VecEnv.

    If the config's env section sets any of ``BUDGET_KEYS``, the VecEnv is wrapped in ``SafeBudgetVecEnv`` (cost
    rescaling, early-end charge, time/budget observation columns: the Playground adapter's options), with the
    budget ``cost_limit`` in native unsafe steps.
    """
    from src.envs import build_env

    if task not in list_tasks():
        raise SystemExit(f"unknown task {task!r}")
    env_cfg = load_env_cfg(task)
    env_cfg.scene.num_envs = int(num_envs)
    env_cfg.seed = int(seed)
    push = {k: (env_section or {})[k] for k in PUSH_KEYS if (env_section or {}).get(k) is not None}
    if push:
        # Stronger, more frequent pushes during training (both keys needed).
        if set(push) != set(PUSH_KEYS):
            raise SystemExit(f"set both {PUSH_KEYS} or neither; got {sorted(push)}")
        scale_g1_pushes(env_cfg, float(push["push_scale"]), push["push_interval_s"])
    if (env_section or {}).get("task_costs"):
        # The task brings its own costs and budgets (e.g. the obstacle navigation task); no G1 walking cost, no wrapper.
        if getattr(env_cfg, "costs", None) is None:
            raise SystemExit(f"task_costs is set but {task!r} defines no costs")
        opts = {k: env_section[k] for k in BUDGET_KEYS if env_section.get(k) is not None}
        if opts:
            raise SystemExit(f"task_costs cannot be combined with the budget wrapper options {sorted(opts)}")
        env = build_env(env_cfg, device)
        return make_env(env_id=task, env=env, clip_actions=None), env_cfg
    env_cfg = make_safe_g1_cfg(env_cfg, cost_limit)
    env = build_env(env_cfg, device)
    vec_env = make_env(env_id=task, env=env, clip_actions=None)
    opts = {k: (env_section or {})[k] for k in BUDGET_KEYS if (env_section or {}).get(k) is not None}
    if opts:
        vec_env = SafeBudgetVecEnv(vec_env, budget=cost_limit, cost_term_names=G1_COST_TERMS, **opts)
    return vec_env, env_cfg


def _push_meta(env_cfg) -> dict | None:
    """The push event the env was built with (strength and interval), for the run record."""
    term = getattr(env_cfg, "events", {}).get("push_robot")
    if term is None:
        return None
    vr = term.params.get("velocity_range", {})
    return {"velocity_range": {k: list(v) for k, v in vr.items()}, "interval_range_s": list(term.interval_range_s)}


def fill_task_budgets(alg_cfg: dict, task_limits: list[float]) -> None:
    """Replace every ``"task"`` budget entry (``cost_limits``, ``pid_cost_limits``) with the task's own budgets.

    The PID must target the task's budgets: an explicit ``pid_cost_limits`` list (or ``cost_limits`` when there is
    none) has to equal them. An explicit ``cost_limits`` next to ``pid_cost_limits`` only sets Safe REPPO's cost scale.
    """
    for key in ("cost_limits", "pid_cost_limits"):
        if alg_cfg.get(key) == "task":
            alg_cfg[key] = [float(d) for d in task_limits]
    target = alg_cfg.get("pid_cost_limits", alg_cfg.get("cost_limits"))
    if target is None or [float(d) for d in target] != [float(d) for d in task_limits]:
        raise SystemExit(f"the PID target {target} is not the task's budgets {task_limits}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="Unitree-G1-Flat")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--max_iterations", type=int, default=None, help="overrides the config (smoke tests)")
    p.add_argument("--log_dir", required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise SystemExit("needs a GPU")

    if args.task.startswith("Unitree-G1-Nav"):
        walker = os.environ.get("G1_VELOCITY_POLICY_PATH", "")
        if not walker or not Path(walker).exists():
            raise SystemExit("the navigation tasks need G1_VELOCITY_POLICY_PATH (the frozen walker) set before launch")
    train_cfg, iterations, env_section = load_config(args.config)
    if args.max_iterations is not None:
        iterations = int(args.max_iterations)
    cost_limit = float(env_section.get("cost_limit", 60.0))
    train_cfg["seed"] = args.seed
    torch.manual_seed(args.seed)

    vec_env, env_cfg = build_vec_env(args.task, args.num_envs, args.seed, cost_limit, args.device, env_section)
    if "REPPO" in str(train_cfg["algorithm"]["class_name"]):
        # REPPO bootstraps timeouts from the episode's last state; mjlab does not return it, the adapter snapshots it.
        vec_env.enable_final_observations(stateful=True)
        # Only the budget wrapper is unwrapped: MjlabVecEnv's own .env is the mjlab env, which has no snapshot groups.
        inner = vec_env.env if isinstance(vec_env, SafeBudgetVecEnv) else vec_env
        if not inner._snapshot_groups:
            raise SystemExit("this task's observations cannot be snapshotted before a reset (history or delay)")
    if env_section.get("task_costs"):
        fill_task_budgets(train_cfg["algorithm"], list(vec_env.cost_limits))
    elif env_section.get("fall_cost") is not None:
        # Two costs: unsafe steps (budget) and falls (target 0). Only Safe REPPO separates the PID target
        # (pid_cost_limits) from the positive cost scale (cost_limits) a zero target needs.
        if train_cfg["algorithm"]["class_name"] != "SafeREPPO":
            raise SystemExit("fall_cost needs SafeREPPO (a zero PID target with a separate cost scale)")
        train_cfg["algorithm"]["cost_limits"] = list(vec_env.cost_scale_refs)
        train_cfg["algorithm"]["pid_cost_limits"] = list(vec_env.cost_limits)
    elif train_cfg["algorithm"].get("cost_limits") is not None:
        # In the env's cost unit: the rescaled budget when cost_rescale_to is set, else native unsafe steps.
        train_cfg["algorithm"]["cost_limits"] = list(getattr(vec_env, "cost_limits", [cost_limit]))

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "task": args.task,
        "config": args.config,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "max_iterations": iterations,
        "cost_limit_native": cost_limit,
        "budget_options": {k: env_section[k] for k in BUDGET_KEYS if env_section.get(k) is not None},
        "cost_limits_env_unit": list(train_cfg["algorithm"].get("cost_limits") or []),
        "pid_cost_limits": list(train_cfg["algorithm"].get("pid_cost_limits") or []),
        "task_costs": bool(env_section.get("task_costs")),
        "push_robot": _push_meta(env_cfg),
        "walker": os.environ.get("G1_VELOCITY_POLICY_PATH", "") if args.task.startswith("Unitree-G1-Nav") else "",
        "num_steps_per_env": int(train_cfg["num_steps_per_env"]),
        "env_steps": int(train_cfg["num_steps_per_env"]) * int(args.num_envs) * iterations,
        "step_dt": float(vec_env.step_dt),
        "max_episode_length": int(vec_env.max_episode_length),
        "device": torch.cuda.get_device_name(0),
        "unitree_rl_mjlab": os.environ.get("UNITREE_RL_MJLAB_COMMIT", "unknown"),
    }
    (log_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    (log_dir / "train_cfg.yaml").write_text(yaml.safe_dump(train_cfg, sort_keys=False))
    print(json.dumps(meta), flush=True)

    runner = OnPolicyRunner(vec_env, train_cfg, log_dir=str(log_dir), device=args.device)
    t0 = time.time()
    runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=True)
    meta["train_seconds"] = round(time.time() - t0, 1)
    (log_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] {args.task} seed {args.seed}: {iterations} iterations in {meta['train_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
