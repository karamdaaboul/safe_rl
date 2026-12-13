"""Summarise ``run_crax_bench.py`` results: mean +- std over seeds per task and method.

    python scripts/bench/summarize_crax_bench.py logs/crax_bench [--markdown out.md]

Two verdicts per row. "train" is the CRAX paper's protocol: its final performance is the
training-time ``episodic/sum_reward`` and ``episodic/cost`` of the stochastic policy averaged over
the last 10% of training steps (CRAX ``results/README.md``, ``--last_frac 0.1``; its evaluator also
defaults to ``deterministic_eval=False``). We average the runner's logged "Mean episode reward/cost"
over the last 10% of iterations in ``train.log`` (falling back to ``result.json``'s end-of-run
``train_*`` if the log is missing).
"det." is the stricter extra check: 128 episodes of the deterministic (mean-action) policy.

A method "meets the budget" when its mean episodic cost is at most the limit (25 by default),
"≈" when it is within 5% above it: methods that track the limit land on either side of it from
run to run, as the paper's do (P3O 25.2, FOCOPS 25.1). Reference numbers are the CRAX paper's
level-1 results (500M steps, 10 seeds).

SafeMjx runs train on costs rescaled so the task's budget reads as ``--cost_limit``; their logs also
carry the episode cost in the task's own unit ("Mean episode cost_native"). When present, every
cost and the limit are reported in that native unit (e.g. budget 100, Go1 20).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

# CRAX paper (arXiv 2606.20376 v4), level 1: (reward, cost).
PAPER = {
    "safe_goal_point-L1": {
        "ppo": (36.6, 100.4),
        "ppol_pid": (34.0, 24.9),
        "p3o": (33.6, 25.2),
        "focops": (37.2, 25.1),
        "ppo_lag": (34.3, 24.9),
        "crpo": (33.2, 24.8),
    },
    "safe_reacher-L1": {
        "ppo": (205.9, 84.8),
        "ppol_pid": (89.4, 23.4),
        "p3o": (98.6, 24.6),
        "focops": (149.4, 24.6),
        "ppo_lag": (100.2, 23.9),
        "crpo": (109.9, 21.3),
    },
    "safe_circle_point-L1": {
        "ppo": (127.0, 45.0),
        "ppol_pid": (90.5, 21.8),
        "p3o": (96.7, 29.0),
        "focops": (88.7, 32.5),
        "ppo_lag": (89.9, 25.3),
        "crpo": (114.5, 24.7),
    },
    "safe_push_point-L1": {
        "ppo": (64.5, 227.7),
        "ppol_pid": (17.2, 19.9),
        "p3o": (47.7, 26.7),
        "focops": (64.3, 24.4),
        "ppo_lag": (26.6, 17.6),
        "crpo": (17.3, 25.0),
    },
}

# Our methods without a row of their own in the paper, compared to their closest relative there.
PAPER_ALIAS = {"pcrpo": "crpo"}


ITER = re.compile(r"Learning iteration (\d+)/(\d+)")
METRIC = re.compile(r"Mean episode (reward|cost|cost_native): (-?[\d.]+(?:e-?\d+)?)")


def final_window(train_log: Path, frac: float) -> tuple[float, float, float | None] | None:
    """Mean logged episode (reward, cost, native cost or None) over the last ``frac`` of iterations."""
    if not train_log.exists():
        return None
    rows: list[tuple[int, dict[str, float]]] = []
    total = None
    for line in train_log.read_text(errors="replace").splitlines():
        if m := ITER.search(line):
            total = int(m.group(2))
            rows.append((int(m.group(1)), {}))
        elif rows and (m := METRIC.search(line)):
            rows[-1][1][m.group(1)] = float(m.group(2))
    if total is None:
        return None
    tail = [v for it, v in rows if it >= (1.0 - frac) * total and {"reward", "cost"} <= v.keys()]
    if not tail:
        return None
    native = [v["cost_native"] for v in tail if "cost_native" in v]
    return (
        statistics.mean(v["reward"] for v in tail),
        statistics.mean(v["cost"] for v in tail),
        statistics.mean(native) if len(native) == len(tail) else None,
    )


def native_scale(train_log: Path) -> float:
    """Native cost per logged cost unit (1.0 unless the run logged ``cost_native``)."""
    pairs: list[tuple[float, float]] = []
    current: dict[str, float] = {}
    for line in train_log.read_text(errors="replace").splitlines() if train_log.exists() else []:
        if ITER.search(line):
            current = {}
        elif m := METRIC.search(line):
            current[m.group(1)] = float(m.group(2))
            if {"cost", "cost_native"} <= current.keys() and current["cost"] > 0:
                pairs.append((current["cost_native"], current["cost"]))
                current = {}
    return statistics.median(n / c for n, c in pairs) if pairs else 1.0


def fmt(values: list[float]) -> str:
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.1f}"
    return f"{statistics.mean(values):.1f} ± {statistics.stdev(values):.1f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--cost_limit", type=float, default=25.0)
    p.add_argument("--markdown", type=Path, default=None, help="Also write the table to this file.")
    p.add_argument("--methods", nargs="*", default=None, help="Only these method dirs (default: all).")
    p.add_argument("--last_frac", type=float, default=0.1, help="Training window for the train verdict.")
    args = p.parse_args()

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for path in sorted(args.root.glob("*/*/s*/result.json")):
        # Only s<seed>; the launcher keeps an earlier attempt of a seed as s<seed>.failed<n>.
        if not re.fullmatch(r"s\d+", path.parent.name):
            continue
        # Group by directory, not by the "method" field: superseded runs are kept by renaming their
        # method dir (cup -> cup_v4), and their result.json still says "cup".
        task, method = path.parent.parent.parent.name, path.parent.parent.name
        if args.methods is None or method in args.methods:
            r = json.loads(path.read_text())
            window = final_window(path.parent / "train.log", args.last_frac)
            scale = native_scale(path.parent / "train.log")
            r["scale"] = scale
            r["cost"] = r["cost"] * scale  # deterministic eval cost, logged in the training unit
            if window is not None:
                r["train_reward"], r["train_cost"] = window[0], window[1] * scale
            groups[(task, method)].append(r)

    def verdict(costs: list[float], limit: float) -> str:
        if not costs:
            return "-"
        mean_cost = statistics.mean(costs)
        return "yes" if mean_cost <= limit else "≈" if mean_cost <= 1.05 * limit else "no"

    lines = []
    for task in sorted({t for t, _ in groups}):
        scales = [r["scale"] for (t, _), runs in groups.items() if t == task for r in runs]
        limit = args.cost_limit * statistics.median(scales)
        lines += [
            f"### {task} (cost limit {limit:g})",
            "",
            (
                f"| method | seeds | train reward (last {args.last_frac:.0%}) | train cost | ≤ budget (train)"
                " | det. reward | det. cost"
                " | ≤ budget (det.) | paper R / C |"
            ),
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for (t, method), runs in sorted(groups.items()):
            if t != task:
                continue
            costs = [r["cost"] for r in runs]
            train_costs = [r["train_cost"] for r in runs if "train_cost" in r]
            ref = PAPER.get(task, {}).get(method)
            ref_s = f"{ref[0]:.1f} / {ref[1]:.1f}" if ref else "-"
            alias = PAPER_ALIAS.get(method)
            if ref is None and alias in PAPER.get(task, {}):
                ref = PAPER[task][alias]
                ref_s = f"{ref[0]:.1f} / {ref[1]:.1f} ({alias})"
            lines.append(
                f"| {method} | {len(runs)} | {fmt([r['train_reward'] for r in runs if 'train_reward' in r])} | "
                f"{fmt(train_costs)} | {verdict(train_costs, limit)} | {fmt([r['reward'] for r in runs])} | "
                f"{fmt(costs)} | {verdict(costs, limit)} | {ref_s} |"
            )
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.markdown:
        args.markdown.write_text(text + "\n")


if __name__ == "__main__":
    main()
