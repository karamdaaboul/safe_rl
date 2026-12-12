"""Summarise ``run_crax_bench.py`` results: mean +- std over seeds per task and method.

    python scripts/bench/summarize_crax_bench.py logs/crax_bench [--markdown out.md]

A method "meets the budget" when its mean evaluated episodic cost is at most the limit (25 by
default), "≈" when it is within 5% above it: methods that track the limit land on either side of
it from run to run, as the paper's do (P3O 25.2, FOCOPS 25.1). Reference numbers are the CRAX
paper's level-1 results (500M steps, 10 seeds).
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
        "ppo": (36.6, 100.4), "ppol_pid": (34.0, 24.9), "p3o": (33.6, 25.2), "focops": (37.2, 25.1),
        "ppo_lag": (34.3, 24.9), "crpo": (33.2, 24.8),
    },
    "safe_reacher-L1": {
        "ppo": (205.9, 84.8), "ppol_pid": (89.4, 23.4), "p3o": (98.6, 24.6), "focops": (149.4, 24.6),
        "ppo_lag": (100.2, 23.9), "crpo": (109.9, 21.3),
    },
    "safe_circle_point-L1": {
        "ppo": (127.0, 45.0), "ppol_pid": (90.5, 21.8), "p3o": (96.7, 29.0), "focops": (88.7, 32.5),
        "ppo_lag": (89.9, 25.3), "crpo": (114.5, 24.7),
    },
    "safe_push_point-L1": {
        "ppo": (64.5, 227.7), "ppol_pid": (17.2, 19.9), "p3o": (47.7, 26.7), "focops": (64.3, 24.4),
        "ppo_lag": (26.6, 17.6), "crpo": (17.3, 25.0),
    },
}

# Our methods without a row of their own in the paper, compared to their closest relative there.
PAPER_ALIAS = {"pcrpo": "crpo"}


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
    args = p.parse_args()

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for path in sorted(args.root.glob("*/*/s*/result.json")):
        # Only s<seed>; the launcher keeps an earlier attempt of a seed as s<seed>.failed<n>.
        if not re.fullmatch(r"s\d+", path.parent.name):
            continue
        r = json.loads(path.read_text())
        groups[(r["task"], r["method"])].append(r)

    lines = []
    for task in sorted({t for t, _ in groups}):
        lines += [f"### {task}", "",
                  "| method | seeds | eval reward | eval cost | ≤ budget | train reward | train cost | paper R / C |",
                  "|---|---|---|---|---|---|---|---|"]
        for (t, method), runs in sorted(groups.items()):
            if t != task:
                continue
            costs = [r["cost"] for r in runs]
            mean_cost = statistics.mean(costs)
            ok = "yes" if mean_cost <= args.cost_limit else "≈" if mean_cost <= 1.05 * args.cost_limit else "no"
            ref = PAPER.get(task, {}).get(method)
            ref_s = f"{ref[0]:.1f} / {ref[1]:.1f}" if ref else "-"
            alias = PAPER_ALIAS.get(method)
            if ref is None and alias in PAPER.get(task, {}):
                ref = PAPER[task][alias]
                ref_s = f"{ref[0]:.1f} / {ref[1]:.1f} ({alias})"
            lines.append(
                f"| {method} | {len(runs)} | {fmt([r['reward'] for r in runs])} | {fmt(costs)} | {ok} | "
                f"{fmt([r['train_reward'] for r in runs if 'train_reward' in r])} | "
                f"{fmt([r['train_cost'] for r in runs if 'train_cost' in r])} | {ref_s} |"
            )
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.markdown:
        args.markdown.write_text(text + "\n")


if __name__ == "__main__":
    main()
