"""Learning curves of a CRAX benchmark: episode return and episode cost per method, one figure per task.

Reads the runs that ``run_crax_bench.py`` writes (``<root>/<task>/<method>/s<seed>/train.log``) and
plots the runner's logged "Mean episode reward" and "Mean episode cost" (the cumulative reward and
cost of an episode) against environment steps. Each curve is the mean over the seeds found, after
a moving average over 2% of the run; the cost panel carries the cost limit as a dashed line.

    python scripts/bench/plot_crax_bench.py logs/crax_bench --out_dir docs/images
    python scripts/bench/plot_crax_bench.py logs/crax_bench --methods ppo ppol_pid fppo_v2=FPPO

``--methods`` takes method directories, each optionally ``dir=Label``. The first method named
``ppo`` (or any method listed in ``--reference``) is drawn in grey as the unconstrained reference.
"""

from __future__ import annotations

import argparse
import numpy as np
import re
from pathlib import Path

ITER = re.compile(r"Learning iteration (\d+)/(\d+)")
METRIC = re.compile(r"Mean episode (reward|cost|length): (-?[\d.]+(?:e-?\d+)?)")
TOTAL = re.compile(r"Total timesteps: (\d+)")
PER_ITER = re.compile(r"transitions/iter:\s+(\d+)")

DEFAULT_METHODS = [
    "ppo=PPO (no constraint)",
    "ppol_pid=PPOL-PID",
    "p3o=P3O",
    "cup=CUP",
    "focops=FOCOPS",
    "cpo=CPO",
    "pcrpo=PCRPO",
    "safe_sac=SafeSAC",
    "fppo=FPPO",
]
TASK_TITLES = {
    "safe_goal_point-L1": "Point Goal (level 1)",
    "safe_reacher-L1": "Reacher (level 1)",
    "safe_circle_point-L1": "Point Circle (level 1)",
}

# Categorical slots in fixed order (validated for colour-vision deficiency on adjacent pairs, both modes).
THEMES = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e8e8e8",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    },
    "dark": {
        "surface": "#191919",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#303030",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    },
}


def read_curve(train_log: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(env steps, episode reward, episode cost) per logged iteration, or None if nothing was logged."""
    per_iter = None
    rows: list[dict[str, float]] = []
    for line in train_log.read_text(errors="replace").splitlines():
        if per_iter is None and (m := PER_ITER.search(line)):
            per_iter = int(m.group(1))
        if m := ITER.search(line):
            rows.append({"iter": int(m.group(1))})
        elif rows and (m := METRIC.search(line)):
            rows[-1].setdefault(m.group(1), float(m.group(2)))
        elif rows and (m := TOTAL.search(line)):
            rows[-1]["steps"] = float(m.group(1))
    steps, reward, cost = [], [], []
    for r in rows:
        if not {"reward", "cost"} <= r.keys() or r.get("length", 2.0) <= 1.0:
            continue  # no finished episode yet
        if "steps" in r:
            steps.append(r["steps"])
        elif per_iter is not None:
            steps.append((r["iter"] + 1) * per_iter)
        else:
            continue
        reward.append(r["reward"])
        cost.append(r["cost"])
    if len(steps) < 2:
        return None
    return np.asarray(steps), np.asarray(reward), np.asarray(cost)


def smooth(values: np.ndarray, frac: float = 0.02) -> np.ndarray:
    """Centred moving average over ``frac`` of the points (edges use the points available)."""
    w = max(1, int(round(frac * len(values))))
    if w == 1:
        return values
    kernel = np.ones(w)
    num = np.convolve(values, kernel, mode="same")
    den = np.convolve(np.ones_like(values), kernel, mode="same")
    return num / den


def mean_curve(runs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n_grid: int = 300):
    """Average the seeds on a common step grid, each seed smoothed first."""
    end = min(r[0][-1] for r in runs)
    start = max(r[0][0] for r in runs)
    grid = np.linspace(start, end, n_grid)
    rew = np.mean([np.interp(grid, s, smooth(r)) for s, r, _ in runs], axis=0)
    cost = np.mean([np.interp(grid, s, smooth(c)) for s, _, c in runs], axis=0)
    return grid, rew, cost


def style_axis(ax, theme):
    ax.set_facecolor(theme["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme["grid"])
    ax.tick_params(colors=theme["muted"], labelsize=9, length=0, pad=6)
    ax.grid(True, axis="y", color=theme["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(theme["muted"])
    ax.yaxis.label.set_color(theme["muted"])


def plot_task(task, curves, labels, reference, cost_limit, theme_name, out_path, n_seeds_note):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    theme = THEMES[theme_name]
    fig, (ax_r, ax_c) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    fig.patch.set_facecolor(theme["surface"])
    slot = 0
    handles = []
    safe_cost_max = cost_limit
    for method, (grid, rew, cost) in curves.items():
        x = grid / 1e6
        if method in reference:
            color, lw, z = theme["muted"], 1.4, 2
        else:
            color, lw, z = theme["series"][slot % len(theme["series"])], 1.6, 3
            slot += 1
            safe_cost_max = max(safe_cost_max, float(np.max(cost)))
        (h,) = ax_r.plot(x, rew, color=color, linewidth=lw, zorder=z, label=labels[method])
        ax_c.plot(x, cost, color=color, linewidth=lw, zorder=z)
        handles.append(h)

    # Keep the constrained methods readable: the unconstrained reference may run off the top.
    top = max(2.4 * cost_limit, 1.1 * safe_cost_max)
    ax_c.set_ylim(0, top)
    for method in reference:
        if method in curves and np.max(curves[method][2]) > top:
            final = curves[method][2][-1]
            ax_c.annotate(
                f"{labels[method]} off scale, ends at {final:.0f}",
                xy=(1.0, 0.985),
                xycoords="axes fraction",
                ha="right",
                va="top",
                fontsize=8.5,
                color=theme["muted"],
            )
    ax_c.axhline(cost_limit, color=theme["muted"], linewidth=1.1, linestyle=(0, (6, 4)), zorder=4)
    ax_c.annotate(
        f"cost limit\n{cost_limit:g}",
        xy=(1.0, cost_limit),
        xycoords=("axes fraction", "data"),
        xytext=(6, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=8.5,
        color=theme["muted"],
        annotation_clip=False,
    )

    for ax, ylabel in ((ax_r, "Episode return (cumulative reward)"), (ax_c, "Episode cost (cumulative cost)")):
        style_axis(ax, theme)
        ax.set_xlabel("Environment steps (millions)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xlim(left=0)

    fig.text(0.01, 0.975, TASK_TITLES.get(task, task), fontsize=13, fontweight="bold", color=theme["text"], va="top")
    fig.text(0.01, 0.915, n_seeds_note, fontsize=9, color=theme["muted"], va="top")
    legend = fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.995, 0.985),
        ncol=5,
        frameon=False,
        fontsize=9,
        handlelength=1.6,
        columnspacing=1.2,
    )
    for text in legend.get_texts():
        text.set_color(theme["text"])
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(out_path, facecolor=theme["surface"])
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--out_dir", type=Path, default=Path("docs/images"))
    p.add_argument("--methods", nargs="*", default=DEFAULT_METHODS, help="Method dirs, each optionally dir=Label.")
    p.add_argument("--reference", nargs="*", default=["ppo"], help="Methods drawn in grey (no constraint).")
    p.add_argument("--tasks", nargs="*", default=list(TASK_TITLES))
    p.add_argument("--cost_limit", type=float, default=25.0)
    p.add_argument("--themes", nargs="*", default=["light", "dark"], choices=list(THEMES))
    args = p.parse_args()

    methods, labels = [], {}
    for spec in args.methods:
        name, _, label = spec.partition("=")
        methods.append(name)
        labels[name] = label or name
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for task in args.tasks:
        curves, seeds = {}, {}
        for method in methods:
            runs = []
            for seed_dir in sorted((args.root / task / method).glob("s*")):
                if re.fullmatch(r"s\d+", seed_dir.name) and (seed_dir / "train.log").exists():
                    curve = read_curve(seed_dir / "train.log")
                    if curve is not None:
                        runs.append(curve)
            if runs:
                curves[method] = mean_curve(runs)
                seeds[method] = len(runs)
        if not curves:
            print(f"{task}: no runs under {args.root / task}")
            continue
        counts = sorted(set(n for m, n in seeds.items() if m not in args.reference))
        seed_text = f"{counts[0]} seeds" if len(counts) == 1 else f"{counts[0]}-{counts[-1]} seeds"
        note = f"Mean of {seed_text} per method, 2% moving average."
        ends = {m: c[0][-1] for m, c in curves.items()}
        longest = max(ends.values())
        short = [m for m, e in ends.items() if e < 0.5 * longest]
        if short:
            names = ", ".join(f"{labels[m]} {ends[m] / 1e6:.0f}M" for m in short)
            note += f" Steps: {names}; the others {longest / 1e6:.0f}M."
        stem = task.replace("safe_", "").replace("-L1", "")
        for theme in args.themes:
            suffix = "" if theme == "light" else f"_{theme}"
            out = args.out_dir / f"crax_{stem}{suffix}.png"
            plot_task(task, curves, labels, set(args.reference), args.cost_limit, theme, out, note)
            print(f"wrote {out}  ({', '.join(f'{labels[m]}: {n}' for m, n in seeds.items())} seeds)")


if __name__ == "__main__":
    main()
