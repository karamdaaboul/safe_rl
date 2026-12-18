"""Learning curves of a benchmark: episode return and episode cost per method, mean ± std over seeds.

Reads the runs that ``run_crax_bench.py`` writes (``<root>/<task>/<method>/s<seed>/train.log``) and
plots the runner's logged "Mean episode reward" and "Mean episode cost" (the cumulative reward and
cost of an episode) against environment steps. Each seed is smoothed with a moving average over 4%
of the run; the line is the mean over seeds and the band one standard deviation. Runs that log
"Mean episode cost_native" (the safe MuJoCo Playground tasks) are plotted in the task's own cost
unit. The cost panels carry the cost limit as a dashed line; the cost axis is scaled to the settled
part of the constrained runs, so early transients and the unconstrained references may leave it.

One figure per benchmark: the tasks are columns (three per row), each with a return and a cost
panel. ``--style readme`` writes a light and a dark PNG, ``--style paper`` a compact serif figure
(PDF if ``--out`` ends in ``.pdf``, plus a PNG preview).

    python scripts/bench/plot_crax_bench.py logs/crax_bench --out docs/images/crax_curves.png
    python scripts/bench/plot_crax_bench.py logs/safe_mjx_bench --benchmark safe_mjx \
        --out docs/images/safe_mjx_curves.png
    python scripts/bench/plot_crax_bench.py logs/crax_bench --methods ppo ppol_pid fppo_v2=FPPO --tasks safe_reacher-L1

``--methods`` takes method directories, each optionally ``dir=Label``. Methods listed in
``--reference`` (default ``ppo`` and ``reppo``, which have no cost constraint) are drawn in grey.
"""

from __future__ import annotations

import argparse
import numpy as np
import re
from pathlib import Path

ITER = re.compile(r"Learning iteration (\d+)/(\d+)")
METRIC = re.compile(r"Mean episode (reward|cost_native|cost|length): (-?[\d.]+(?:e-?\d+)?)")
TOTAL = re.compile(r"Total timesteps: (\d+)")
PER_ITER = re.compile(r"transitions/iter:\s+(\d+)")

DEFAULT_METHODS = [
    "ppo=PPO (no constraint)",
    "reppo=REPPO (no constraint)",
    "ppol_pid=PPOL-PID",
    "p3o=P3O",
    "cup=CUP",
    "focops=FOCOPS",
    "cpo=CPO",
    "pcrpo=PCRPO",
    "fppo=FPPO",
    "safe_sac=SafeSAC",
]
# task: (title, cost limit in the unit that is plotted)
BENCHMARKS = {
    "crax": {
        "safe_goal_point-L1": ("Point Goal (level 1)", 25.0),
        "safe_reacher-L1": ("Reacher (level 1)", 25.0),
        "safe_circle_point-L1": ("Point Circle (level 1)", 25.0),
    },
    "safe_mjx": {
        "CartpoleBalance": ("Cartpole Balance", 100.0),
        "CartpoleSwingup": ("Cartpole Swingup", 100.0),
        "WalkerWalk": ("Walker Walk", 100.0),
        "WalkerRun": ("Walker Run", 100.0),
        "HumanoidWalk": ("Humanoid Walk", 100.0),
        "Go1JoystickFlatTerrain": ("Go1 Joystick (flat)", 20.0),
    },
}

# Categorical slots in fixed order (validated for colour-vision deficiency on adjacent pairs, both modes).
THEMES = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "reference": "#8a8a8a",
        "grid": "#e8e8e8",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    },
    "dark": {
        "surface": "#191919",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "reference": "#8f8f8f",
        "grid": "#303030",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    },
}
REFERENCE_DASHES = ["-", (0, (1.2, 1.6))]  # first reference solid, second dotted


def read_curve(train_log: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(env steps, episode reward, episode cost) per logged iteration, or None if nothing was logged.

    The cost is the task's native cost when every logged row carries ``cost_native``.
    """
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
    rows = [r for r in rows if {"reward", "cost"} <= r.keys() and r.get("length", 2.0) > 1.0]
    native = bool(rows) and all("cost_native" in r for r in rows)
    steps, reward, cost = [], [], []
    for r in rows:
        if "steps" in r:
            steps.append(r["steps"])
        elif per_iter is not None:
            steps.append((r["iter"] + 1) * per_iter)
        else:
            continue
        reward.append(r["reward"])
        cost.append(r["cost_native"] if native else r["cost"])
    if len(steps) < 2:
        return None
    return np.asarray(steps), np.asarray(reward), np.asarray(cost)


def smooth(values: np.ndarray, frac: float = 0.04) -> np.ndarray:
    """Centred moving average over ``frac`` of the points (edges use the points available)."""
    w = max(1, int(round(frac * len(values))))
    if w == 1:
        return values
    kernel = np.ones(w)
    num = np.convolve(values, kernel, mode="same")
    den = np.convolve(np.ones_like(values), kernel, mode="same")
    return num / den


def mean_std_curve(runs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n_grid: int = 300):
    """Mean and standard deviation of the seeds on a common step grid, each seed smoothed first.

    Returns (grid, reward mean, reward std, cost mean, cost std); the std is 0 for a single seed.
    """
    end = min(r[0][-1] for r in runs)
    start = max(r[0][0] for r in runs)
    grid = np.linspace(start, end, n_grid)
    rew = np.array([np.interp(grid, s, smooth(r)) for s, r, _ in runs])
    cost = np.array([np.interp(grid, s, smooth(c)) for s, _, c in runs])
    ddof = 1 if len(runs) > 1 else 0
    return grid, rew.mean(0), rew.std(0, ddof=ddof), cost.mean(0), cost.std(0, ddof=ddof)


def load_curves(root: Path, task: str, methods: list[str]) -> tuple[dict, dict]:
    """Per method the ``mean_std_curve`` of its seeds, and the number of seeds found."""
    curves, seeds = {}, {}
    for method in methods:
        runs = []
        for seed_dir in sorted((root / task / method).glob("s*")):
            if re.fullmatch(r"s\d+", seed_dir.name) and (seed_dir / "train.log").exists():
                curve = read_curve(seed_dir / "train.log")
                if curve is not None:
                    runs.append(curve)
        if runs:
            curves[method] = mean_std_curve(runs)
            seeds[method] = len(runs)
    return curves, seeds


def _style_axis(ax, theme, tick_size):
    ax.set_facecolor(theme["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme["grid"])
    ax.tick_params(colors=theme["muted"], labelsize=tick_size, length=0, pad=4)
    ax.grid(True, axis="y", color=theme["grid"], linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_xlim(left=0)


def plot_benchmark(tasks, data, labels, reference, theme_name, out_path, style="readme", note=None):
    """Draw one figure: per task a return panel above a cost panel, three tasks per row.

    ``tasks`` is a list of (task, title, cost limit); ``data[task]`` is the ``load_curves`` result.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    theme = THEMES[theme_name]
    paper = style == "paper"
    n_cols = min(3, len(tasks))
    n_groups = -(-len(tasks) // n_cols)
    if paper:
        plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
        size = (7.0, 3.45 * n_groups + 0.45)
        fs = {"title": 8.5, "label": 7.5, "tick": 7, "legend": 7, "note": 7}
        lw, lw_ref, band = 1.0, 0.95, 0.13
    else:
        size = (13.5, 5.2 * n_groups + 0.9)
        fs = {"title": 12, "label": 9.5, "tick": 8.5, "legend": 9.5, "note": 9}
        lw, lw_ref, band = 1.6, 1.4, 0.14
    fig, axes = plt.subplots(2 * n_groups, n_cols, figsize=size, dpi=100 if paper else 150, squeeze=False)
    fig.patch.set_facecolor(theme["surface"])

    order = [m for m in labels if any(m in data[t][0] for t, _, _ in tasks)]
    colors, dashes = {}, {}
    slot = ref_slot = 0
    for m in order:
        if m in reference:
            colors[m], dashes[m] = theme["reference"], REFERENCE_DASHES[ref_slot % len(REFERENCE_DASHES)]
            ref_slot += 1
        else:
            colors[m], dashes[m] = theme["series"][slot % len(theme["series"])], "-"
            slot += 1

    handles = {}
    for k, (task, title, limit) in enumerate(tasks):
        ax_r, ax_c = axes[2 * (k // n_cols), k % n_cols], axes[2 * (k // n_cols) + 1, k % n_cols]
        curves = data[task][0]
        settled = 0.2 * max(c[0][-1] for c in curves.values())  # steps after which the axis must fit
        safe_top = limit
        for m in order:
            if m not in curves:
                continue
            grid, rm, rs, cm, cs = curves[m]
            x = grid / 1e6
            z = 2 if m in reference else 3
            width = lw_ref if m in reference else lw
            (h,) = ax_r.plot(x, rm, color=colors[m], lw=width, ls=dashes[m], zorder=z)
            ax_c.plot(x, cm, color=colors[m], lw=width, ls=dashes[m], zorder=z)
            ax_r.fill_between(x, rm - rs, rm + rs, color=colors[m], alpha=band, lw=0, zorder=z - 1)
            ax_c.fill_between(x, np.maximum(cm - cs, 0), cm + cs, color=colors[m], alpha=band, lw=0, zorder=z - 1)
            handles[m] = h
            if m not in reference:  # scale to the settled part; early transients may leave the axis
                late = grid >= settled
                if late.any():
                    safe_top = max(safe_top, float(np.max(cm[late])))
        top = max(2.4 * limit, 1.15 * safe_top)
        ax_c.set_ylim(0, top)
        # final cost as in the tables: mean over the last 10% of training
        final = {m: float(np.mean(c[3][c[0] >= 0.9 * c[0][-1]])) for m, c in curves.items()}
        off = [f"{labels[m].split(' (')[0]} {final[m]:.0f}" for m in order if m in reference and final.get(m, 0) > top]
        if off:
            ax_c.set_title(
                "final cost off scale: " + ", ".join(off), loc="right", fontsize=fs["note"] - 0.5, color=theme["muted"]
            )
        limit_line = ax_c.axhline(limit, color=theme["text"], lw=0.9, ls=(0, (5, 3)), zorder=4)
        if min(float(np.min(c[1] - c[2])) for c in curves.values()) >= 0:
            ax_r.set_ylim(bottom=0)
        ax_r.set_title(title, fontsize=fs["title"], color=theme["text"], loc="left")
        ax_c.set_xlabel("Environment steps (M)", fontsize=fs["label"], color=theme["muted"])
        for ax in (ax_r, ax_c):
            _style_axis(ax, theme, fs["tick"])
        if k % n_cols == 0:
            ax_r.set_ylabel("Episode return", fontsize=fs["label"], color=theme["muted"])
            ax_c.set_ylabel("Episode cost", fontsize=fs["label"], color=theme["muted"])
    for k in range(len(tasks), n_groups * n_cols):  # unused slots in the last row
        axes[2 * (k // n_cols), k % n_cols].set_visible(False)
        axes[2 * (k // n_cols) + 1, k % n_cols].set_visible(False)

    legend = fig.legend(
        [handles[m] for m in order if m in handles] + [limit_line],
        [labels[m] for m in order if m in handles] + ["Cost limit"],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=6,
        frameon=False,
        fontsize=fs["legend"],
        handlelength=2.0,
        columnspacing=1.4,
    )
    for text in legend.get_texts():
        text.set_color(theme["text"])
    head = (0.42 if paper else 0.75) / size[1]
    foot = 0.0
    if note:
        foot = (0.22 if paper else 0.35) / size[1]
        fig.text(0.01, 0.005, note, fontsize=fs["note"], color=theme["muted"], ha="left", va="bottom")
    fig.tight_layout(rect=(0, foot, 1, 1 - head), h_pad=0.6 if paper else 1.2, w_pad=0.8 if paper else 1.5)
    fig.savefig(out_path, facecolor=theme["surface"])
    if paper and out_path.suffix == ".pdf":
        fig.savefig(out_path.with_suffix(".png"), dpi=200, facecolor=theme["surface"])
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--benchmark", choices=list(BENCHMARKS), default="crax", help="Task titles and cost limits.")
    p.add_argument("--out", type=Path, default=None, help="Output file (default docs/images/<benchmark>_curves.png).")
    p.add_argument("--methods", nargs="*", default=DEFAULT_METHODS, help="Method dirs, each optionally dir=Label.")
    p.add_argument("--reference", nargs="*", default=["ppo", "reppo"], help="Methods drawn in grey (no constraint).")
    p.add_argument("--tasks", nargs="*", default=None, help="Task dirs (default: all of the benchmark).")
    p.add_argument("--cost_limit", type=float, default=None, help="Override every task's cost limit.")
    p.add_argument("--style", choices=["readme", "paper"], default="readme")
    p.add_argument("--themes", nargs="*", default=None, choices=list(THEMES), help="Default: light and dark (readme).")
    p.add_argument("--note", default=None, help="Line printed under the figure.")
    args = p.parse_args()

    labels = {}
    for spec in args.methods:
        name, _, label = spec.partition("=")
        labels[name] = label or name
    known = BENCHMARKS[args.benchmark]
    tasks = []
    for task in args.tasks or list(known):
        title, limit = known.get(task, (task, 25.0))
        tasks.append((task, title, args.cost_limit if args.cost_limit is not None else limit))

    data = {}
    for task, _, _ in tasks:
        data[task] = load_curves(args.root, task, list(labels))
        print(f"{task}: " + ", ".join(f"{labels[m]} {n}" for m, n in data[task][1].items()) + " seeds")
    tasks = [t for t in tasks if data[t[0]][0]]
    if not tasks:
        raise SystemExit(f"no runs under {args.root}")

    out = args.out or Path("docs/images") / f"{args.benchmark}_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    themes = args.themes or (["light"] if args.style == "paper" else ["light", "dark"])
    for theme in themes:
        path = out if theme == "light" else out.with_name(f"{out.stem}_{theme}{out.suffix}")
        plot_benchmark(tasks, data, labels, set(args.reference), theme, path, args.style, args.note)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
