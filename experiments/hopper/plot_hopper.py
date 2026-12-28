import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from measure import CHANGES, METHODS, SEEDS, read_table


BLUE = "#245491"
CORAL = "#CA4A2A"
INK = "#152E47"
GREY = "#53677B"
COLORS = [BLUE, CORAL]
NAMES = ["PPO", "PPO + AES (window)"]


def axes_style(ax, time_axis=True):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE5E9", lw=.65)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#CFD9E1")
    ax.tick_params(length=0, pad=6, colors=GREY)
    if time_axis:
        ax.set(xticks=np.arange(0, 1001, 200), xlim=(0, 1000))
        for cp in CHANGES:
            ax.axvline(cp / 1000, color="#8899A8", linestyle=(0, (3, 3)), zorder=0, lw=.85)
        ax.set_xlabel("Environment steps (thousands)", color=GREY, labelpad=7)


def main(root, metrics, output):
    output.mkdir(parents=True, exist_ok=True)
    logs = {m:[read_table(root / m / str(seed) / "rollouts.csv") for seed in SEEDS] for m in METHODS}
    evals = {m:[read_table(root / m / str(seed) / "evaluations.csv") for seed in SEEDS] for m in METHODS}
    with (metrics / "seed_metrics.csv").open(newline="") as f:
        scores = [row for row in csv.DictReader(f) if int(row["window"]) == 10]
    assert len(scores) == 10
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9.5, "axes.titlesize":12,
                         "text.color":INK, "axes.titleweight":"bold", "svg.fonttype":"none",
                         "svg.hashsalt":"hopper", "axes.titlepad":13})
    fig = plt.figure(figsize=(11, 7.8), facecolor="white")
    fig.text(.063, .936, "Hopper-v4   /   Abrupt changes", weight="bold", fontsize=19)
    fig.text(.063, .897, "Five paired seeds    •    One million steps per run    •    Dashed lines mark changes in body mass",
             color=GREY, fontsize=10.5)
    grid = fig.add_gridspec(2, 2, left=.071, right=.966, top=.803, bottom=.13, hspace=.66, wspace=.26)
    ax_coef = fig.add_subplot(grid[0,0])
    ax_ent = fig.add_subplot(grid[0,1])
    ax_ret = fig.add_subplot(grid[1,0])
    ax_rec = fig.add_subplot(grid[1,1])
    for ax, title in zip([ax_coef, ax_ent, ax_ret, ax_rec],
                         ["A    AES coefficient (100 rollouts)", "B    Gaussian policy entropy (nats)",
                          "C    Evaluation return", "D    Capped recovery time (W = 10)"]):
        axes_style(ax, ax is not ax_rec)
        ax.set_title(title, loc="left")
    x = logs["aes"][0]["step"] / 1000
    lam = np.stack([r["lambda"] for r in logs["aes"]])
    assert lam.shape == (5, 489)
    for y in lam:
        ax_coef.plot(x,y,lw=.9,alpha=.28,color=CORAL)
    ax_coef.plot(x,lam.mean(0),lw=2.1,color=CORAL)
    ax_coef.set(ylim=(0, .105), yticks=np.arange(0,.101,.02))
    ax_coef.axhline(.1, ls=":", color=GREY, lw=1.)
    ax_coef.text(990, .094, "Upper limit", va="top", ha="right", color=GREY, fontsize=8.6)
    for m, color, label in zip(METHODS, COLORS, NAMES):
        ent = np.stack([r["entropy"] for r in logs[m]])
        returns = np.stack([r["mean_return"] for r in evals[m]])
        assert returns.shape == (5, 101)
        for ax, data, xx in [(ax_ent,ent,x), (ax_ret,returns,evals[m][0]["step"]/1000)]:
            avg, sd = data.mean(0), data.std(0, ddof=1)
            ax.fill_between(xx, avg-sd, avg+sd, color=color, alpha=.12, linewidth=0)
            ax.plot(xx, avg, lw=1.9, color=color, label=label)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for box in [ax_ent, ax_ret]:
        box.legend(loc="best",framealpha=.93, edgecolor="none", fontsize=8.6, ncol=2, handlelength=1.8)
    def by_method(name):
        return np.array([float(r["recovery_pct"]) for r in scores if r["method"] == name])
    a, b = map(by_method, METHODS)
    vals = [a,b]
    for left, right in zip(a,b):
        ax_rec.plot([0,1], [left,right], c="#B5C3CC", lw=.9)
    ymax = max(np.max(vals), 10)
    for i, (v, c, ref) in enumerate(zip(vals, COLORS, [9.4,6.1])):
        ax_rec.scatter(np.full(5, i),v,s=33,color=c,edgecolor="white",zorder=3)
        ax_rec.plot([i-.105, i+.105],[v.mean()]*2,c=c,lw=3.2,zorder=5)
        anchor = i + (.145 if i else -.145)
        align = "left" if i else "right"
        ax_rec.text(anchor, v.mean(), f"{v.mean():.1f}%", ha=align, va="center",color=c,weight="bold")
        ax_rec.scatter(i,ref,marker="D", s=45, color="white",edgecolor=INK,linewidth=1.4, zorder=4)
    ax_rec.set(xticks=[0,1],xticklabels=NAMES, xlim=(-.52,1.52),ylim=(-.04*ymax, 1.12*ymax))
    ax_rec.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax_rec.set_xlabel("Bars show means. Open diamonds show Table 3.",color=GREY, labelpad=7)
    fig.text(.063,.036,"A   Thin lines show individual seeds.     B–C   Shading shows ±1 seed SD.     D   Each line connects the same seed.",
             color=GREY, fontsize=9)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = [ax.get_tightbbox(renderer) for ax in fig.axes]
    assert all(fig.bbox.contains(*p) for box in bounds for p in box.get_points())
    assert all(not a.overlaps(b) for i,a in enumerate(bounds) for b in bounds[i+1:])
    fig.savefig(output / "Hopper_AES.png",dpi=200)
    fig.savefig(output / "Hopper_AES.svg")
    plt.close(fig)


if __name__ == "__main__":
    command = argparse.ArgumentParser()
    command.add_argument("--root", type=Path, default=Path("hopper_runs"))
    command.add_argument("--metrics", type=Path, default=Path("metrics"))
    command.add_argument("--output", type=Path, default=Path("figures"))
    args = command.parse_args()
    main(args.root,args.metrics,args.output)
