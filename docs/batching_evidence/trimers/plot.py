"""Plots results.json (the timings of three runs of benchmark.py for every mode)"""

import json
import os
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "results.json")) as f:
    results = json.load(f)
n_trimers = max(r["n_tasks"] for r in results)


def runs(kind, size):
    return [r for r in results if (r["kind"], r["max_batch_size"]) == (kind, size)]


def rate(run):
    """Tasks per second, after the first results have been returned"""
    first, last = run["returns"][0], run["returns"][-1]
    return (last[1] - first[1]) / (last[0] - first[0])


ink, muted, grid = "#191919", "#666666", "#e4e4e4"
gray, orange, light, blue = "#8c8c8c", "#e08a25", "#6aa9ee", "#1b5fb4"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": ink, "axes.labelcolor": muted})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), dpi=160, width_ratios=(1.25, 1))
modes = [("single", 16, orange, "One at a time"), ("warm", 16, light, "Batches of 16"), ("warm", 64, blue, "Batches of 64")]

# Left: results on the server over time
ax = axes[0]
for kind, size, color, label in modes:
    for run in runs(kind, size):
        ax.plot([0] + [t / 60 for t, _ in run["returns"]], [0] + [n / 1000 for _, n in run["returns"]], color=color, lw=1.6)
    minutes = median(r["returns"][-1][0] for r in runs(kind, size)) / 60
    ax.annotate(
        f"{label}\n{minutes:.1f} min", (minutes, n_trimers / 1000), (0 if size == 64 else 4 if kind == "warm" else 0, 6), textcoords="offset points",
        ha="right" if size == 64 else "left" if kind == "warm" else "center", color=color, fontsize=10, weight="bold",
    )
task_rate = median(rate(r) for r in runs("task", 1))
end = 1.18 * max(r["returns"][-1][0] for r in results) / 60
ax.plot([0, end], [0, task_rate * end * 60 / 1000], color=gray, lw=1.6, ls="--")
ax.text(end, 0.8, f"New process per task (default): about {n_trimers / task_rate / 86400:.0f} days (estimated)", color=gray, fontsize=10, weight="bold", ha="right")
ax.set_xlim(0, end)
ax.set_ylim(0, 31)
ax.set_xlabel("Minutes since starting the manager")
ax.set_ylabel("Thousands of trimers")
ax.set_title("Energies returned to the server", loc="left", fontsize=12, weight="bold")

# Right: speed of the model, and of everything
ax = axes[1]
top = 0
for i, (kind, size, color, _) in enumerate(modes):
    for offset, alpha, values in (
        (-0.2, 0.35, [1000 / r["evaluate_ms_per_molecule"] for r in runs(kind, size)]),
        (0.2, 1, [rate(r) for r in runs(kind, size)]),
    ):
        ax.bar(i + offset, median(values), width=0.36, color=color, alpha=alpha, zorder=2)
        ax.scatter([i + offset] * len(values), values, s=16, color=ink, edgecolor="white", linewidth=0.8, zorder=3)
        ax.annotate(f"{median(values):.0f}", (i + offset, max(values)), (0, 6), textcoords="offset points", ha="center", weight="bold")
        top = max(top, *values)
ax.set_xticks(range(3), [m[3] for m in modes])
ax.set_ylim(0, 1.15 * top)
ax.set_title("Trimers per second, once warm", loc="left", fontsize=12, weight="bold")
ax.text(0.02, 0.93, "Light: evaluating in the worker only", transform=ax.transAxes, fontsize=10, color=muted)
ax.text(0.02, 0.87, "Solid: until returned to the server", transform=ax.transAxes, fontsize=10, color=ink)

for ax in axes:
    ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
    ax.tick_params(length=0, colors=muted)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(grid)

fig.text(
    0.01,
    0.01,
    f"ORB (orb-v3-direct-omol) energies of all {n_trimers:,} imidazole crystal trimers. 1 worker with a Tesla V100, model loaded once. "
    "3 runs each (lines, dots); numbers are medians.",
    fontsize=9,
    color=muted,
)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
fig.savefig(os.path.join(here, "trimers.png"))
