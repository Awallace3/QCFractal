"""Plots results.json (the combined output of all replicates of benchmark.py)"""

import json
import os
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "results.json")) as f:
    results = json.load(f)

sizes = sorted({r["max_batch_size"] for r in results})
launches = [[r["launches"] for r in results if r["max_batch_size"] == s] for s in sizes]
rates = [[60 * r["n_tasks"] / r["elapsed_s"] for r in results if r["max_batch_size"] == s] for s in sizes]

ink, muted, grid = "#191919", "#666666", "#e4e4e4"
colors = ["#8c8c8c"] + ["#257de0"] * (len(sizes) - 1)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": ink, "axes.labelcolor": muted})

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=160)
for ax, values, title in (
    (axes[0], launches, f"Worker processes started for {results[0]['n_tasks']} tasks"),
    (axes[1], rates, "Throughput (tasks per minute)"),
):
    heights = [median(v) for v in values]
    ax.bar(range(len(sizes)), heights, width=0.45, color=colors, zorder=2)
    for i, (height, points) in enumerate(zip(heights, values)):
        if ax is axes[1]:
            ax.scatter([i] * len(points), points, s=22, color=ink, edgecolor="white", linewidth=0.8, zorder=3)
        ax.annotate(f"{height:.0f}", (i, max(points)), (0, 6), textcoords="offset points", ha="center", weight="bold")

    ax.set_title(title, loc="left", fontsize=12, weight="bold")
    ax.set_xticks(range(len(sizes)), ["1\n(default)"] + [str(s) for s in sizes[1:]])
    ax.set_xlabel("max_batch_size")
    ax.set_ylim(0, 1.14 * max(max(v) for v in values))
    ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
    ax.tick_params(length=0, colors=muted)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(grid)

fig.text(
    0.01,
    0.01,
    "ORB (orb-v3-direct-omol) gradients of small molecules, 1 worker with 4 CPU cores. Bars: median of 3 runs. Dots: individual runs.",
    fontsize=9,
    color=muted,
)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
fig.savefig(os.path.join(here, "batching.png"))
