"""Plots results.json (the timings of three runs of benchmark.py)"""

import json
import os
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "results.json")) as f:
    results = json.load(f)


def values(kind, size, fn):
    return [fn(r) for r in results if (r["kind"], r["max_batch_size"]) == (kind, size)]


ink, muted, grid = "#191919", "#666666", "#e4e4e4"
gray, light, blue, orange = "#8c8c8c", "#9cc4f2", "#257de0", "#e08a25"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": ink, "axes.labelcolor": muted})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=160)

ax = axes[0]
width = 0.36
bars = [("separate", 1, 0, gray, "One process per task")]
for i, size in enumerate((4, 8, 16), 1):
    bars.append(("sequential", size, i - width / 2 - 0.01, light, "Shared process, one at a time (control)"))
    bars.append(("native", size, i + width / 2 + 0.01, blue, "Shared process, evaluated together"))
for i, (kind, size, x, color, label) in enumerate(bars):
    rates = values(kind, size, lambda r: 60 * r["n_tasks"] / r["elapsed_s"])
    ax.bar(x, median(rates), width=width, color=color, zorder=2, label=label if i < 3 else None)
    ax.annotate(
        f"{median(rates):.1f}" if median(rates) < 10 else f"{median(rates):.0f}",
        (x, max(rates)),
        (0, 5),
        textcoords="offset points",
        ha="center",
        weight="bold",
    )
ax.set_title("Throughput (energies per minute)", loc="left", fontsize=12, weight="bold")
ax.set_ylim(0, 80)

ax = axes[1]
for i, (kind, size) in enumerate((("separate", 1), ("native", 4), ("native", 8), ("native", 16))):
    total = median(values(kind, size, lambda r: r["elapsed_s"]))
    evaluate = median(values(kind, size, lambda r: r["evaluate_s"]))
    ax.bar(i, evaluate, width=0.5, color=orange, zorder=2, label="Evaluating the model" if i == 0 else None)
    label = "Everything else (starting processes, loading the model)" if i == 0 else None
    ax.bar(i, total - evaluate, bottom=evaluate, width=0.5, color="#c4c4c4", zorder=2, label=label)
    ax.annotate(f"{total:.0f}", (i, total), (0, 5), textcoords="offset points", ha="center", weight="bold")
ax.set_title(f"Time for {results[0]['n_tasks']} energies (seconds)", loc="left", fontsize=12, weight="bold")
ax.set_ylim(0, 540)

for ax in axes:
    ax.legend(
        facecolor="white",
        edgecolor="none",
        framealpha=1,
        fontsize=9,
        loc="upper left" if ax is axes[0] else "upper right",
    )
    ax.set_xticks(range(4), ["1\n(default)", "4", "8", "16"])
    ax.set_xlabel("max_batch_size")
    ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
    ax.tick_params(length=0, colors=muted)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(grid)

fig.text(
    0.01,
    0.01,
    "ORB (orb-v3-direct-omol) energies of 32 molecular dimers. 1 worker with a Tesla V100. Median of 3 runs, which differ by less than 1%.",
    fontsize=9,
    color=muted,
)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
fig.savefig(os.path.join(here, "batching.png"))
