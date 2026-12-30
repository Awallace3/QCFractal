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


def runs(kind, size):
    return [r for r in results if (r["kind"], r["max_batch_size"]) == (kind, size)]


def sustained(run):
    """Tasks per second, after the first results have been returned"""
    first, last = run["returns"][0], run["returns"][-1]
    return (run["n_tasks"] - first[1]) / (last[0] - first[0])


ink, muted, grid = "#191919", "#666666", "#e4e4e4"
gray, orange, blue = "#8c8c8c", "#e08a25", "#257de0"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": ink, "axes.labelcolor": muted})
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), dpi=160)

# Left: results on the server over time
ax = axes[0]
for kind, size, color, label, position in (
    ("task", 1, gray, "New process per task (default)", (17.5, 25)),
    ("single", 16, orange, "Warm, one at a time (control)", (24, 440)),
    ("warm", 16, blue, "Warm, batches of 16", (4.5, 800)),
):
    for i, run in enumerate(runs(kind, size)):
        times, totals = [0], [0]
        for time, n in run["returns"]:
            times.append(time)
            totals.append(totals[-1] + n)
        ax.step(times, totals, where="post", color=color, linewidth=1.6, alpha=0.8)
    ax.text(*position, label, color=color, fontsize=10, weight="bold")
ax.set_xlim(0, 45)
ax.set_ylim(0, 1100)
ax.set_xlabel("Seconds since starting the manager")
ax.set_title("Energies returned to the server", loc="left", fontsize=12, weight="bold")

# Right: rate once warm
ax = axes[1]
bars = [
    ("task", 1, gray, "New process\nper task"),
    ("single", 16, orange, "Warm, one\nat a time"),
    ("warm", 16, blue, "Warm,\nbatch 16"),
    ("warm", 32, blue, "Warm,\nbatch 32"),
    ("warm", 64, blue, "Warm,\nbatch 64"),
]
for i, (kind, size, color, _) in enumerate(bars):
    rates = [sustained(r) for r in runs(kind, size)]
    ax.bar(i, median(rates), width=0.6, color=color, zorder=2)
    ax.scatter([i] * len(rates), rates, s=20, color=ink, edgecolor="white", linewidth=0.8, zorder=3)
    label = f"{median(rates):.0f}" if median(rates) > 1 else f"{median(rates):.2f}"
    ax.annotate(label, (i, max(rates)), (0, 6), textcoords="offset points", ha="center", weight="bold")
ax.set_xticks(range(len(bars)), [b[3] for b in bars], fontsize=9)
ax.set_ylim(0, 1.15 * max(sustained(r) for r in results))
ax.set_title("Energies per second, once warm", loc="left", fontsize=12, weight="bold")

for ax in axes:
    ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
    ax.tick_params(length=0, colors=muted)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(grid)

fig.text(
    0.01,
    0.01,
    "ORB (orb-v3-direct-omol) energies of up to 1024 molecular dimers. 1 worker with a Tesla V100. "
    "3 runs (lines and dots); bars are medians.",
    fontsize=9,
    color=muted,
)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
fig.savefig(os.path.join(here, "batching.png"))
