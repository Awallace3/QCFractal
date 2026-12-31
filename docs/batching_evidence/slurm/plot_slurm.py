"""Plots slurm.json (when a manager's own Slurm jobs ran, had the model loaded, and evaluated batches)"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "slurm.json")) as f:
    runs = json.load(f)

ink, muted, grid = "#191919", "#666666", "#e4e4e4"
job_color, load_color, warm_color = "#dcdcdc", "#e08a25", "#257de0"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10.5, "text.color": ink, "axes.labelcolor": muted})
fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)


def lane(y, jobs):
    for job in jobs:
        ax.barh(y, (job["end"] - job["start"]) / 60, left=job["start"] / 60, height=0.5, color=job_color, zorder=2)
        for p in job["processes"]:
            end = min(p["end"] or job["end"], job["end"])
            for load_start, load_end in p["loads"]:
                ax.barh(y, (load_end - p["start"]) / 60, left=p["start"] / 60, height=0.5, color=load_color, zorder=3)
                ax.barh(y, (end - load_end) / 60, left=load_end / 60, height=0.5, color=warm_color, zorder=3)
            # Batches are too short to be seen by themselves, so show when there was at least one every two seconds
            spans = []
            for _, start, stop in p["batches"]:
                start = max(start, p["loads"][0][1])  # The first batch includes loading the model
                if spans and start - spans[-1][1] < 2:
                    spans[-1][1] = stop
                else:
                    spans.append([start, stop])
            for start, stop in spans:
                ax.barh(y, max(stop - start, 1) / 60, left=start / 60, height=0.16, color=ink, zorder=4)


def note(y, x, text, ha="left"):
    ax.annotate(text, (x / 60, y - 0.27), (0, -3), textcoords="offset points", ha=ha, va="top", fontsize=9, color=muted)


steady, custom, walltime = runs["steady"], runs["custom"], runs["walltime"]
lane(3.6, steady["jobs"])
lane(2.2, custom["jobs"][::2])
lane(1.5, custom["jobs"][1::2])
lane(0, walltime["jobs"])

for y, title in (
    (3.6, "Default settings: 1,024 tasks, then 256 more after 200 s"),
    (2.2, "max_batches_per_worker: 2, max_process_idle_time: 1m, two nodes: 1,024, then 512, then 256 tasks"),
    (0, "Walltime of 6 minutes: 34,000 tasks"),
):
    ax.text(0, y + 0.34, title, weight="bold", fontsize=10.5, va="bottom")

note(3.6, 376, "Same loaded model used again")
ax.text(steady["jobs"][0]["end"] / 60 + 0.1, 3.6, "Job ended after\n5 idle minutes", fontsize=9, color=muted, va="center")
note(1.5, 97, "Unloaded after 1 min")
note(1.5, 263, "New jobs")
note(1.5, 400, "Loaded again in the same jobs")
note(0, walltime["jobs"][0]["end"], "Job killed at the walltime", ha="right")
note(0, walltime["jobs"][1]["start"], "New job. The 16 lost tasks are run again")

ax.set_yticks([3.6, 2.2, 1.5, 0], ["GPU 1", "GPU 1", "GPU 2", "GPU 1"])
ax.set_ylim(-0.75, 4.3)
ax.set_xlim(0, 14.5)
ax.set_xlabel("Minutes since adding the first tasks")
ax.grid(axis="x", color=grid, linewidth=0.8, zorder=0)
ax.tick_params(length=0, colors=muted)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color(grid)
handles = [Patch(color=c) for c in (job_color, load_color, warm_color, ink)]
labels = ["Slurm job", "Starting process and loading model", "Model loaded", "Evaluating batches"]
fig.legend(handles, labels, loc="upper left", ncols=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.005, 0.995))
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(here, "slurm.png"))
