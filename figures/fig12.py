import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from paths import OUT, RES
DARK, LIGHT, GRAY, DGRAY, FRAME, GRID = "#156082", "#8CB5C9", "#BFBFBF", "#404040", "#7F7F7F", "#D9D9D9"
QUIZ, ORANGE = "#E0A030", "#E97132"
W, H = 3.3, 2.9
LEFT, RIGHT, BOTTOM, TOP = 1.12, 0.12, 0.70, 0.08
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "axes.edgecolor": FRAME, "axes.linewidth": 0.6, "xtick.major.size": 0, "ytick.major.size": 0,
})


def panel():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([LEFT / W, BOTTOM / H, (W - LEFT - RIGHT) / W, (H - BOTTOM - TOP) / H])
    return fig, ax


def finish(fig, ax, name, letter, grid="x"):
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    fig.text(0.04 / W, (H - TOP) / H, f"({letter})", fontsize=10.5, fontweight="bold", ha="left", va="top")
    fig.savefig(OUT / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", name)


turns = pd.read_csv(RES / "efficiency_turns.csv")
stages = pd.read_csv(RES / "efficiency_stages.csv")
calls = pd.read_csv(RES / "efficiency_calls.csv")
gpu = pd.read_csv(RES / "efficiency_gpu_trace_median_lesson.csv")

kinds = [("not_covered", "Declined"), ("answer", "Answer"), ("lesson", "Lesson")]
fig, ax = panel()
data = [turns[turns.turn_kind == k].latency_s for k, _ in kinds]
pos = np.arange(len(kinds))[::-1] + 1
ax.boxplot(data, positions=pos, orientation="horizontal", widths=0.5, showfliers=False, patch_artist=True,
           boxprops={"facecolor": LIGHT, "edgecolor": DARK, "linewidth": 0.9}, whiskerprops={"color": DARK, "linewidth": 0.9},
           capprops={"color": DARK, "linewidth": 0.9}, medianprops={"color": "black", "linewidth": 1.6})
for p_, v in zip(pos, data):
    q1, q3 = np.percentile(v, 25), np.percentile(v, 75)
    whisker = v[v <= q3 + 1.5 * (q3 - q1)].max()
    ax.text(whisker + 15, p_, f"median {v.median():.1f} s", va="center", fontsize=9)
ax.set_yticks(pos, [f"{l}\n(n = {len(v)})" for (_, l), v in zip(kinds, data)])
ax.set_xlim(0, 1250)
ax.set_xticks(range(0, 801, 200))
ax.set_xlabel("Response duration\nwithout narration (s)")
finish(fig, ax, "fig12_a", "a")

names = {"route": "Routing", "plan": "Planning", "write": "Writing", "chart": "Charts", "picture_pick": "Image selection",
         "quiz": "Quizzes", "review": "Review", "paint": "Image generation"}
st = stages[stages.turn_kind == "lesson"].groupby(["id", "stage"]).seconds.sum().groupby("stage").median().reindex(list(names)).dropna()
fig, ax = panel()
y = np.arange(len(st))[::-1]
ax.barh(y, st.values, 0.62, color=DARK)
for yy, v in zip(y, st.values):
    ax.text(v + st.max() * 0.015, yy, f"{v:.0f} s", va="center", fontsize=9)
ax.set_yticks(y, [names[s] for s in st.index])
ax.set_ylim(-0.6, len(st) - 0.4)
ax.set_xlim(0, st.max() * 1.25)
ax.set_xlabel("Median seconds per lesson")
finish(fig, ax, "fig12_b", "b")

fig, ax = panel()
style_of = {"designer": ("Instructional Designer", DARK, "o"), "content": ("Content Specialist", LIGHT, "s"), "chart": ("Chart", "#7F7F7F", "^"),
            "quiz": ("Quiz", QUIZ, "D"), "router": ("Supervisor", DGRAY, "v"), "narrator": ("Narrator", GRAY, "x")}
for ag, (label, color, marker) in style_of.items():
    x = calls[calls.agent == ag]
    ax.scatter(x.prompt_tokens, x.ms / 1000, s=5, alpha=0.7, color=color, marker=marker, label=label,
               linewidths=0.5 if marker == "x" else 0)
ax.set_xlabel("Prompt length (tokens)")
ax.set_ylabel("Call duration (s)")
ax.set_ylim(-3, (calls.ms.max() / 1000) * 1.38)
ax.set_yticks(range(0, int(calls.ms.max() / 1000) + 1, 20))
ax.legend(frameon=True, framealpha=1, edgecolor=GRAY, ncol=2, loc="upper left", fontsize=7, columnspacing=0.5, markerscale=1.6,
          handletextpad=0.2, borderpad=0.4, labelspacing=0.25)
ax.grid(axis="both", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
finish(fig, ax, "fig12_c", "c", grid=None)

lessons = turns[turns.turn_kind == "lesson"].sort_values("latency_s")
mid = lessons.iloc[len(lessons) // 2]
marks = json.loads((RES / "efficiency_stages_median_lesson.json").read_text(encoding="utf-8"))
assert marks["id"] == mid.id
fig, ax = panel()
st_ = marks["stages"] + [{"stage": "end", "seconds": marks["response_end"]}]
for s0, s1 in zip(st_, st_[1:]):
    if "Painting" in (s0["stage"] or ""):
        ax.axvspan(s0["seconds"], s1["seconds"], color=ORANGE, alpha=0.18, linewidth=0)
ax.axvspan(marks["response_end"], marks["narration_end"], color=LIGHT, alpha=0.35, linewidth=0)
ax.plot(gpu.seconds, gpu.memory_used_mib / 1024, color=DARK, linewidth=0.8)
ax.axhline(8151 / 1024, color="#9E9E9E", linewidth=0.8, linestyle="--")
ax.text(3, 8151 / 1024 + 0.12, "8 GB card", fontsize=8.5, color=DGRAY)
ax.legend(handles=[Patch(color=ORANGE, alpha=0.35, label="painting"), Patch(color=LIGHT, alpha=0.6, label="narration")],
          frameon=False, loc="lower left", fontsize=8.5)
ax.set_ylim(0, 8.8)
ax.set_yticks([0, 2, 4, 6, 8])
ax.set_xlabel(f"Seconds into one lesson\n({mid.latency_s:.0f} s + narration)")
ax.set_ylabel("GPU memory used (GiB)")
finish(fig, ax, "fig12_d", "d", grid="y")
print("representative lesson", mid.id, f"{mid.latency_s:.1f} s")
